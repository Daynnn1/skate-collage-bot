#!/usr/bin/env python3
"""
Main photo-editing engine for `pinterest-skate-collage`.

Hard Invariants (ALWAYS enforced):
  1. ZERO `SWAG` stickers (enforced in cache + filename/metadata guard).
  2. Key Foreground Protection: protects the human (`u2net_human_seg`), faces,
     secondary foreground props like skateboards/bikes/rails (`u2netp` residual-scene
     salience after inpainting out the human), AND any explicit `--protect-box` regions.
  3. ZERO Clipping / Cut-offs: NO sticker and NO meme may touch or be cut off by
     the person, skateboard/props, other stickers/memes, or the outer frame edges
     (`overlap_pixels == 0` and 100% inside canvas margins).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import random
import sys
from typing import Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


def fill_mask_holes(mask_bool: np.ndarray) -> np.ndarray:
    u8 = mask_bool.astype(np.uint8)
    contours, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(u8)
    if contours:
        cv2.drawContours(out, contours, -1, 1, thickness=cv2.FILLED)
    return out > 0

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from sticker_cutout import predict_u2net_mask  # noqa: E402

DEFAULT_CACHE_DIR = SCRIPT_DIR.parent / "resources" / "cache"
BANNED_NAME_SUBSTRINGS = ("swag",)


def crop_tight_alpha(img: Image.Image, thresh: int = 16) -> Image.Image:
    rgba = img.convert("RGBA")
    arr_a = np.array(rgba.split()[3], dtype=np.uint8)
    nz = cv2.findNonZero((arr_a > thresh).astype(np.uint8))
    if nz is None:
        return rgba
    x, y, w, h = cv2.boundingRect(nz)
    return rgba.crop((x, y, x + w, y + h))


@dataclass
class AssetItem:
    img: Optional[Image.Image]
    name: str
    brand: str
    dhash: int
    path: Optional[Path] = None
    lab: Tuple[float, float, float] = (128.0, 128.0, 128.0)
    chroma: float = 0.0

    def get_img(self) -> Image.Image:
        if self.img is not None:
            return self.img
        if self.path is not None:
            im = Image.open(self.path).convert("RGBA")
            im.load()
            return crop_tight_alpha(im)
        raise RuntimeError(f"AssetItem {self.name} has neither img nor path")


def compute_dhash(img: Image.Image) -> int:
    """64-bit difference hash on RGBA composited over neutral gray."""
    bg = Image.new("RGBA", img.size, (128, 128, 128, 255))
    comp = Image.alpha_composite(bg, img.convert("RGBA")).convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.array(comp, dtype=np.int16)
    diff = (arr[:, 1:] > arr[:, :-1]).ravel()
    val = 0
    for b in diff:
        val = (val << 1) | int(b)
    return val


def compute_sticker_color_profile(img: Image.Image) -> Tuple[Tuple[float, float, float], float]:
    """
    Compute interior dominant CIE Lab color `(L, a, b)` and `chroma_frac` (0..1)
    after eroding away the outer white die-cut sticker border.
    """
    small = img.convert("RGBA")
    if max(small.size) > 96:
        s = 96.0 / float(max(small.size))
        small = small.resize((max(16, int(round(small.width * s))), max(16, int(round(small.height * s)))), Image.Resampling.BILINEAR)
    arr = np.array(small, dtype=np.uint8)
    rgb = arr[:, :, :3]
    alpha = (arr[:, :, 3] > 120).astype(np.uint8)

    # Erode away ~7% outer white die-cut contour
    erode_px = max(2, int(round(min(arr.shape[:2]) * 0.07)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_px * 2 + 1, erode_px * 2 + 1))
    interior = cv2.erode(alpha, k) > 0
    if int(interior.sum()) < 25:
        interior = alpha > 0
    if not np.any(interior):
        return (128.0, 128.0, 128.0), 0.0

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    int_rgb = rgb[interior]
    int_hsv = hsv[interior]
    int_lab = lab[interior]

    # Chromatic pixels: noticeable saturation, not near-white border, not pure black outline
    is_chrom = (int_hsv[:, 1] >= 42) & (int_hsv[:, 2] >= 40) & (int_rgb.min(axis=1) < 230)
    chroma_frac = float(is_chrom.mean())

    if chroma_frac >= 0.14 and int(is_chrom.sum()) >= 12:
        med = np.median(int_lab[is_chrom], axis=0)
        return (float(med[0]), float(med[1]), float(med[2])), round(chroma_frac, 3)

    med = np.median(int_lab, axis=0)
    return (float(med[0]), float(med[1]), float(med[2])), round(chroma_frac, 3)


def extract_photo_palette(
    img_rgb: Image.Image,
    forbidden: Optional[np.ndarray] = None,
    k_colors: int = 3,
) -> Tuple[List[Tuple[float, float, float]], bool]:
    """
    Extract the top `k_colors` dominant CIE Lab palette centers of the photo
    (favoring colorful clothing & scene tones) plus whether the photo is chromatic.
    """
    small = img_rgb.convert("RGB").resize((96, 96), Image.Resampling.BILINEAR)
    rgb = np.array(small, dtype=np.uint8)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    # Filter out blown-out pure white & near-black pixels when looking for color vibe
    sat_mask = (hsv[:, :, 1] >= 36) & (hsv[:, :, 2] >= 35) & (rgb.min(axis=2) < 238)

    # Slightly upweight foreground subject/clothing colors if mask provided
    if forbidden is not None:
        fg_small = cv2.resize(forbidden.astype(np.uint8), (96, 96), interpolation=cv2.INTER_NEAREST) > 0
        sat_fg = lab[sat_mask & fg_small]
        sat_all = lab[sat_mask]
        samples = np.concatenate([sat_all, sat_fg], axis=0) if sat_fg.shape[0] > 30 else sat_all
    else:
        samples = lab[sat_mask]

    is_chromatic = float(sat_mask.mean()) >= 0.10 and samples.shape[0] >= 40
    if not is_chromatic:
        samples = lab.reshape(-1, 3)

    k = min(k_colors, max(1, samples.shape[0] // 20))
    if k == 1 or samples.shape[0] < 10:
        med = np.median(samples, axis=0)
        return [(float(med[0]), float(med[1]), float(med[2]))], is_chromatic

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 16, 1.0)
    _, labels, centers = cv2.kmeans(
        samples.astype(np.float32),
        k,
        None,
        criteria,
        3,
        cv2.KMEANS_PP_CENTERS,
    )
    counts = np.bincount(labels.ravel(), minlength=k)
    order = np.argsort(-counts)
    palette = [(float(centers[i][0]), float(centers[i][1]), float(centers[i][2])) for i in order]
    return palette, is_chromatic


def load_png_pool(
    folder: Path,
    lazy: bool = False,
    dhash_map: Optional[Dict[str, object]] = None,
) -> List[AssetItem]:
    if not folder.exists():
        return []
    items: List[AssetItem] = []
    for p in sorted(folder.glob("*.png")):
        low_name = p.name.lower()
        if any(bad in low_name for bad in BANNED_NAME_SUBSTRINGS):
            continue
        stem = p.stem
        brand = stem.split("__", 1)[0].lower() if "__" in stem else f"legacy_{stem[:8]}"
        if lazy and dhash_map is not None and p.name in dhash_map:
            entry = dhash_map[p.name]
            if isinstance(entry, dict):
                dh = int(entry["d"])
                lab_v = tuple(float(x) for x in entry.get("lab", (128.0, 128.0, 128.0)))
                ch = float(entry.get("c", 0.0))
            else:
                dh = int(entry)
                lab_v = (128.0, 128.0, 128.0)
                ch = 0.0
            items.append(AssetItem(img=None, name=p.name, brand=brand, dhash=dh, path=p, lab=lab_v, chroma=ch))
            continue
        try:
            im = Image.open(p).convert("RGBA")
            im.load()
            im = crop_tight_alpha(im)
            if im.width >= 32 and im.height >= 32:
                dh = compute_dhash(im)
                lab_v, ch = compute_sticker_color_profile(im)
                if lazy:
                    im.close()
                    items.append(AssetItem(img=None, name=p.name, brand=brand, dhash=dh, path=p, lab=lab_v, chroma=ch))
                else:
                    items.append(AssetItem(img=im, name=p.name, brand=brand, dhash=dh, path=p, lab=lab_v, chroma=ch))
        except Exception:
            continue
    return items


def apply_base_grade(img_rgb: Image.Image, grade: str = "digicam", rng: Optional[random.Random] = None) -> Image.Image:
    """Subtle 2000s digicam / flash polish that keeps natural colors crisp."""
    if grade == "none":
        return img_rgb.copy()

    out = img_rgb.copy()
    if grade == "digicam":
        out = ImageEnhance.Contrast(out).enhance(1.07)
        out = ImageEnhance.Color(out).enhance(1.06)
        out = out.filter(ImageFilter.UnsharpMask(radius=1.1, percent=65, threshold=3))
        arr = np.array(out, dtype=np.float32)
        np_rng = np.random.default_rng(rng.randint(0, 1_000_000) if rng else 42)
        grain = np_rng.normal(0.0, 2.5, size=(arr.shape[0], arr.shape[1], 1)).astype(np.float32)
        arr = np.clip(arr + grain, 0, 255).astype(np.uint8)
        return Image.fromarray(arr, mode="RGB")

    if grade == "flash":
        out = ImageEnhance.Contrast(out).enhance(1.13)
        out = ImageEnhance.Brightness(out).enhance(1.03)
        out = ImageEnhance.Color(out).enhance(1.05)
        arr = np.array(out, dtype=np.float32)
        h, w, _ = arr.shape
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        nx = (xx - w * 0.5) / (w * 0.5)
        ny = (yy - h * 0.5) / (h * 0.5)
        r2 = nx * nx + ny * ny
        vignette = np.clip(1.0 - 0.16 * np.maximum(0.0, r2 - 0.35), 0.78, 1.0)
        arr = np.clip(arr * vignette[:, :, None], 0, 255).astype(np.uint8)
        return Image.fromarray(arr, mode="RGB")

    return out


def detect_faces_mask(rgb_np: np.ndarray) -> np.ndarray:
    h, w, _ = rgb_np.shape
    mask = np.zeros((h, w), dtype=np.uint8)
    try:
        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        if cascade_path.exists():
            gray = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2GRAY)
            detector = cv2.CascadeClassifier(str(cascade_path))
            faces = detector.detectMultiScale(gray, scaleFactor=1.12, minNeighbors=4, minSize=(w // 14, w // 14))
            for (fx, fy, fw, fh) in faces:
                cx, cy = fx + fw // 2, fy + fh // 2
                rx, ry = int(fw * 0.68), int(fh * 0.82)
                cv2.ellipse(mask, (cx, cy), (rx, ry), 0, 0, 360, 1, -1)
    except Exception:
        pass
    return mask


def parse_protect_boxes(box_strs: Sequence[str], w: int, h: int) -> np.ndarray:
    """
    Parse normalized `x1,y1,x2,y2` (`0.0..1.0`) or pixel `x1,y1,x2,y2` boxes into a `{0, 1}` mask.
    """
    mask = np.zeros((h, w), dtype=np.uint8)
    for raw in box_strs:
        parts = [float(p.strip()) for p in raw.split(",") if p.strip()]
        if len(parts) != 4:
            continue
        x1, y1, x2, y2 = parts
        if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1.05:
            px1, py1 = int(round(x1 * w)), int(round(y1 * h))
            px2, py2 = int(round(x2 * w)), int(round(y2 * h))
        else:
            px1, py1, px2, py2 = int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))
        px1, px2 = max(0, min(px1, px2)), min(w, max(px1, px2))
        py1, py2 = max(0, min(py1, py2)), min(h, max(py1, py2))
        if px2 > px1 and py2 > py1:
            mask[py1:py2, px1:px2] = 1
    return mask


def build_forbidden_mask(img_rgb: Image.Image, protect_boxes: Sequence[str] = ()) -> np.ndarray:
    """
    Build a strict `{0, 1}` keep-out mask covering:
      1. Full human silhouette (`u2net_human_seg`, thresholded low at >22 so hair/cap/sleeves
         are 100% protected and NEVER cut across stickers).
      2. Secondary foreground objects (`u2netp` run BOTH on the original image near the person
         AND on a residual scene where the human is inpainted out, plus lower-quadrant crops so
         skateboards, bags, bikes, or pets leaning in corners are automatically protected!).
      3. Any explicit `--protect-box x1,y1,x2,y2` regions.
      4. Safety dilation margin (`~0.6%` of short side) so stickers hug the subject cleanly
         without touching or being clipped by it.
    """
    w, h = img_rgb.size
    rgb_np = np.array(img_rgb, dtype=np.uint8)

    low_ram = os.environ.get("LOW_RAM", "0") == "1"
    human_alpha = np.zeros((h, w), dtype=np.float32)
    if not low_ram:
        mask_h = predict_u2net_mask(img_rgb, model_name="u2net_human_seg")
        if mask_h is not None:
            human_alpha = np.array(mask_h, dtype=np.float32)

    salient_full = np.zeros((h, w), dtype=np.float32)
    mask_o = predict_u2net_mask(img_rgb, model_name="u2netp")
    if mask_o is not None:
        salient_full = np.array(mask_o, dtype=np.float32)

    # In LOW_RAM mode (only u2netp 4.6MB loaded), use salient_full as the primary subject mask
    primary_alpha = human_alpha if human_alpha.max() > 40 else salient_full

    # Residual-scene salience: erase primary subject at 320x320 so secondary foreground props
    # (like a skateboard leaning in the corner!) aren't suppressed by the person's salience peak.
    residual_salient = np.zeros((h, w), dtype=np.float32)
    if primary_alpha.max() > 40:
        small_w, small_h = 320, 320
        small_rgb = cv2.resize(rgb_np, (small_w, small_h), interpolation=cv2.INTER_AREA)
        small_hmask = cv2.resize((primary_alpha > 36).astype(np.uint8), (small_w, small_h), interpolation=cv2.INTER_NEAREST)
        small_hmask = cv2.dilate(small_hmask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
        inpainted_small = cv2.inpaint(small_rgb, small_hmask * 255, 9, cv2.INPAINT_TELEA)
        inpainted_pil = Image.fromarray(inpainted_small, mode="RGB")

        res_mask = predict_u2net_mask(inpainted_pil, model_name="u2netp")
        if res_mask is not None:
            res_np = np.array(res_mask.resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32)
            yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
            lower_weight = np.where(yy >= 0.52, 1.0, 0.0).astype(np.float32)
            residual_salient = res_np * lower_weight

        for x0_r, x1_r in ((0.0, 0.55), (0.45, 1.0)):
            cx0, cx1 = int(small_w * x0_r), int(small_w * x1_r)
            cy0, cy1 = int(small_h * 0.48), small_h
            crop_pil = inpainted_pil.crop((cx0, cy0, cx1, cy1))
            q_mask = predict_u2net_mask(crop_pil, model_name="u2netp")
            if q_mask is not None:
                q_arr = np.array(q_mask, dtype=np.float32)
                if float((q_arr > 165).mean()) <= 0.42:
                    fx0, fx1 = int(w * x0_r), int(w * x1_r)
                    fy0, fy1 = int(h * 0.48), h
                    q_full = cv2.resize(q_arr, (fx1 - fx0, fy1 - fy0), interpolation=cv2.INTER_LINEAR)
                    residual_salient[fy0:fy1, fx0:fx1] = np.maximum(residual_salient[fy0:fy1, fx0:fx1], q_full)

    if human_alpha.max() > 40:
        dil_px = max(18, int(min(h, w) * 0.15))
        k_near = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_px * 2 + 1, dil_px * 2 + 1))
        near_human = (cv2.dilate((human_alpha > 55).astype(np.uint8), k_near) > 0).astype(np.float32)
        combined_fg = (human_alpha > 24) | ((salient_full * near_human) > 95) | (residual_salient > 155)
    else:
        combined_fg = (salient_full > 42) | (residual_salient > 155)

    if not np.any(combined_fg):
        fallback = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(fallback, (w // 2, int(h * 0.55)), (int(w * 0.26), int(h * 0.36)), 0, 0, 360, 1, -1)
        combined_fg = fallback > 0

    solid_fg = fill_mask_holes(combined_fg).astype(np.uint8)
    face_mask = detect_faces_mask(rgb_np)
    explicit_mask = parse_protect_boxes(protect_boxes, w, h)

    union_mask = ((solid_fg > 0) | (face_mask > 0) | (explicit_mask > 0)).astype(np.uint8)

    # Safety buffer around person & skateboard so NO sticker touches or looks clipped by them
    pad_px = max(4, int(round(min(h, w) * 0.006)))
    pad_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad_px * 2 + 1, pad_px * 2 + 1))
    forbidden = cv2.dilate(union_mask, pad_k)
    return forbidden


def choose_layout(forbidden: np.ndarray) -> str:
    h, w = forbidden.shape
    nz = cv2.findNonZero(forbidden)
    if nz is None:
        return "street"
    x, y, bw, bh = cv2.boundingRect(nz)
    bw_r = float(bw) / w
    y_min_r = float(y) / h
    y_max_r = float(y + bh) / h

    left_empty = 1.0 - float(forbidden[:, : int(w * 0.24)].mean())
    right_empty = 1.0 - float(forbidden[:, int(w * 0.76) :].mean())
    if bw_r <= 0.62 and left_empty >= 0.78 and right_empty >= 0.78 and (y_max_r - y_min_r) >= 0.68:
        return "columns"

    if float(forbidden.mean()) < 0.25 or y_max_r < 0.86:
        return "street"

    return "arch"


def resize_to_fit(img: Image.Image, max_w: int, max_h: int) -> Image.Image:
    w, h = img.size
    scale = min(float(max_w) / max(1, w), float(max_h) / max(1, h))
    nw = max(22, int(round(w * scale)))
    nh = max(22, int(round(h * scale)))
    return img.resize((nw, nh), Image.Resampling.LANCZOS)


def try_place_unclipped(
    canvas: Image.Image,
    item: Image.Image,
    cx: int,
    cy: int,
    forbidden: np.ndarray,
    occupied: np.ndarray,
    edge_margin: int = 4,
    spacing_px: int = 3,
    allow_nudge: bool = True,
) -> bool:
    """
    Attempt to place `item` near `(cx, cy)` such that:
      1. 100% of `item` lies strictly inside `[edge_margin .. W-edge_margin, edge_margin .. H-edge_margin]`.
      2. ZERO opaque pixels (`alpha > 20`) touch `forbidden` (person, skateboard, key props).
      3. ZERO opaque pixels (`alpha > 20`) touch `occupied` (already placed memes & stickers).
    Returns True if placed, updating `canvas` and `occupied` in-place.
    """
    cw, ch = canvas.size
    iw, ih = item.size
    if iw + 2 * edge_margin > cw or ih + 2 * edge_margin > ch:
        return False

    base_x0 = cx - iw // 2
    base_y0 = cy - ih // 2

    # Clamp inside canvas frame if close to edge; reject if way off-canvas
    clamped_x0 = max(edge_margin, min(cw - edge_margin - iw, base_x0))
    clamped_y0 = max(edge_margin, min(ch - edge_margin - ih, base_y0))
    if abs(clamped_x0 - base_x0) > max(18, iw // 2) or abs(clamped_y0 - base_y0) > max(18, ih // 2):
        return False

    item_a = (np.array(item.split()[3], dtype=np.uint8) > 20)
    if not np.any(item_a):
        return False

    offsets = [(0, 0)]
    if allow_nudge:
        step = max(4, min(iw, ih) // 7)
        offsets.extend([
            (-step, 0), (step, 0), (0, -step), (0, step),
            (-step, -step), (step, -step), (-step, step), (step, step),
        ])

    for dx, dy in offsets:
        x0 = clamped_x0 + dx
        y0 = clamped_y0 + dy
        if x0 < edge_margin or y0 < edge_margin or x0 + iw > cw - edge_margin or y0 + ih > ch - edge_margin:
            continue

        sub_forb = forbidden[y0 : y0 + ih, x0 : x0 + iw]
        if np.any(item_a & (sub_forb > 0)):
            continue

        sub_occ = occupied[y0 : y0 + ih, x0 : x0 + iw]
        if np.any(item_a & (sub_occ > 0)):
            continue

        canvas.alpha_composite(item, dest=(x0, y0))
        fp = np.zeros((ch, cw), dtype=np.uint8)
        fp[y0 : y0 + ih, x0 : x0 + iw] = item_a.astype(np.uint8)
        if spacing_px > 0:
            sk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (spacing_px * 2 + 1, spacing_px * 2 + 1))
            occupied |= cv2.dilate(fp, sk)
        else:
            occupied |= fp
        return True

    return False


def _slide_flush_to_border(
    x0: int,
    y0: int,
    iw: int,
    ih: int,
    item_a: np.ndarray,
    forbidden: np.ndarray,
    occupied: np.ndarray,
    w: int,
    h: int,
    margin: int,
) -> Tuple[int, int]:
    """Slide an upright meme card cleanly toward the nearest outer frame edges without hitting anything."""
    # Slide toward left or right border whichever is closer
    if x0 + iw // 2 < w // 2:
        while x0 > margin:
            nx0 = max(margin, x0 - 4)
            if np.any(item_a & ((forbidden[y0 : y0 + ih, nx0 : nx0 + iw] > 0) | (occupied[y0 : y0 + ih, nx0 : nx0 + iw] > 0))):
                break
            x0 = nx0
    else:
        while x0 + iw < w - margin:
            nx0 = min(w - margin - iw, x0 + 4)
            if np.any(item_a & ((forbidden[y0 : y0 + ih, nx0 : nx0 + iw] > 0) | (occupied[y0 : y0 + ih, nx0 : nx0 + iw] > 0))):
                break
            x0 = nx0

    # Slide toward top or bottom border if already in top 22% or bottom 22%
    if y0 < int(h * 0.16):
        while y0 > margin:
            ny0 = max(margin, y0 - 4)
            if np.any(item_a & ((forbidden[ny0 : ny0 + ih, x0 : x0 + iw] > 0) | (occupied[ny0 : ny0 + ih, x0 : x0 + iw] > 0))):
                break
            y0 = ny0
    elif y0 + ih > int(h * 0.84):
        while y0 + ih < h - margin:
            ny0 = min(h - margin - ih, y0 + 4)
            if np.any(item_a & ((forbidden[ny0 : ny0 + ih, x0 : x0 + iw] > 0) | (occupied[ny0 : ny0 + ih, x0 : x0 + iw] > 0))):
                break
            y0 = ny0

    return x0, y0


def place_memes_unclipped(
    canvas: Image.Image,
    forbidden: np.ndarray,
    occupied: np.ndarray,
    memes: Sequence[AssetItem],
    layout: str,
    rng: random.Random,
) -> int:
    """
    Use Chebyshev (`DIST_C`) largest-empty-square distance transform to find exact
    upright pockets where rectangular memes fit 100% WHOLE with ZERO clipping!
    Never repeats a meme on the same photo.
    """
    if not memes:
        return 0

    w, h = canvas.size
    short_side = float(min(w, h))
    margin = max(6, int(round(short_side * 0.010)))
    min_half = max(58.0, short_side * 0.088)
    max_meme_w = int(round(w * (0.255 if layout == "columns" else 0.275)))
    max_meme_h = int(round(h * (0.225 if layout != "columns" else 0.215)))

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = xx / float(max(1, w - 1))
    ny = yy / float(max(1, h - 1))

    if layout == "columns":
        zone_pref = (nx <= 0.34) | (nx >= 0.66)
        target_memes = 6
    elif layout == "street":
        zone_pref = (ny <= 0.34) | (ny >= 0.68)
        target_memes = 3
    else:  # "arch"
        zone_pref = (ny <= 0.30) | (nx <= 0.40) | (nx >= 0.60)
        target_memes = 4

    # Slight bias toward outer walls/corners so memes anchor the edges cleanly
    edge_dist = np.minimum(np.minimum(nx, 1.0 - nx), np.minimum(ny, 1.0 - ny))
    edge_weight = 1.18 - 0.35 * np.clip(edge_dist / 0.35, 0.0, 1.0)

    pool = list(memes)
    rng.shuffle(pool)
    used_meme_names: Set[str] = set()
    used_meme_hashes: List[int] = []

    frame_mask = np.ones((h, w), dtype=np.uint8)
    frame_mask[:margin, :] = 0
    frame_mask[h - margin :, :] = 0
    frame_mask[:, :margin] = 0
    frame_mask[:, w - margin :] = 0

    placed = 0
    rejected_zones = np.zeros((h, w), dtype=np.uint8)

    for attempt in range(target_memes * 4):
        if placed >= min(target_memes, len(pool)):
            break

        avail = ((forbidden == 0) & (occupied == 0) & (frame_mask > 0)).astype(np.uint8)
        dist_c = cv2.distanceTransform(avail, cv2.DIST_C, 3)

        scored = dist_c * edge_weight * zone_pref.astype(np.float32) * (1 - rejected_zones).astype(np.float32)
        best_idx = int(np.argmax(scored))
        cy, cx = divmod(best_idx, w)
        r_sq = float(dist_c[cy, cx])
        if r_sq < min_half or scored[cy, cx] <= 0:
            break

        # Pick an unused, perceptually distinct meme
        m_item: Optional[AssetItem] = None
        for cand_m in pool:
            if cand_m.name in used_meme_names:
                continue
            if any((cand_m.dhash ^ prev_h).bit_count() <= 10 for prev_h in used_meme_hashes):
                continue
            m_item = cand_m
            break
        if m_item is None:
            break

        fit_w = min(max_meme_w, int(r_sq * 1.94))
        fit_h = min(max_meme_h, int(r_sq * 1.94))
        resized = resize_to_fit(m_item.get_img(), fit_w, fit_h)
        iw, ih = resized.size

        x0 = max(margin, min(w - margin - iw, cx - iw // 2))
        y0 = max(margin, min(h - margin - ih, cy - ih // 2))
        item_a = (np.array(resized.split()[3], dtype=np.uint8) > 20)

        if np.any(item_a & ((forbidden[y0 : y0 + ih, x0 : x0 + iw] > 0) | (occupied[y0 : y0 + ih, x0 : x0 + iw] > 0))):
            cv2.circle(rejected_zones, (cx, cy), max(16, int(r_sq * 0.45)), 1, -1)
            continue

        x0, y0 = _slide_flush_to_border(x0, y0, iw, ih, item_a, forbidden, occupied, w, h, margin)
        if try_place_unclipped(
            canvas,
            resized,
            x0 + iw // 2,
            y0 + ih // 2,
            forbidden,
            occupied,
            edge_margin=margin,
            spacing_px=6,
            allow_nudge=False,
        ):
            used_meme_names.add(m_item.name)
            used_meme_hashes.append(m_item.dhash)
            placed += 1
        else:
            cv2.circle(rejected_zones, (cx, cy), max(16, int(r_sq * 0.45)), 1, -1)

    return placed


def build_sticker_zone(layout: str, w: int, h: int, forbidden: np.ndarray) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = xx / float(max(1, w - 1))
    ny = yy / float(max(1, h - 1))

    if layout == "arch":
        # Keep lower-center floor open so legs feel grounded, pack everywhere else on walls!
        floor_center = (ny >= 0.74) & (nx >= 0.25) & (nx <= 0.65)
        env = ~floor_center
    elif layout == "columns":
        env = (nx <= 0.39) | (nx >= 0.61) | (ny <= 0.18) | (ny >= 0.80)
    else:  # "street"
        top_band = (ny <= 0.26) | ((nx <= 0.38) & (ny <= 0.46 - 0.35 * nx)) | (
            (nx >= 0.62) & (ny <= 0.46 - 0.35 * (1.0 - nx))
        )
        bot_band = (ny >= 0.76) | ((nx >= 0.66) & (ny >= 0.68)) | ((nx <= 0.34) & (ny >= 0.70))
        env = top_band | bot_band

    return np.where(env & (forbidden == 0), 1, 0).astype(np.uint8)


def _sticker_palette_distance(
    item: AssetItem,
    palette: Sequence[Tuple[float, float, float]],
    photo_is_chromatic: bool,
) -> float:
    """Perceptual Lab distance from sticker dominant color to closest photo palette tone."""
    sL, sa, sb = item.lab
    best = 999.0
    for idx, (pL, pa, pb) in enumerate(palette):
        # Emphasize hue/chroma (a, b) slightly over lightness (L) for cohesive aesthetic matching
        dL = (sL - pL) * 0.55
        da = (sa - pa) * 1.15
        db = (sb - pb) * 1.15
        dist = float((dL * dL + da * da + db * db) ** 0.5) + idx * 3.5
        if dist < best:
            best = dist
    if photo_is_chromatic and item.chroma < 0.14:
        best += 26.0
    elif (not photo_is_chromatic) and item.chroma > 0.35:
        best += 28.0
    return best


def pick_diverse_sticker(
    skate_pool: Sequence[AssetItem],
    y2k_pool: Sequence[AssetItem],
    skate_ratio: float,
    rng: random.Random,
    cx: int,
    cy: int,
    min_brand_dist: float,
    used_names: Set[str],
    brand_counts: Dict[str, int],
    placed_records: Sequence[Tuple[int, int, str, int]],
    max_per_brand: int = 2,
    target_palette: Optional[Tuple[List[Tuple[float, float, float]], bool]] = None,
) -> Optional[AssetItem]:
    """
    Pick a sticker that guarantees:
      1. NEVER repeats the same sticker file twice on one photo (`used_names`).
      2. NEVER places a visually near-duplicate sticker (`dhash` Hamming <= 10).
      3. Strongly prioritizes brands/themes with 0 placements so every brand appears
         before any brand repeats, caps every brand at `max_per_brand`, and forbids
         two stickers of the same brand within `min_brand_dist` pixels!
      4. When `target_palette` is supplied (`color_match`), strongly favors stickers
         whose dominant Lab color harmonizes with the photo's palette!
    """
    use_skate = rng.random() < skate_ratio
    ordered_pools = (skate_pool, y2k_pool) if use_skate else (y2k_pool, skate_pool)
    min_dist_sq = min_brand_dist * min_brand_dist

    for pool in ordered_pools:
        if not pool:
            continue
        eligible: List[AssetItem] = []
        for item in pool:
            if item.name in used_names:
                continue
            b_cnt = brand_counts.get(item.brand, 0)
            if b_cnt >= max_per_brand:
                continue
            if any((item.dhash ^ prev_h).bit_count() <= 10 for _, _, _, prev_h in placed_records):
                continue
            if b_cnt > 0:
                too_close = False
                for px, py, pbrand, _ in placed_records:
                    if pbrand == item.brand:
                        dx, dy = cx - px, cy - py
                        if dx * dx + dy * dy < min_dist_sq:
                            too_close = True
                            break
                if too_close:
                    continue
            eligible.append(item)

        if not eligible:
            continue

        unseen_brand = [it for it in eligible if brand_counts.get(it.brand, 0) == 0]
        bucket = unseen_brand if unseen_brand else eligible

        if target_palette is not None:
            pal_colors, is_chrom = target_palette
            scored = sorted(bucket, key=lambda it: _sticker_palette_distance(it, pal_colors, is_chrom))
            top_k = scored[: max(4, min(10, len(scored)))]
            weights = [1.0 / (1.0 + i * 0.45) for i in range(len(top_k))]
            return rng.choices(top_k, weights=weights, k=1)[0]

        return rng.choice(bucket)

    return None


def pack_stickers_unclipped(
    canvas: Image.Image,
    zone_mask: np.ndarray,
    forbidden: np.ndarray,
    occupied: np.ndarray,
    skate_pool: Sequence[AssetItem],
    y2k_pool: Sequence[AssetItem],
    skate_ratio: float,
    max_stickers: int,
    hero_count: int,
    rng: random.Random,
    target_palette: Optional[Tuple[List[Tuple[float, float, float]], bool]] = None,
    max_per_brand: int = 2,
) -> Tuple[int, int]:
    """
    Pack Hero cutouts -> Medium stickers -> Micro fillers using `distanceTransform`
    while strictly enforcing:
      - `try_place_unclipped` (ZERO pixels overlapping person, skateboard, other stickers, or frame edges)
      - ZERO duplicate stickers & ZERO same-brand clustering!
    Returns `(placed_count, unique_brands_count)`.
    """
    w, h = canvas.size
    short_side = float(min(w, h))

    edge_margin = max(4, int(round(short_side * 0.006)))
    min_micro_r = max(12.0, short_side * 0.017)
    max_hero_diam = int(round(short_side * 0.215))
    max_med_diam = int(round(short_side * 0.135))
    min_diam = int(round(min_micro_r * 1.9))
    min_brand_dist = short_side * 0.42

    frame_interior = np.ones((h, w), dtype=np.uint8)
    frame_interior[:edge_margin, :] = 0
    frame_interior[h - edge_margin :, :] = 0
    frame_interior[:, :edge_margin] = 0
    frame_interior[:, w - edge_margin :] = 0

    blocked_seeds = np.zeros((h, w), dtype=np.uint8)
    used_names: Set[str] = set()
    brand_counts: Dict[str, int] = {}
    placed_records: List[Tuple[int, int, str, int]] = []
    placed = 0

    for _ in range(max_stickers * 4):
        if placed >= max_stickers:
            break

        free = (zone_mask > 0) & (forbidden == 0) & (occupied == 0) & (frame_interior > 0)
        if not np.any(free):
            break

        dist = cv2.distanceTransform(free.astype(np.uint8), cv2.DIST_L2, 5)
        dist_elig = dist * (1 - blocked_seeds).astype(np.float32)
        max_r = float(dist_elig.max())
        if max_r < min_micro_r:
            break

        thresh = max_r * (0.90 if placed < hero_count else 0.84)
        ys, xs = np.where(dist_elig >= thresh)
        if ys.size == 0:
            break
        pick_idx = rng.randrange(ys.size)
        cy, cx = int(ys[pick_idx]), int(xs[pick_idx])
        pocket_r = float(dist[cy, cx])

        st = pick_diverse_sticker(
            skate_pool=skate_pool,
            y2k_pool=y2k_pool,
            skate_ratio=skate_ratio,
            rng=rng,
            cx=cx,
            cy=cy,
            min_brand_dist=min_brand_dist,
            used_names=used_names,
            brand_counts=brand_counts,
            placed_records=placed_records,
            max_per_brand=max_per_brand,
            target_palette=target_palette,
        )
        if st is None:
            break

        if placed < hero_count and pocket_r >= short_side * 0.055:
            base_diam = min(max_hero_diam, int(round(pocket_r * 2.05)))
            angle = rng.uniform(-8.0, 8.0)
        elif pocket_r >= short_side * 0.036:
            base_diam = min(max_med_diam, int(round(pocket_r * 1.98)))
            angle = rng.uniform(-13.0, 13.0)
        else:
            base_diam = max(min_diam, int(round(pocket_r * 1.95)))
            angle = rng.uniform(-16.0, 16.0)

        # Try progressively slightly smaller scales until 100% unclipped inside the pocket
        st_img = st.get_img()
        success = False
        for shrink in (1.0, 0.86, 0.73, 0.62):
            diam = int(round(base_diam * shrink))
            if diam < min_diam:
                break
            resized = resize_to_fit(st_img, diam, diam)
            cand = (
                crop_tight_alpha(resized.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True))
                if abs(angle) >= 1.0
                else resized
            )
            if try_place_unclipped(
                canvas,
                cand,
                cx,
                cy,
                forbidden,
                occupied,
                edge_margin=edge_margin,
                spacing_px=3,
                allow_nudge=True,
            ):
                used_names.add(st.name)
                brand_counts[st.brand] = brand_counts.get(st.brand, 0) + 1
                placed_records.append((cx, cy, st.brand, st.dhash))
                placed += 1
                success = True
                break

        if not success:
            cv2.circle(blocked_seeds, (cx, cy), max(6, int(pocket_r * 0.35)), 1, -1)

    return placed, len(brand_counts)


DENSITY_PRESETS = {
    "low": (26, 3),
    "medium": (44, 5),
    "high": (64, 7),
    "insane": (90, 9),
}


def process_photo(
    input_path: Path,
    output_path: Path,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    layout: str = "auto",
    style: str = "classic",
    no_memes: bool = False,
    color_match: bool = False,
    skate_ratio: float = 0.50,
    density: str = "high",
    grade: str = "digicam",
    protect_boxes: Sequence[str] = (),
    max_side: int = 1440,
    seed: Optional[int] = None,
) -> Dict[str, object]:
    rng = random.Random(seed)
    src = Image.open(input_path).convert("RGB")
    if max(src.size) > max_side:
        s = float(max_side) / float(max(src.size))
        src = src.resize((int(round(src.width * s)), int(round(src.height * s))), Image.Resampling.LANCZOS)

    w, h = src.size
    memes = load_png_pool(cache_dir / "memes")
    skate_stickers = load_png_pool(cache_dir / "stickers_skate")
    y2k_stickers = load_png_pool(cache_dir / "stickers_y2k")
    cute_stickers = load_png_pool(cache_dir / "stickers_cute")

    graded_rgb = apply_base_grade(src, grade=grade, rng=rng)
    forbidden = build_forbidden_mask(src, protect_boxes=protect_boxes)
    chosen_layout = choose_layout(forbidden) if layout == "auto" else layout

    canvas = graded_rgb.convert("RGBA")
    occupied = np.zeros((h, w), dtype=np.uint8)

    use_memes = (style == "classic") and (not no_memes)
    memes_placed = 0
    if use_memes:
        memes_placed = place_memes_unclipped(
            canvas=canvas,
            forbidden=forbidden,
            occupied=occupied,
            memes=memes,
            layout=chosen_layout,
            rng=rng,
        )

    zone_mask = build_sticker_zone(chosen_layout, w, h, forbidden)
    total_budget, hero_budget = DENSITY_PRESETS.get(density, DENSITY_PRESETS["high"])
    if not use_memes:
        total_budget = int(round(total_budget * 1.15))

    target_palette = extract_photo_palette(src, forbidden=forbidden) if color_match else None

    if style == "cute":
        pool_a = cute_stickers
        pool_b: Sequence[AssetItem] = []
        ratio_use = 1.0
        brand_cap = 3
    elif color_match:
        # In color-match mode, search across the full color spectrum (skate + y2k + cute)
        pool_a = skate_stickers
        pool_b = list(y2k_stickers) + list(cute_stickers)
        ratio_use = skate_ratio
        brand_cap = 3
    else:
        pool_a = skate_stickers
        pool_b = y2k_stickers
        ratio_use = skate_ratio
        brand_cap = 2

    if not pool_a and not pool_b:
        raise RuntimeError(
            f"No stickers found in {cache_dir} for style={style}. Run `fetch_pinterest.py` first."
        )

    stickers_placed, unique_brands = pack_stickers_unclipped(
        canvas=canvas,
        zone_mask=zone_mask,
        forbidden=forbidden,
        occupied=occupied,
        skate_pool=pool_a,
        y2k_pool=pool_b,
        skate_ratio=ratio_use,
        max_stickers=total_budget,
        hero_count=hero_budget,
        rng=rng,
        target_palette=target_palette,
        max_per_brand=brand_cap,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() in (".jpg", ".jpeg"):
        canvas.convert("RGB").save(output_path, "JPEG", quality=95, subsampling=0)
    else:
        canvas.save(output_path, "PNG")

    return {
        "input": str(input_path),
        "output": str(output_path),
        "size": f"{w}x{h}",
        "layout": chosen_layout,
        "style": style,
        "color_match": color_match,
        "memes_placed": memes_placed,
        "total_stickers_placed": stickers_placed,
        "unique_brands_themes_used": unique_brands,
        "protected_area_pct": f"{float(forbidden.mean()) * 100.0:.1f}%",
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Edit a photo in Y2K/Emo/Skate, Stickers-Only, Color-Matched, or Cute Pink style."
    )
    parser.add_argument("input", type=Path, help="Input photo path")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output edited photo path")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument(
        "--layout",
        choices=["auto", "arch", "street", "columns"],
        default="auto",
        help="Collage composition mode (default: auto based on subject geometry)",
    )
    parser.add_argument(
        "--style",
        choices=["classic", "stickers", "cute"],
        default="classic",
        help="classic (memes + skate/emo), stickers (no memes), cute (feminine pink/pastel, no memes)",
    )
    parser.add_argument("--no-memes", action="store_true", help="Skip rectangular memes (stickers only)")
    parser.add_argument("--color-match", action="store_true", help="Match sticker colors to photo palette")
    parser.add_argument(
        "--skate-ratio",
        type=float,
        default=0.50,
        help="Fraction of stickers drawn from Skate Culture pool (0.0..1.0, default: 0.50)",
    )
    parser.add_argument(
        "--density",
        choices=["low", "medium", "high", "insane"],
        default="high",
        help="Stickerbomb density (default: high)",
    )
    parser.add_argument(
        "--grade",
        choices=["digicam", "flash", "none"],
        default="digicam",
        help="Base photo color/grain treatment (default: digicam)",
    )
    parser.add_argument(
        "--protect-box",
        action="append",
        default=[],
        help="Normalized `x1,y1,x2,y2` (0..1) box of extra key object (e.g. skateboard, bike, pet) to never cover; repeatable",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducible variants")
    args = parser.parse_args()

    stats = process_photo(
        input_path=args.input,
        output_path=args.output,
        cache_dir=args.cache_dir,
        layout=args.layout,
        style=args.style,
        no_memes=args.no_memes,
        color_match=args.color_match,
        skate_ratio=max(0.0, min(1.0, args.skate_ratio)),
        density=args.density,
        grade=args.grade,
        protect_boxes=args.protect_box,
        seed=args.seed,
    )
    for k, v in stats.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
