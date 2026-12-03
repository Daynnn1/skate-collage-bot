#!/usr/bin/env python3
"""
Sticker cutout, sticker-sheet auto-splitter, die-cut white border generator,
and meme card validator for the pinterest-skate-collage skill.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
from PIL import Image, ImageFilter

_SKILL_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("U2NET_HOME", str(_SKILL_ROOT / "resources" / "models"))

_ORT_SESSIONS = {}


def _find_local_onnx(model_name: str) -> Optional[Path]:
    models_root = Path(os.environ["U2NET_HOME"])
    candidates = [
        models_root / "models" / model_name / f"{model_name}.onnx",
        models_root / f"{model_name}.onnx",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def get_rembg_session(model_name: str = "u2netp"):
    """
    Load ONNX Runtime session directly from cached `.onnx` file (avoids 55s numba/pymatting
    import overhead in sandboxed runs!). Falls back to `rembg.new_session` only if `.onnx`
    has not been downloaded yet.
    """
    if model_name in _ORT_SESSIONS:
        return _ORT_SESSIONS[model_name]

    onnx_path = _find_local_onnx(model_name)
    if onnx_path is None:
        try:
            os.makedirs(os.environ["U2NET_HOME"], exist_ok=True)
            from rembg import new_session
            new_session(model_name)
            onnx_path = _find_local_onnx(model_name)
        except Exception:
            pass

    if onnx_path is not None and onnx_path.exists():
        try:
            import onnxruntime as ort
            opts = ort.SessionOptions()
            if os.environ.get("LOW_RAM", "0") == "1":
                opts.intra_op_num_threads = 1
                opts.inter_op_num_threads = 1
                opts.enable_cpu_mem_arena = False
                opts.enable_mem_pattern = False
                opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            else:
                opts.intra_op_num_threads = 4
            _ORT_SESSIONS[model_name] = ort.InferenceSession(
                str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            return _ORT_SESSIONS[model_name]
        except Exception:
            pass

    _ORT_SESSIONS[model_name] = None
    return None


def predict_u2net_mask(img: Image.Image, model_name: str = "u2netp") -> Optional[Image.Image]:
    """Fast direct U2Net / U2Net-Human-Seg mask prediction (`L` mode Image matching `img.size`)."""
    sess = get_rembg_session(model_name)
    if sess is None:
        return None
    im_rgb = img.convert("RGB").resize((320, 320), Image.Resampling.BILINEAR)
    arr = np.array(im_rgb, dtype=np.float32)
    max_val = float(arr.max())
    if max_val > 0:
        arr /= max_val
    inp = np.zeros((1, 3, 320, 320), dtype=np.float32)
    inp[0, 0] = (arr[:, :, 0] - 0.485) / 0.229
    inp[0, 1] = (arr[:, :, 1] - 0.456) / 0.224
    inp[0, 2] = (arr[:, :, 2] - 0.406) / 0.225

    inp_name = sess.get_inputs()[0].name
    pred = sess.run(None, {inp_name: inp})[0][:, 0, :, :]
    p_min, p_max = float(pred.min()), float(pred.max())
    pred = np.squeeze((pred - p_min) / max(p_max - p_min, 1e-6))
    mask_u8 = np.clip(pred * 255.0, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(mask_u8, mode="L").resize(img.size, Image.Resampling.BILINEAR)


def _perimeter_connected_mask(candidate_bg: np.ndarray) -> np.ndarray:
    """
    Keep ONLY True pixels in `candidate_bg` that connect to the 4px image perimeter.
    Preserves interior white/black fills inside characters, skulls, eyes, and text!
    """
    h, w = candidate_bg.shape
    u8 = candidate_bg.astype(np.uint8)
    num_labels, labels = cv2.connectedComponents(u8, connectivity=8)
    if num_labels <= 1:
        return np.zeros_like(candidate_bg, dtype=bool)

    pad = min(4, h // 4, w // 4)
    border_labels = np.unique(
        np.concatenate([
            labels[:pad, :].ravel(),
            labels[h - pad :, :].ravel(),
            labels[:, :pad].ravel(),
            labels[:, w - pad :].ravel(),
        ])
    )
    border_labels = border_labels[border_labels != 0]
    if border_labels.size == 0:
        return np.zeros_like(candidate_bg, dtype=bool)
    return np.isin(labels, border_labels)


def _detect_uniform_bg_alpha(rgb: np.ndarray) -> Optional[np.ndarray]:
    """
    Detect solid white/light, black/dark, or fake PNG checkerboard backgrounds
    using perimeter statistics and border-connected flood masking.
    Returns an uint8 alpha mask (255 = foreground, 0 = background) or None.
    """
    h, w, _ = rgb.shape
    pad = max(2, min(5, h // 20, w // 20))
    top = rgb[:pad, :, :].reshape(-1, 3)
    bot = rgb[h - pad :, :, :].reshape(-1, 3)
    left = rgb[:, :pad, :].reshape(-1, 3)
    right = rgb[:, w - pad :, :].reshape(-1, 3)
    perim = np.concatenate([top, bot, left, right], axis=0).astype(np.int16)

    p_max = perim.max(axis=1)
    p_min = perim.min(axis=1)
    p_sat = p_max - p_min
    p_lum = perim.mean(axis=1)

    rgb16 = rgb.astype(np.int16)
    c_max = rgb16.max(axis=2)
    c_min = rgb16.min(axis=2)
    c_sat = c_max - c_min

    # 1. White / off-white background (most Pinterest sticker pins & sticker sheets)
    light_frac = np.mean((p_min >= 212) & (p_sat <= 32))
    if light_frac >= 0.48:
        cand_bg = (c_min >= 212) & (c_sat <= 34)
        bg = _perimeter_connected_mask(cand_bg)
        fg_frac = 1.0 - float(bg.mean())
        if 0.05 <= fg_frac <= 0.90:
            return np.where(bg, 0, 255).astype(np.uint8)

    # 2. Fake gray-and-white PNG checkerboard background
    checker_light = (p_min >= 235) & (p_sat <= 16)
    checker_gray = (p_min >= 178) & (p_max <= 234) & (p_sat <= 20)
    if np.mean(checker_light) >= 0.18 and np.mean(checker_gray) >= 0.18 and np.mean(checker_light | checker_gray) >= 0.60:
        cand_bg = (c_min >= 176) & (c_sat <= 22)
        bg = _perimeter_connected_mask(cand_bg)
        fg_frac = 1.0 - float(bg.mean())
        if 0.05 <= fg_frac <= 0.88:
            return np.where(bg, 0, 255).astype(np.uint8)

    # 3. Solid black / near-black background (common on goth/emo/skate sticker sheets)
    dark_frac = np.mean((p_max <= 38) & (p_sat <= 30))
    if dark_frac >= 0.52 and np.median(p_lum) <= 28:
        cand_bg = (c_max <= 36) & (c_sat <= 30)
        bg = _perimeter_connected_mask(cand_bg)
        fg_frac = 1.0 - float(bg.mean())
        if 0.05 <= fg_frac <= 0.88:
            return np.where(bg, 0, 255).astype(np.uint8)

    return None


def apply_diecut_style(
    rgba_crop: np.ndarray,
    border_ratio: float = 0.042,
    add_shadow: bool = True,
    max_side: int = 520,
) -> Image.Image:
    """
    Given a tight RGBA numpy array of a single sticker, clean its alpha channel,
    add a smooth anti-aliased white die-cut contour (unless it already has a clean white border),
    and add a subtle drop shadow for depth.
    """
    h, w, _ = rgba_crop.shape
    scale = min(1.0, float(max_side) / float(max(h, w)))
    if scale < 1.0:
        nh, nw = max(32, int(round(h * scale))), max(32, int(round(w * scale)))
        rgba_crop = cv2.resize(rgba_crop, (nw, nh), interpolation=cv2.INTER_AREA)
        h, w = nh, nw

    alpha = rgba_crop[:, :, 3].astype(np.float32)
    # Remove tiny 1-2px dust specks outside main sticker
    fg_bin = (alpha > 90).astype(np.uint8)
    fg_bin = cv2.morphologyEx(fg_bin, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if fg_bin.sum() < 64:
        fg_bin = (alpha > 40).astype(np.uint8)

    stroke_px = max(3, min(16, int(round(max(h, w) * border_ratio))))
    pad = stroke_px + (8 if add_shadow else 3)

    canvas_h, canvas_w = h + 2 * pad, w + 2 * pad
    rgb_pad = np.zeros((canvas_h, canvas_w, 3), dtype=np.float32)
    alpha_pad = np.zeros((canvas_h, canvas_w), dtype=np.float32)
    fg_pad = np.zeros((canvas_h, canvas_w), dtype=np.uint8)

    rgb_pad[pad : pad + h, pad : pad + w] = rgba_crop[:, :, :3].astype(np.float32)
    alpha_pad[pad : pad + h, pad : pad + w] = cv2.GaussianBlur(alpha, (3, 3), 0.6)
    fg_pad[pad : pad + h, pad : pad + w] = fg_bin

    # Smooth Euclidean distance outside the opaque sticker silhouette
    dist_out = cv2.distanceTransform(1 - fg_pad, cv2.DIST_L2, 5)
    border_alpha = np.clip((float(stroke_px) + 0.8 - dist_out) / 1.4, 0.0, 1.0) * 255.0

    # Composite sticker over solid white die-cut backing
    fg_a = np.clip(alpha_pad / 255.0, 0.0, 1.0)
    bg_a = np.clip(border_alpha / 255.0, 0.0, 1.0)
    out_a = fg_a + bg_a * (1.0 - fg_a)

    safe_out_a = np.maximum(out_a, 1e-5)
    out_rgb = (
        rgb_pad * fg_a[:, :, None] + 255.0 * bg_a[:, :, None] * (1.0 - fg_a[:, :, None])
    ) / safe_out_a[:, :, None]

    sticker_rgba = np.zeros((canvas_h, canvas_w, 4), dtype=np.uint8)
    sticker_rgba[:, :, :3] = np.clip(out_rgb, 0, 255).astype(np.uint8)
    sticker_rgba[:, :, 3] = np.clip(out_a * 255.0, 0, 255).astype(np.uint8)

    pil_sticker = Image.fromarray(sticker_rgba, mode="RGBA")

    if add_shadow:
        shadow_alpha = pil_sticker.split()[3].filter(ImageFilter.GaussianBlur(radius=2.5))
        shadow_np = (np.array(shadow_alpha, dtype=np.float32) * 0.26).astype(np.uint8)
        shadow_layer = Image.new("RGBA", pil_sticker.size, (0, 0, 0, 0))
        shadow_img = np.zeros((canvas_h, canvas_w, 4), dtype=np.uint8)
        shadow_img[:, :, 3] = shadow_np
        shadow_layer.paste(Image.fromarray(shadow_img, mode="RGBA"), (1, 2))
        pil_sticker = Image.alpha_composite(shadow_layer, pil_sticker)

    bbox = pil_sticker.getbbox()
    if bbox:
        pil_sticker = pil_sticker.crop(bbox)
    return pil_sticker


def _split_components(rgba: np.ndarray, min_px: int = 52) -> List[np.ndarray]:
    """
    Detect whether `rgba` is a multi-sticker sheet or a single sticker,
    returning clean tight RGBA crops for each valid sticker component.
    """
    h, w, _ = rgba.shape
    img_area = float(h * w)
    alpha = rgba[:, :, 3]
    fg = (alpha > 60).astype(np.uint8)

    # Clean tiny noise, then bridge small gaps within a single sticker
    fg_clean = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    bridge = max(4, int(round(min(h, w) * 0.014)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bridge * 2 + 1, bridge * 2 + 1))
    fg_grouped = cv2.dilate(fg_clean, kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_grouped, connectivity=8)
    valid_crops: List[np.ndarray] = []

    for lbl in range(1, num_labels):
        x, y, cw, ch, _ = stats[lbl]
        if cw < min_px or ch < min_px:
            continue
        aspect = float(cw) / float(max(1, ch))
        if aspect < 0.20 or aspect > 4.8:
            continue
        box_area_ratio = float(cw * ch) / img_area
        if box_area_ratio < 0.012:
            continue

        comp_mask = (labels[y : y + ch, x : x + cw] == lbl)
        crop = rgba[y : y + ch, x : x + cw].copy()
        crop[:, :, 3] = np.where(comp_mask, crop[:, :, 3], 0)

        # Tighten to actual non-dilated alpha inside this component
        nz = cv2.findNonZero((crop[:, :, 3] > 35).astype(np.uint8))
        if nz is None:
            continue
        tx, ty, tw, th = cv2.boundingRect(nz)
        if tw < min_px or th < min_px:
            continue
        crop = crop[ty : ty + th, tx : tx + tw]

        fill_ratio = float(np.mean(crop[:, :, 3] > 80))
        # Reject nearly-empty wisps, foggy uncertain masks, and solid un-segmented blocks (>0.92 fill)
        if fill_ratio < 0.16 or fill_ratio > 0.92:
            continue
        fg_pixels_alpha = crop[:, :, 3][crop[:, :, 3] > 35]
        if fg_pixels_alpha.size == 0 or float(np.mean(fg_pixels_alpha)) < 215.0:
            continue

        # Reject unsplit mini-sticker clusters (too many tiny disconnected foreground islands in one crop)
        raw_islands, _, island_stats, _ = cv2.connectedComponentsWithStats((crop[:, :, 3] > 80).astype(np.uint8), connectivity=8)
        sig_islands = int(np.sum(island_stats[1:, cv2.CC_STAT_AREA] >= 36)) if raw_islands > 1 else 1
        if sig_islands > 9:
            continue

        valid_crops.append(crop)

    # Sort largest-ish / top-to-bottom and cap per sheet
    valid_crops.sort(key=lambda c: c.shape[0] * c.shape[1], reverse=True)
    return valid_crops[:16]


def extract_stickers_from_image(
    img: Image.Image,
    use_rembg: bool = True,
    border_ratio: float = 0.042,
    add_shadow: bool = True,
) -> List[Image.Image]:
    """
    Convert a raw image (transparent PNG, white/black/checkerboard JPEG, or multi-sticker sheet)
    into one or more ready-to-paste RGBA die-cut stickers.
    """
    rgba_pil = img.convert("RGBA")
    w, h = rgba_pil.size
    if w < 56 or h < 56:
        return []

    # Cap huge raw images for fast processing
    if max(w, h) > 1400:
        s = 1400.0 / float(max(w, h))
        rgba_pil = rgba_pil.resize((int(w * s), int(h * s)), Image.Resampling.LANCZOS)

    rgba = np.array(rgba_pil, dtype=np.uint8)
    alpha = rgba[:, :, 3]

    # Case A: Image already has genuine transparency
    trans_frac = float(np.mean(alpha < 30))
    if 0.08 <= trans_frac <= 0.94:
        crops = _split_components(rgba)
        if crops:
            return [apply_diecut_style(c, border_ratio=border_ratio, add_shadow=add_shadow) for c in crops]

    # Case B: Uniform white / black / checkerboard background (including multi-sticker sheets!)
    rgb = rgba[:, :, :3]
    detected_alpha = _detect_uniform_bg_alpha(rgb)
    if detected_alpha is not None:
        rgba_cut = rgba.copy()
        rgba_cut[:, :, 3] = detected_alpha
        crops = _split_components(rgba_cut)
        if crops:
            return [apply_diecut_style(c, border_ratio=border_ratio, add_shadow=add_shadow) for c in crops]

    # Case C: Complex background -> use fast direct u2netp ONNX mask cutout
    if use_rembg:
        mask_l = predict_u2net_mask(rgba_pil, model_name="u2netp")
        if mask_l is not None:
            cut_np = rgba.copy()
            cut_np[:, :, 3] = np.array(mask_l, dtype=np.uint8)
            crops = _split_components(cut_np)
            if crops:
                return [apply_diecut_style(c, border_ratio=border_ratio, add_shadow=add_shadow) for c in crops[:3]]

    return []


def is_Likely_sticker_sheet(rgb: np.ndarray) -> bool:
    """Quick check so multi-sticker sheets on white backgrounds aren't mistaken for single memes."""
    alpha = _detect_uniform_bg_alpha(rgb)
    if alpha is None:
        return False
    rgba = np.dstack([rgb, alpha])
    crops = _split_components(rgba)
    return len(crops) >= 3


def prepare_meme_card(
    img: Image.Image,
    max_side: int = 520,
    corner_radius_ratio: float = 0.025,
) -> Optional[Image.Image]:
    """
    Validate and format a rectangular Russian/Y2K/emo/skate meme image for upright collage placement.
    Rejects tiny thumbnails, extreme aspect banners, blank images, and multi-sticker sheets.
    """
    rgb_pil = img.convert("RGB")
    w, h = rgb_pil.size
    if w < 140 or h < 140:
        return None
    aspect = float(w) / float(h)
    if aspect < 0.52 or aspect > 1.85:
        return None

    rgb = np.array(rgb_pil, dtype=np.uint8)
    if float(rgb.std()) < 18.0:
        return None
    if is_Likely_sticker_sheet(rgb):
        return None

    scale = min(1.0, float(max_side) / float(max(w, h)))
    if scale < 1.0:
        w, h = int(round(w * scale)), int(round(h * scale))
        rgb_pil = rgb_pil.resize((w, h), Image.Resampling.LANCZOS)

    rgba_pil = rgb_pil.convert("RGBA")
    radius = int(round(min(w, h) * corner_radius_ratio))
    if radius >= 2:
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.rectangle(mask, (radius, 0), (w - radius, h), 255, -1)
        cv2.rectangle(mask, (0, radius), (w, h - radius), 255, -1)
        for cx, cy in [
            (radius, radius),
            (w - radius - 1, radius),
            (radius, h - radius - 1),
            (w - radius - 1, h - radius - 1),
        ]:
            cv2.circle(mask, (cx, cy), radius, 255, -1)
        mask_img = Image.fromarray(mask, mode="L").filter(ImageFilter.GaussianBlur(radius=0.5))
        rgba_pil.putalpha(mask_img)

    # Subtle drop shadow so rectangular memes sit cleanly on top of walls/stickers
    pad = 6
    cw, ch = w + 2 * pad, h + 2 * pad
    shadow = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    sh_a = rgba_pil.split()[3].filter(ImageFilter.GaussianBlur(radius=3.0))
    sh_np = np.zeros((h, w, 4), dtype=np.uint8)
    sh_np[:, :, 3] = (np.array(sh_a, dtype=np.float32) * 0.32).astype(np.uint8)
    shadow.paste(Image.fromarray(sh_np, mode="RGBA"), (pad + 1, pad + 2))

    card_layer = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    card_layer.paste(rgba_pil, (pad, pad))
    out = Image.alpha_composite(shadow, card_layer)
    bbox = out.getbbox()
    return out.crop(bbox) if bbox else out


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert raw sticker/meme images into clean collage assets.")
    parser.add_argument("input_dir", type=Path, help="Folder of raw images")
    parser.add_argument("-o", "--output-dir", type=Path, required=True, help="Destination folder for PNG assets")
    parser.add_argument("--mode", choices=["sticker", "meme"], default="sticker")
    parser.add_argument("--no-rembg", action="store_true", help="Disable rembg fallback for complex backgrounds")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    saved = 0
    for idx, p in enumerate(sorted(args.input_dir.iterdir())):
        if p.suffix.lower() not in exts:
            continue
        try:
            im = Image.open(p)
        except Exception:
            continue
        if args.mode == "sticker":
            stickers = extract_stickers_from_image(im, use_rembg=not args.no_rembg)
            for s_idx, st in enumerate(stickers):
                out_path = args.output_dir / f"{p.stem}_{idx:03d}_{s_idx:02d}.png"
                st.save(out_path, "PNG")
                saved += 1
        else:
            card = prepare_meme_card(im)
            if card is not None:
                out_path = args.output_dir / f"{p.stem}_{idx:03d}.png"
                card.save(out_path, "PNG")
                saved += 1

    print(f"Processed {args.input_dir} -> saved {saved} {args.mode}(s) into {args.output_dir}")


if __name__ == "__main__":
    main()
