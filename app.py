#!/usr/bin/env python3
"""
Cloud entrypoint for Render.com Free Tier (512 MB RAM, Docker + Telegram Webhook)
and any VPS/local machine (automatic Long Polling fallback when WEBHOOK_URL is unset).

Low-RAM optimizations:
  - Uses lightweight 4.6 MB `u2netp.onnx` (`LOW_RAM=1`) + residual prop salience
  - Loads pre-computed `_dhash_cache.json` (<10ms startup, <1 MB RAM for 276 assets)
  - Opens sticker PNGs lazily from disk only for placed items + calls `gc.collect()`
  - Processes Telegram updates sequentially on 1 worker thread (`max_workers=1`) while
    returning HTTP 200 OK to Telegram Webhooks immediately (<5ms) to prevent retries/OOM.
"""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import gc
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import threading
import time
import traceback
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from PIL import Image
import requests

BASE_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = BASE_DIR
CACHE_DIR = BASE_DIR / "resources" / "cache"
os.environ.setdefault("U2NET_HOME", str(BASE_DIR / "resources" / "models"))

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import make_collage as mc  # noqa: E402
from sticker_cutout import get_rembg_session  # noqa: E402


BOT_STATUS: Dict[str, object] = {
    "status": "starting",
    "mode": "initializing",
    "bot_username": None,
    "started_at": int(time.time()),
    "memes": 0,
    "skate_stickers": 0,
    "y2k_stickers": 0,
    "photos_processed": 0,
}


@dataclass
class PhotoSession:
    photo_id: str
    src_jpeg_bytes: bytes
    size: Tuple[int, int]
    forbidden_packed: bytes
    layout: str
    skate_ratio: float
    density: str
    grade: str
    seed: int


class CollageEngine:
    """Low-RAM, thread-safe collage engine storing compact compressed photo/mask sessions."""

    def __init__(self, cache_dir: Path = CACHE_DIR, max_cached_photos: int = 6) -> None:
        self.cache_dir = cache_dir
        self.max_cached_photos = max_cached_photos
        self.low_ram = os.environ.get("LOW_RAM", "1") == "1"
        self._lock = threading.Lock()
        self.memes: List[mc.AssetItem] = []
        self.skate_stickers: List[mc.AssetItem] = []
        self.y2k_stickers: List[mc.AssetItem] = []
        self.sessions: "OrderedDict[str, PhotoSession]" = OrderedDict()

    def warmup(self) -> None:
        t0 = time.time()
        m, s, y = self.reload_pools()
        if not self.low_ram:
            get_rembg_session("u2net_human_seg")
        get_rembg_session("u2netp")
        print(
            f"[bot] Warmed in {time.time() - t0:.2f}s (LOW_RAM={int(self.low_ram)}): "
            f"{m} memes | {s} skate | {y} emo/Y2K"
        )

    def reload_pools(self) -> Tuple[int, int, int]:
        dhash_index: Dict[str, Dict[str, int]] = {}
        idx_path = self.cache_dir / "_dhash_cache.json"
        if idx_path.exists():
            try:
                dhash_index = json.loads(idx_path.read_text(encoding="utf-8"))
            except Exception:
                dhash_index = {}

        memes = mc.load_png_pool(self.cache_dir / "memes", lazy=self.low_ram, dhash_map=dhash_index.get("memes"))
        skate = mc.load_png_pool(
            self.cache_dir / "stickers_skate", lazy=self.low_ram, dhash_map=dhash_index.get("stickers_skate")
        )
        y2k = mc.load_png_pool(
            self.cache_dir / "stickers_y2k", lazy=self.low_ram, dhash_map=dhash_index.get("stickers_y2k")
        )
        with self._lock:
            self.memes = memes
            self.skate_stickers = skate
            self.y2k_stickers = y2k
        BOT_STATUS["memes"] = len(memes)
        BOT_STATUS["skate_stickers"] = len(skate)
        BOT_STATUS["y2k_stickers"] = len(y2k)
        return len(memes), len(skate), len(y2k)

    def register_photo(
        self,
        photo_id: str,
        raw_bytes: bytes,
        layout: str = "auto",
        skate_ratio: float = 0.56,
        density: str = "insane",
        grade: str = "digicam",
        protect_boxes: Tuple[str, ...] = (),
        max_side: int = 1080,
    ) -> PhotoSession:
        src = Image.open(BytesIO(raw_bytes)).convert("RGB")
        if max(src.size) > max_side:
            s = float(max_side) / float(max(src.size))
            src = src.resize((int(round(src.width * s)), int(round(src.height * s))), Image.Resampling.LANCZOS)

        w, h = src.size
        forbidden = mc.build_forbidden_mask(src, protect_boxes=protect_boxes)
        chosen_layout = mc.choose_layout(forbidden) if layout == "auto" else layout

        # Store compact JPEG + bit-packed mask (~250 KB per photo instead of ~10 MB)
        src_buf = BytesIO()
        src.save(src_buf, "JPEG", quality=95, subsampling=0)
        packed_mask = np.packbits(forbidden.ravel()).tobytes()
        src.close()
        del forbidden

        sess = PhotoSession(
            photo_id=photo_id,
            src_jpeg_bytes=src_buf.getvalue(),
            size=(w, h),
            forbidden_packed=packed_mask,
            layout=chosen_layout,
            skate_ratio=skate_ratio,
            density=density,
            grade=grade,
            seed=random.randint(1, 999_999),
        )
        with self._lock:
            self.sessions[photo_id] = sess
            self.sessions.move_to_end(photo_id)
            while len(self.sessions) > self.max_cached_photos:
                self.sessions.popitem(last=False)
        return sess

    def get_session(self, photo_id: str) -> Optional[PhotoSession]:
        with self._lock:
            sess = self.sessions.get(photo_id)
            if sess is not None:
                self.sessions.move_to_end(photo_id)
            return sess

    def render_session(self, sess: PhotoSession, need_png: bool = False) -> Tuple[bytes, Optional[bytes], Dict[str, object]]:
        with self._lock:
            memes = list(self.memes)
            skate = list(self.skate_stickers)
            y2k = list(self.y2k_stickers)

        if not skate and not y2k:
            raise RuntimeError("Sticker cache is empty!")

        w, h = sess.size
        src_rgb = Image.open(BytesIO(sess.src_jpeg_bytes)).convert("RGB")
        forbidden = np.unpackbits(np.frombuffer(sess.forbidden_packed, dtype=np.uint8))[: w * h].reshape((h, w))

        rng = random.Random(sess.seed)
        graded_rgb = mc.apply_base_grade(src_rgb, grade=sess.grade, rng=rng)
        src_rgb.close()
        canvas = graded_rgb.convert("RGBA")
        graded_rgb.close()
        occupied = np.zeros((h, w), dtype=np.uint8)

        memes_placed = mc.place_memes_unclipped(
            canvas=canvas,
            forbidden=forbidden,
            occupied=occupied,
            memes=memes,
            layout=sess.layout,
            rng=rng,
        )

        zone_mask = mc.build_sticker_zone(sess.layout, w, h, forbidden)
        total_budget, hero_budget = mc.DENSITY_PRESETS.get(sess.density, mc.DENSITY_PRESETS["insane"])

        stickers_placed, unique_brands = mc.pack_stickers_unclipped(
            canvas=canvas,
            zone_mask=zone_mask,
            forbidden=forbidden,
            occupied=occupied,
            skate_pool=skate,
            y2k_pool=y2k,
            skate_ratio=sess.skate_ratio,
            max_stickers=total_budget,
            hero_count=hero_budget,
            rng=rng,
        )

        jpg_buf = BytesIO()
        canvas.convert("RGB").save(jpg_buf, "JPEG", quality=94, subsampling=0)
        jpg_bytes = jpg_buf.getvalue()

        png_bytes: Optional[bytes] = None
        if need_png:
            png_buf = BytesIO()
            canvas.save(png_buf, "PNG")
            png_bytes = png_buf.getvalue()

        canvas.close()
        del occupied, zone_mask, forbidden
        gc.collect()

        BOT_STATUS["photos_processed"] = int(BOT_STATUS.get("photos_processed", 0)) + 1

        stats = {
            "layout": sess.layout,
            "memes_placed": memes_placed,
            "stickers_placed": stickers_placed,
            "unique_brands": unique_brands,
            "skate_pct": int(round(sess.skate_ratio * 100)),
            "grade": sess.grade,
            "seed": sess.seed,
        }
        return jpg_bytes, png_bytes, stats


def parse_caption_options(caption: str) -> Dict[str, object]:
    low = (caption or "").lower().strip()
    opts: Dict[str, object] = {
        "layout": "auto",
        "skate_ratio": 0.56,
        "density": "insane",
        "grade": "digicam",
        "protect_boxes": (),
    }
    if not low:
        return opts

    for lay in ("arch", "columns", "street", "auto"):
        if lay in low:
            opts["layout"] = lay
            break
    if "колонк" in low:
        opts["layout"] = "columns"
    elif "арк" in low or "стен" in low:
        opts["layout"] = "arch"
    elif "улиц" in low or "стрит" in low:
        opts["layout"] = "street"

    if any(k in low for k in ("raw", "none", "orig", "без фильтра", "ориг")):
        opts["grade"] = "none"
    elif "flash" in low or "вспышк" in low:
        opts["grade"] = "flash"

    for dens in ("low", "medium", "high", "insane"):
        if dens in low:
            opts["density"] = dens
            break

    if "больше скейт" in low or "more skate" in low or "full skate" in low:
        opts["skate_ratio"] = 0.78
    elif "больше эмо" in low or "more emo" in low:
        opts["skate_ratio"] = 0.30

    m_ratio = re.search(r"skate\s*(\d{2,3})", low)
    if m_ratio:
        opts["skate_ratio"] = max(0, min(100, int(m_ratio.group(1)))) / 100.0

    boxes = re.findall(r"protect\s+([0-9.,]+)", low)
    if boxes:
        opts["protect_boxes"] = tuple(boxes)

    return opts


def build_keyboard(sess: PhotoSession) -> Dict[str, object]:
    pid = sess.photo_id
    next_skate_label = "⚖️ Скейт 55%" if sess.skate_ratio >= 0.70 else "🛹 Скейт 78%"
    next_grade_label = "🎨 Ориг. цвета" if sess.grade != "none" else "📷 Digicam"
    return {
        "inline_keyboard": [
            [
                {"text": "🔄 Другой рандом", "callback_data": f"reroll:{pid}"},
                {"text": "📎 PNG без сжатия", "callback_data": f"png:{pid}"},
            ],
            [
                {"text": ("✅ " if sess.layout == "arch" else "") + "arch", "callback_data": f"lay:arch:{pid}"},
                {"text": ("✅ " if sess.layout == "columns" else "") + "columns", "callback_data": f"lay:columns:{pid}"},
                {"text": ("✅ " if sess.layout == "street" else "") + "street", "callback_data": f"lay:street:{pid}"},
            ],
            [
                {"text": next_skate_label, "callback_data": f"skate:{pid}"},
                {"text": next_grade_label, "callback_data": f"grade:{pid}"},
            ],
        ]
    }


def format_caption(stats: Dict[str, object]) -> str:
    return (
        f"✨ {stats['layout']} · {stats['stickers_placed']} стикеров "
        f"({stats['unique_brands']} брендов/тем) · {stats['memes_placed']} мемов · "
        f"скейт {stats['skate_pct']}% · {stats['grade']}"
    )


class TelegramBot:
    def __init__(self, token: str, engine: CollageEngine, allowed_users: Optional[Set[int]] = None) -> None:
        self.token = token
        self.base_url = f"https://api.telegram.org/bot{token}"
        self.file_base_url = f"https://api.telegram.org/file/bot{token}"
        self.hook_secret = hashlib.sha256(token.encode("utf-8")).hexdigest()[:24]
        self.engine = engine
        self.allowed_users = allowed_users or set()
        self.http = requests.Session()
        self._refreshing = False
        self._seen_lock = threading.Lock()
        self._seen_updates: "OrderedDict[int, None]" = OrderedDict()
        # Single worker thread guarantees low peak RAM (<220 MB) even if 2 photos arrive together
        self.worker = ThreadPoolExecutor(max_workers=1)

    def api(self, method: str, data: Optional[dict] = None, files: Optional[dict] = None, timeout: int = 45) -> dict:
        r = self.http.post(f"{self.base_url}/{method}", data=data, files=files, timeout=timeout)
        r.raise_for_status()
        res = r.json()
        if not res.get("ok"):
            raise RuntimeError(f"Telegram API {method} failed: {res}")
        return res["result"]

    def download_file(self, file_id: str) -> bytes:
        info = self.api("getFile", data={"file_id": file_id}, timeout=20)
        file_path = info["file_path"]
        r = self.http.get(f"{self.file_base_url}/{file_path}", timeout=45)
        r.raise_for_status()
        return r.content

    def send_text(self, chat_id: int, text: str, reply_to: Optional[int] = None) -> None:
        payload = {"chat_id": chat_id, "text": text, "parse_mode": "HTML"}
        if reply_to:
            payload["reply_to_message_id"] = reply_to
        self.api("sendMessage", data=payload)

    def send_action(self, chat_id: int, action: str = "upload_photo") -> None:
        try:
            self.api("sendChatAction", data={"chat_id": chat_id, "action": action}, timeout=10)
        except Exception:
            pass

    def _is_allowed(self, user_id: Optional[int]) -> bool:
        if not self.allowed_users:
            return True
        return user_id in self.allowed_users

    def submit_update(self, upd: dict) -> None:
        upd_id = upd.get("update_id")
        if isinstance(upd_id, int):
            with self._seen_lock:
                if upd_id in self._seen_updates:
                    return
                self._seen_updates[upd_id] = None
                while len(self._seen_updates) > 500:
                    self._seen_updates.popitem(last=False)
        self.worker.submit(self._process_update_safe, upd)

    def _process_update_safe(self, upd: dict) -> None:
        try:
            self.process_update(upd)
        except Exception:
            traceback.print_exc()

    def process_update(self, upd: dict) -> None:
        if "callback_query" in upd:
            cb = upd["callback_query"]
            uid = (cb.get("from") or {}).get("id")
            if self._is_allowed(uid):
                self.handle_callback(cb)
            return

        msg = upd.get("message")
        if not msg:
            return
        uid = (msg.get("from") or {}).get("id")
        chat_id = msg["chat"]["id"]
        msg_id = msg["message_id"]
        if not self._is_allowed(uid):
            self.send_text(chat_id, "🔒 Это личный бот.", reply_to=msg_id)
            return

        text = msg.get("text") or ""
        if text.startswith("/"):
            self.handle_command(chat_id, msg_id, text)
            return

        caption = msg.get("caption") or ""
        if msg.get("photo"):
            self.handle_photo(chat_id, msg_id, msg["photo"][-1]["file_id"], caption)
        elif msg.get("document") and str(msg["document"].get("mime_type", "")).startswith("image/"):
            self.handle_photo(chat_id, msg_id, msg["document"]["file_id"], caption)

    def handle_command(self, chat_id: int, msg_id: int, text: str) -> None:
        cmd = text.split()[0].lower()
        if cmd in ("/start", "/help"):
            m, s, y = len(self.engine.memes), len(self.engine.skate_stickers), len(self.engine.y2k_stickers)
            self.send_text(
                chat_id,
                "<b>🛹 Pinterest Skate Collage Bot (24/7 Cloud)</b>\n\n"
                "Кидай сюда любое фото с айфона (обычным фото или файлом без сжатия) — через пару секунд пришлю эдит.\n\n"
                "<b>Опции в подписи к фото (необязательно):</b>\n"
                "• <code>arch</code> / <code>columns</code> / <code>street</code> — режим раскладки\n"
                "• <code>raw</code> — родные цвета без digicam-фильтра\n"
                "• <code>flash</code> — вспышка 2007\n"
                "• <code>skate 80</code> или <code>больше скейта</code> — доля скейт-стикеров\n\n"
                f"<b>База:</b> {m} англ. мемов · {s} скейт-стикеров · {y} эмо/Y2K стикеров\n"
                "Команды: /stats · /refresh",
                reply_to=msg_id,
            )
        elif cmd == "/stats":
            m, s, y = len(self.engine.memes), len(self.engine.skate_stickers), len(self.engine.y2k_stickers)
            skate_brands = len({it.brand for it in self.engine.skate_stickers})
            y2k_themes = len({it.brand for it in self.engine.y2k_stickers})
            self.send_text(
                chat_id,
                f"📊 <b>База стикеров (24/7 Cloud):</b>\n"
                f"• Английские мемы: <b>{m}</b>\n"
                f"• Скейт-стикеры: <b>{s}</b> ({skate_brands} брендов)\n"
                f"• Эмо / Y2K стикеры: <b>{y}</b> ({y2k_themes} подтем)\n"
                f"• Всего ассетов: <b>{m + s + y}</b>",
                reply_to=msg_id,
            )
        elif cmd == "/refresh":
            if self._refreshing:
                self.send_text(chat_id, "⏳ Уже идёт обновление базы из Pinterest...", reply_to=msg_id)
                return
            self._refreshing = True
            self.send_text(chat_id, "🔄 Подтягиваю свежие английские мемы и стикеры из Pinterest...", reply_to=msg_id)
            threading.Thread(target=self._run_refresh_bg, args=(chat_id,), daemon=True).start()

    def _run_refresh_bg(self, chat_id: int) -> None:
        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS_DIR / "fetch_pinterest.py"),
                    "--cache-dir", str(CACHE_DIR),
                    "--memes-count", "8",
                    "--skate-count", "15",
                    "--y2k-count", "15",
                    "--max-per-tag", "6",
                ],
                capture_output=True,
                text=True,
                timeout=240,
            )
            m, s, y = self.engine.reload_pools()
            if proc.returncode == 0:
                self.send_text(chat_id, f"✅ База обновлена!\nМемы: {m} · Скейт: {s} · Эмо/Y2K: {y}")
            else:
                self.send_text(chat_id, f"⚠️ Обновление завершилось с кодом {proc.returncode}.\nБаза: {m}/{s}/{y}")
        except Exception as e:
            self.send_text(chat_id, f"❌ Ошибка обновления: {e}")
        finally:
            self._refreshing = False

    def handle_photo(self, chat_id: int, msg_id: int, file_id: str, caption: str) -> None:
        self.send_action(chat_id, "upload_photo")
        t0 = time.time()
        try:
            raw_bytes = self.download_file(file_id)
            opts = parse_caption_options(caption)
            pid = f"{chat_id}_{msg_id}"
            sess = self.engine.register_photo(
                photo_id=pid,
                raw_bytes=raw_bytes,
                layout=str(opts["layout"]),
                skate_ratio=float(opts["skate_ratio"]),
                density=str(opts["density"]),
                grade=str(opts["grade"]),
                protect_boxes=tuple(opts["protect_boxes"]),
            )
            jpg_bytes, _, stats = self.engine.render_session(sess, need_png=False)
            elapsed = time.time() - t0
            cap = f"{format_caption(stats)} ({elapsed:.1f}s)"
            self.api(
                "sendPhoto",
                data={
                    "chat_id": chat_id,
                    "reply_to_message_id": msg_id,
                    "caption": cap,
                    "reply_markup": json.dumps(build_keyboard(sess), ensure_ascii=False),
                },
                files={"photo": (f"collage_{pid}.jpg", jpg_bytes, "image/jpeg")},
            )
        except Exception as e:
            traceback.print_exc()
            self.send_text(chat_id, f"❌ Не удалось обработать фото: {e}", reply_to=msg_id)

    def handle_callback(self, cb: dict) -> None:
        cb_id = cb["id"]
        data = cb.get("data", "")
        msg = cb.get("message") or {}
        chat_id = msg.get("chat", {}).get("id")
        msg_id = msg.get("message_id")
        if not chat_id or not msg_id:
            return

        parts = data.split(":")
        action = parts[0]
        pid = parts[-1]
        sess = self.engine.get_session(pid)
        if sess is None:
            self.api("answerCallbackQuery", data={"callback_query_id": cb_id, "text": "Фото устарело (контейнер перезапускался) — скинь фото заново!"})
            return

        if action == "png":
            self.api("answerCallbackQuery", data={"callback_query_id": cb_id, "text": "Готовлю PNG без сжатия..."})
            self.send_action(chat_id, "upload_document")
            _, png_bytes, _ = self.engine.render_session(sess, need_png=True)
            self.api(
                "sendDocument",
                data={"chat_id": chat_id, "reply_to_message_id": msg_id, "caption": "📎 PNG без сжатия"},
                files={"document": (f"skate_collage_{sess.seed}.png", png_bytes, "image/png")},
            )
            return

        if action == "reroll":
            sess.seed = random.randint(1, 999_999)
            toast = "🔄 Перемешиваю стикеры и мемы..."
        elif action == "lay" and len(parts) == 3:
            sess.layout = parts[1]
            sess.seed = random.randint(1, 999_999)
            toast = f"📐 Раскладка: {sess.layout}"
        elif action == "skate":
            sess.skate_ratio = 0.55 if sess.skate_ratio >= 0.70 else 0.78
            sess.seed = random.randint(1, 999_999)
            toast = f"🛹 Скейт-стикеры: {int(sess.skate_ratio * 100)}%"
        elif action == "grade":
            sess.grade = "none" if sess.grade != "none" else "digicam"
            toast = f"🎨 Фильтр: {sess.grade}"
        else:
            self.api("answerCallbackQuery", data={"callback_query_id": cb_id})
            return

        self.api("answerCallbackQuery", data={"callback_query_id": cb_id, "text": toast})
        self.send_action(chat_id, "upload_photo")
        try:
            t0 = time.time()
            jpg_bytes, _, stats = self.engine.render_session(sess, need_png=False)
            elapsed = time.time() - t0
            cap = f"{format_caption(stats)} ({elapsed:.1f}s)"
            media_obj = {"type": "photo", "media": "attach://photo", "caption": cap}
            self.api(
                "editMessageMedia",
                data={
                    "chat_id": chat_id,
                    "message_id": msg_id,
                    "media": json.dumps(media_obj, ensure_ascii=False),
                    "reply_markup": json.dumps(build_keyboard(sess), ensure_ascii=False),
                },
                files={"photo": (f"collage_{sess.seed}.jpg", jpg_bytes, "image/jpeg")},
            )
        except Exception as e:
            traceback.print_exc()
            self.send_text(chat_id, f"❌ Ошибка пересборки: {e}")

    def setup_webhook(self, public_base_url: str) -> None:
        base = public_base_url.rstrip("/")
        hook_url = f"{base}/webhook/{self.hook_secret}"
        me = self.api("getMe", timeout=15)
        BOT_STATUS["bot_username"] = me.get("username")
        self.api(
            "setWebhook",
            data={
                "url": hook_url,
                "allowed_updates": json.dumps(["message", "callback_query"]),
                "drop_pending_updates": "false",
            },
            timeout=20,
        )
        BOT_STATUS["status"] = "running"
        BOT_STATUS["mode"] = "webhook"
        print(f"[bot] Webhook active for @{me.get('username')} -> {base}/webhook/<secret>")

    def run_polling_forever(self) -> None:
        me = self.api("getMe", timeout=15)
        BOT_STATUS["bot_username"] = me.get("username")
        self.api("deleteWebhook", data={"drop_pending_updates": "false"}, timeout=15)
        BOT_STATUS["status"] = "running"
        BOT_STATUS["mode"] = "polling"
        print(f"[bot] Polling active for @{me.get('username')}...")
        offset = 0
        while True:
            try:
                updates = self.api(
                    "getUpdates",
                    data={"offset": offset, "timeout": 30, "allowed_updates": json.dumps(["message", "callback_query"])},
                    timeout=40,
                )
                for upd in updates:
                    offset = max(offset, upd["update_id"] + 1)
                    self.submit_update(upd)
            except KeyboardInterrupt:
                print("\n[bot] Stopped.")
                break
            except Exception as e:
                print(f"[bot] Poll error (retrying in 4s): {e}")
                time.sleep(4)


def make_http_handler(bot_ref: Dict[str, Optional[TelegramBot]]):
    class BotHTTPHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            body = json.dumps(BOT_STATUS, ensure_ascii=False, indent=2).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_HEAD(self) -> None:  # noqa: N802
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            bot = bot_ref.get("bot")
            if bot is None or self.path != f"/webhook/{bot.hook_secret}":
                self.send_response(404)
                self.end_headers()
                return

            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                upd = json.loads(raw.decode("utf-8"))
                bot.submit_update(upd)
            except Exception:
                traceback.print_exc()

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"ok":true}')

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

    return BotHTTPHandler


def main() -> None:
    try:
        sys.stdout.reconfigure(line_buffering=True)
        sys.stderr.reconfigure(line_buffering=True)
    except Exception:
        pass

    bot_ref: Dict[str, Optional[TelegramBot]] = {"bot": None}
    port = int(os.environ.get("PORT", "10000"))
    server = ThreadingHTTPServer(("0.0.0.0", port), make_http_handler(bot_ref))
    http_thread = threading.Thread(target=server.serve_forever, daemon=True)
    http_thread.start()
    print(f"[http] Listening on 0.0.0.0:{port}")

    engine = CollageEngine(cache_dir=CACHE_DIR)
    engine.warmup()

    token = os.environ.get("TG_BOT_TOKEN", "").strip()
    if not token:
        BOT_STATUS["status"] = "waiting_for_TG_BOT_TOKEN"
        print("[bot] TG_BOT_TOKEN not set; keeping HTTP server alive...")
        http_thread.join()
        return

    allowed_raw = os.environ.get("ALLOWED_USER_IDS", "").strip()
    allowed: Set[int] = {int(c.strip()) for c in allowed_raw.split(",") if c.strip().isdigit()}
    bot = TelegramBot(token=token, engine=engine, allowed_users=allowed)
    bot_ref["bot"] = bot

    webhook_base = (os.environ.get("WEBHOOK_URL") or os.environ.get("RENDER_EXTERNAL_URL") or "").strip()
    if webhook_base:
        for attempt in range(5):
            try:
                bot.setup_webhook(webhook_base)
                break
            except Exception as e:
                print(f"[bot] setWebhook attempt {attempt + 1} failed: {e}")
                time.sleep(3)
        http_thread.join()
    else:
        bot.run_polling_forever()


if __name__ == "__main__":
    main()
