#!/usr/bin/env python3
"""
Fetch diverse real stickers (25+ Skate Culture brands + 20+ Emo/Y2K/Alt sub-themes)
and English-only post-ironic/emo/skate rectangular memes from Pinterest (`i.pinimg.com`),
tag each saved asset by brand/theme (`<tag>__<hash>_s00.png`), enforce per-tag caps,
deduplicate perceptually (Hamming distance), and strictly exclude `SWAG`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import html
from io import BytesIO
import itertools
import json
from pathlib import Path
import re
import sys
import urllib.parse
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
from PIL import Image
import requests

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from sticker_cutout import extract_stickers_from_image, get_rembg_session, prepare_meme_card  # noqa: E402

DEFAULT_CACHE_DIR = SCRIPT_DIR.parent / "resources" / "cache"

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)

PINIMG_REGEX = re.compile(
    r"https?://i\.pinimg\.com/(?:originals|1200x|736x|600x|564x|474x|400x|236x)/[a-zA-Z0-9/_-]+\.(?:jpg|jpeg|png|webp)",
    re.IGNORECASE,
)

CYRILLIC_RE = re.compile(r"[а-яА-ЯёЁ]")

BANNED_PIN_TERMS = (
    "swag",
    "#swag",
    "blinkie",
    "blinkies",
    "stamp sheet",
    "buttons sheet",
)

# Each entry is (brand_or_theme_tag, pinterest_query)
DEFAULT_TAGGED_QUERIES: Dict[str, List[Tuple[str, str]]] = {
    "memes": [
        ("emo_meme", "2007 emo meme funny english"),
        ("scene_meme", "2000s scene kid meme funny"),
        ("cat_meme", "unhinged cat meme caption funny"),
        ("skate_meme", "skateboarding meme funny"),
        ("cursed_meme", "cursed reaction meme caption"),
        ("absurd_meme", "absurd shitpost meme english"),
        ("animal_meme", "silly dog animal caption meme"),
        ("anime_meme", "funny anime reaction meme english text"),
        ("alt_meme", "goth emo humor meme text"),
        ("ironic_meme", "post irony meme caption funny"),
    ],
    "stickers_skate": [
        ("palace", "palace skateboards tri ferg logo sticker -swag"),
        ("supreme", "supreme skateboard box logo sticker -swag"),
        ("thrasher", "thrasher magazine flame skategoat sticker -swag"),
        ("polar", "polar skate co big boy logo sticker -swag"),
        ("dime", "dime mtl skateboards logo sticker -swag"),
        ("fa", "fucking awesome skateboards sticker logo -swag"),
        ("hockey", "hockey skateboards sticker logo -swag"),
        ("baker", "baker skateboards logo deck sticker -swag"),
        ("blind", "blind skateboards reaper logo sticker -swag"),
        ("worldind", "world industries flameboy wet willy sticker -swag"),
        ("enjoi", "enjoi skateboards panda sticker -swag"),
        ("girl", "girl skateboards logo sticker -swag"),
        ("chocolate", "chocolate skateboards logo sticker -swag"),
        ("alien", "alien workshop skateboards sticker -swag"),
        ("element", "element skateboards logo sticker -swag"),
        ("antihero", "anti hero skateboards eagle sticker -swag"),
        ("krooked", "krooked skateboards gonz sticker -swag"),
        ("stussy", "stussy 8 ball crown dice sticker -swag"),
        ("dc", "dc shoes skate logo sticker -swag"),
        ("osiris", "osiris d3 skate shoe sticker cutout -swag"),
        ("vans", "vans off the wall checkerboard skateboard sticker -swag"),
        ("toymachine", "toy machine skateboards monster sticker -swag"),
        ("zero", "zero skateboards skull logo sticker -swag"),
        ("gx1000", "gx1000 bronze 56k skate sticker -swag"),
        ("spitfire", "spitfire wheels bighead logo sticker -swag"),
        ("santacruz", "santa cruz screaming hand skate sticker -swag"),
        ("indy", "independent trucks cross skate sticker -swag"),
        ("bones", "bones wheels powell peralta ripper sticker -swag"),
        ("vx1000", "sony vx1000 fisheye camcorder sticker cutout -swag"),
        ("decks", "skateboard deck trucks cutout sticker white background -swag"),
    ],
    "stickers_y2k": [
        ("skelanimals", "skelanimals emo sticker white background -swag"),
        ("emilystrange", "emily the strange goth sticker white background -swag"),
        ("rubygloom", "ruby gloom goth cartoon sticker -swag"),
        ("ponzi", "pon and zi emo sticker white background -swag"),
        ("kuromi", "kuromi goth punk sticker white background -swag"),
        ("hellokitty", "hello kitty goth emo punk sticker -swag"),
        ("gloomybear", "gloomy bear sticker white background -swag"),
        ("invaderzim", "invader zim gir sticker white background -swag"),
        ("domo", "domo kun 2000s sticker white background -swag"),
        ("happybunny", "its happy bunny 2000s sticker -swag"),
        ("misfits", "misfits crimson ghost punk rock band sticker -swag"),
        ("punkband", "my chemical romance deftones nirvana smiley sticker -swag"),
        ("cursedemoji", "cursed yellow emoji meme sticker white background -swag"),
        ("rageface", "trollface rage comic awesome face sticker -swag"),
        ("kirby", "cursed kirby knife sunglasses sticker -swag"),
        ("shadow", "shadow the hedgehog y2k sticker white background -swag"),
        ("skulls", "pink black emo skull crossbones bow sticker -swag"),
        ("hearts", "spiked emo broken winged heart sticker -swag"),
        ("gothcross", "chrome gothic cross tribal bat wings sticker -swag"),
        ("retro", "y2k flip phone digicam cassette cd sticker cutout -swag"),
        ("stars", "y2k chrome stars cyber sigilism spiderweb sticker -swag"),
        ("monsterhigh", "monster high skullette sticker -swag"),
        ("nyancat", "nyan cat pixel art 2000s sticker -swag"),
        ("alien", "y2k green alien ufo mushroom 8ball sticker -swag"),
        ("bluey2k", "blue aesthetic y2k cyber star butterfly sticker white background -swag"),
        ("greeny2k", "lime green toxic alien flame star y2k sticker white background -swag"),
        ("purpley2k", "purple goth bat butterfly crystal star y2k sticker white background -swag"),
        ("redy2k", "red devil heart cherry flame y2k sticker white background -swag"),
        ("yellowy2k", "yellow smiley lightning bolt sun star y2k sticker white background -swag"),
        ("chromey2k", "silver chrome metallic y2k heart star tribal sticker white background -swag"),
    ],
    "stickers_cute": [
        ("pinkbow", "coquette pink satin ribbon bow sticker white background -swag"),
        ("mymelody", "my melody pink kawaii cute sticker white background -swag"),
        ("cinnamoroll", "cinnamoroll pastel cute kawaii sticker white background -swag"),
        ("hkpink", "hello kitty pink ribbon coquette cute sticker white background -swag"),
        ("strawberry", "cute pink strawberry cherry cake kawaii sticker white background -swag"),
        ("pinkheart", "pastel pink sparkle heart wings coquette sticker white background -swag"),
        ("butterfly", "pink pastel aesthetic butterfly sparkles sticker white background -swag"),
        ("cutecat", "kawaii cute pink kitten kitty cat bow sticker white background -swag"),
        ("cutebunny", "cute pastel pink bunny rabbit kawaii sticker white background -swag"),
        ("teddybear", "cute pink teddy bear coquette ribbon sticker white background -swag"),
        ("ballet", "coquette pink ballet pointe shoes pearls sticker white background -swag"),
        ("flowers", "cute pink sakura rose daisy flower pastel sticker white background -swag"),
        ("makeup", "cute pink lip gloss perfume mirror coquette sticker white background -swag"),
        ("angelcute", "cute pink cherub angel cloud moon stars kawaii sticker white background -swag"),
        ("sweets", "cute pastel macaron cupcake ice cream milk kawaii sticker white background -swag"),
        ("loveletter", "pink love letter envelope heart stamp cute sticker white background -swag"),
        ("chibi", "pastel pink kawaii anime chibi girl cute sticker white background -swag"),
        ("sparkles", "cute pink stars glitter fairy dust pastel sticker white background -swag"),
        ("pompom", "pompompurin pochacco pastel kawaii sticker white background -swag"),
        ("lace", "coquette pink pearl heart locket cameo sticker white background -swag"),
    ],
}


def _pin_hash(url: str) -> str:
    return Path(urllib.parse.urlparse(url).path).stem.lower()


def _sanitize_tag(tag: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "", tag.lower())
    return cleaned[:16] or "misc"


def _upgrade_pinimg_candidates(url: str) -> List[str]:
    upgraded_736 = re.sub(
        r"i\.pinimg\.com/(?:236x|400x|474x|564x|600x|1200x)/",
        "i.pinimg.com/736x/",
        url,
        flags=re.IGNORECASE,
    )
    upgraded_564 = re.sub(
        r"i\.pinimg\.com/(?:236x|400x|474x|600x|736x|1200x)/",
        "i.pinimg.com/564x/",
        url,
        flags=re.IGNORECASE,
    )
    cands = []
    for u in (upgraded_736, upgraded_564, url):
        if u not in cands:
            cands.append(u)
    return cands


def _extract_pinimg_from_text(raw_text: str) -> List[str]:
    decoded = urllib.parse.unquote(html.unescape(raw_text))
    unescaped = decoded.replace("\\/", "/").replace("\\u002F", "/").replace("\\u002f", "/")
    found = PINIMG_REGEX.findall(unescaped)
    out: List[str] = []
    seen: Set[str] = set()
    for u in found:
        h = _pin_hash(u)
        if len(h) < 8:
            continue
        if h not in seen:
            seen.add(h)
            out.append(u)
    return out


def _init_pinterest_session(english_only: bool = True) -> Tuple[requests.Session, str, str]:
    sess = requests.Session()
    lang = "en-US,en;q=0.9" if english_only else "en-US,en;q=0.9,ru;q=0.5"
    sess.headers.update({
        "User-Agent": USER_AGENT,
        "Accept-Language": lang,
    })
    for host in ("https://www.pinterest.com", "https://ru.pinterest.com"):
        try:
            r = sess.get(f"{host}/", timeout=10)
            csrf = sess.cookies.get("csrftoken", "")
            if r.status_code == 200 and csrf:
                return sess, csrf, host
        except Exception:
            continue
    return sess, sess.cookies.get("csrftoken", ""), "https://www.pinterest.com"


def discover_pinimg_urls(
    session: requests.Session,
    query: str,
    max_urls: int = 18,
    csrf_token: str = "",
    host: str = "https://www.pinterest.com",
    reject_cyrillic: bool = False,
) -> List[str]:
    """
    Query Pinterest's public `BaseSearchResource` JSON endpoint, skipping banned terms (`swag`, etc.)
    and optionally skipping Cyrillic pins so memes stay 100% English.
    """
    collected: List[str] = []
    seen_hashes: Set[str] = set()

    try:
        payload = json.dumps({"options": {"query": query, "scope": "pins"}, "context": {}}, ensure_ascii=False)
        resp = session.get(
            f"{host}/resource/BaseSearchResource/get/",
            params={"source_url": f"/search/pins/?q={urllib.parse.quote(query)}", "data": payload},
            headers={
                "Accept": "application/json, text/javascript, */*, q=0.01",
                "X-Requested-With": "XMLHttpRequest",
                "X-Pinterest-AppState": "active",
                "X-Pinterest-PWS-Handler": "www/search/[scope].js",
                "X-CSRFToken": csrf_token or session.cookies.get("csrftoken", ""),
                "Referer": f"{host}/",
            },
            timeout=10,
        )
        if resp.status_code == 200:
            data = resp.json()
            results = data.get("resource_response", {}).get("data", {}).get("results", [])
            for pin in results:
                if not isinstance(pin, dict):
                    continue
                meta_blob = " ".join(
                    str(pin.get(k) or "")
                    for k in ("title", "grid_title", "description", "closeup_unified_description")
                )
                meta_low = meta_blob.lower()
                if any(bad in meta_low for bad in BANNED_PIN_TERMS):
                    continue
                if reject_cyrillic and CYRILLIC_RE.search(meta_blob):
                    continue
                images = pin.get("images") or {}
                best = (
                    (images.get("736x") or {}).get("url")
                    or (images.get("564x") or {}).get("url")
                    or (images.get("474x") or {}).get("url")
                    or (images.get("orig") or {}).get("url")
                )
                if best and "i.pinimg.com" in best:
                    h = _pin_hash(best)
                    if h not in seen_hashes:
                        seen_hashes.add(h)
                        collected.append(best)
                        if len(collected) >= max_urls:
                            return collected
    except Exception:
        pass

    # Fallback: Bing async image search
    if len(collected) < max_urls // 2:
        q_pin_word = f"{query} pinterest"
        enc_word = urllib.parse.quote_plus(q_pin_word)
        try:
            resp = session.get(
                f"https://www.bing.com/images/async?q={enc_word}&first=1&count=30&mmasync=1",
                timeout=10,
            )
            if resp.status_code == 200 and resp.text:
                for u in _extract_pinimg_from_text(resp.text):
                    h = _pin_hash(u)
                    if h not in seen_hashes:
                        seen_hashes.add(h)
                        collected.append(u)
                        if len(collected) >= max_urls:
                            break
        except Exception:
            pass

    return collected


def download_pin_image(tag: str, url: str, timeout: int = 10) -> Optional[Tuple[str, str, Image.Image]]:
    headers = {"User-Agent": USER_AGENT, "Referer": "https://www.pinterest.com/"}
    for candidate in _upgrade_pinimg_candidates(url):
        try:
            r = requests.get(candidate, headers=headers, timeout=timeout)
            if r.status_code == 200 and r.content and len(r.content) > 1500:
                im = Image.open(BytesIO(r.content))
                im.load()
                return tag, _pin_hash(url), im
        except Exception:
            continue
    return None


def compute_dhash(img: Image.Image) -> int:
    """64-bit difference hash (dhash) on RGBA composited over neutral gray for robust near-duplicate detection."""
    bg = Image.new("RGBA", img.size, (128, 128, 128, 255))
    comp = Image.alpha_composite(bg, img.convert("RGBA")).convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.array(comp, dtype=np.int16)
    diff = (arr[:, 1:] > arr[:, :-1]).ravel()
    val = 0
    for b in diff:
        val = (val << 1) | int(b)
    return val


def is_near_duplicate(h_val: int, existing_hashes: Sequence[int], max_hamming: int = 8) -> bool:
    for prev in existing_hashes:
        if (h_val ^ prev).bit_count() <= max_hamming:
            return True
    return False


def load_existing_index(folder: Path) -> Tuple[Set[str], List[int], Dict[str, int]]:
    pin_hashes: Set[str] = set()
    dhashes: List[int] = []
    tag_counts: Dict[str, int] = {}

    meta_path = folder / "_index.json"
    if meta_path.exists():
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            pin_hashes.update(data.get("pin_hashes", []))
        except Exception:
            pass

    if folder.exists():
        for p in folder.glob("*.png"):
            stem = p.stem
            if "__" in stem:
                tag, rest = stem.split("__", 1)
                tag_counts[tag] = tag_counts.get(tag, 0) + 1
                pin_hashes.add(rest.split("_")[0])
            else:
                pin_hashes.add(stem.split("_")[0])
            try:
                dhashes.append(compute_dhash(Image.open(p)))
            except Exception:
                pass
    return pin_hashes, dhashes, tag_counts


def save_existing_index(folder: Path, pin_hashes: Set[str]) -> None:
    meta_path = folder / "_index.json"
    meta_path.write_text(
        json.dumps({"pin_hashes": sorted(pin_hashes)}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def fetch_category(
    category: str,
    tagged_queries: Sequence[Tuple[str, str]],
    cache_dir: Path,
    target_new: int = 40,
    max_per_tag: int = 5,
    per_query_urls: int = 12,
    use_rembg: bool = True,
    reset: bool = False,
) -> int:
    out_dir = cache_dir / category
    if reset and out_dir.exists():
        for old_file in out_dir.glob("*"):
            if old_file.is_file():
                old_file.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)
    pin_hashes, dhashes, tag_counts = load_existing_index(out_dir)

    is_meme = category == "memes"
    session, csrf, host = _init_pinterest_session(english_only=True)

    # Discover pin URLs per tag concurrently (fast!)
    per_tag_batches: List[List[Tuple[str, str]]] = []
    for raw_tag, q in tagged_queries:
        tag = _sanitize_tag(raw_tag)
        if tag_counts.get(tag, 0) >= max_per_tag:
            continue
        urls = discover_pinimg_urls(
            session,
            q,
            max_urls=per_query_urls,
            csrf_token=csrf,
            host=host,
            reject_cyrillic=is_meme,
        )
        per_tag_batches.append([(tag, u) for u in urls])

    # Round-robin across ALL brands/themes so every brand gets equal representation
    candidate_pairs: List[Tuple[str, str]] = []
    seen_batch: Set[str] = set()
    for row in itertools.zip_longest(*per_tag_batches):
        for pair in row:
            if not pair:
                continue
            tag, u = pair
            h = _pin_hash(u)
            if h not in pin_hashes and h not in seen_batch:
                seen_batch.add(h)
                candidate_pairs.append((tag, u))

    if not candidate_pairs:
        print(f"[{category}] No new Pinterest pin URLs found for given queries.")
        return 0

    max_downloads = min(len(candidate_pairs), max(int(target_new * 1.9), 40))
    downloaded: List[Tuple[str, str, Image.Image]] = []
    with ThreadPoolExecutor(max_workers=10) as pool:
        futures = [pool.submit(download_pin_image, t, u) for (t, u) in candidate_pairs[:max_downloads]]
        for fut in as_completed(futures):
            res = fut.result()
            if res is not None:
                downloaded.append(res)

    if use_rembg and category.startswith("stickers"):
        get_rembg_session("u2netp")

    saved_count = 0
    for tag, pin_h, raw_img in downloaded:
        if saved_count >= target_new:
            break
        if tag_counts.get(tag, 0) >= max_per_tag:
            continue
        pin_hashes.add(pin_h)

        if is_meme:
            card = prepare_meme_card(raw_img)
            if card is None:
                continue
            dh = compute_dhash(card)
            if is_near_duplicate(dh, dhashes, max_hamming=8):
                continue
            dhashes.append(dh)
            out_path = out_dir / f"{tag}__{pin_h}_meme.png"
            card.save(out_path, "PNG")
            tag_counts[tag] = tag_counts.get(tag, 0) + 1
            saved_count += 1
        else:
            stickers = extract_stickers_from_image(raw_img, use_rembg=use_rembg)
            # Limit stickers extracted from a single pin so one sheet doesn't consume a brand's whole quota
            for idx, st in enumerate(stickers[:3]):
                if saved_count >= target_new or tag_counts.get(tag, 0) >= max_per_tag:
                    break
                dh = compute_dhash(st)
                if is_near_duplicate(dh, dhashes, max_hamming=8):
                    continue
                dhashes.append(dh)
                out_path = out_dir / f"{tag}__{pin_h}_s{idx:02d}.png"
                st.save(out_path, "PNG")
                tag_counts[tag] = tag_counts.get(tag, 0) + 1
                saved_count += 1

    save_existing_index(out_dir, pin_hashes)
    total_now = len(list(out_dir.glob("*.png")))
    unique_tags = len([k for k, v in tag_counts.items() if v > 0])
    print(f"[{category}] +{saved_count} new assets saved (total cached: {total_now}, brands/themes: {unique_tags})")
    return saved_count


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch diverse Pinterest stickers (25+ skate brands + 20+ emo/Y2K themes) and English memes."
    )
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument(
        "--categories",
        nargs="+",
        choices=["memes", "stickers_skate", "stickers_y2k", "stickers_cute"],
        default=["memes", "stickers_skate", "stickers_y2k", "stickers_cute"],
    )
    parser.add_argument("--memes-count", type=int, default=36, help="Target new English memes to fetch")
    parser.add_argument("--skate-count", type=int, default=120, help="Target new skate stickers to fetch")
    parser.add_argument("--y2k-count", type=int, default=100, help="Target new Y2K/emo stickers to fetch")
    parser.add_argument("--cute-count", type=int, default=100, help="Target new cute/pink/coquette stickers to fetch")
    parser.add_argument("--max-per-tag", type=int, default=5, help="Max assets saved per single brand/theme tag")
    parser.add_argument("--extra-skate-query", action="append", default=[], help="Additional skate Pinterest query")
    parser.add_argument("--extra-y2k-query", action="append", default=[], help="Additional Y2K/emo Pinterest query")
    parser.add_argument("--extra-cute-query", action="append", default=[], help="Additional cute/pink Pinterest query")
    parser.add_argument("--extra-meme-query", action="append", default=[], help="Additional English meme query")
    parser.add_argument("--no-rembg", action="store_true", help="Skip rembg fallback on complex backgrounds")
    parser.add_argument("--warm-human-seg", action="store_true", help="Also pre-warm u2net_human_seg model")
    parser.add_argument("--reset", action="store_true", help="Clear existing cached assets before fetching")
    args = parser.parse_args()

    if args.warm_human_seg:
        get_rembg_session("u2net_human_seg")
        get_rembg_session("u2netp")

    def _wrap_extra(qs: Sequence[str], prefix: str) -> List[Tuple[str, str]]:
        return [(f"{prefix}{i}", q) for i, q in enumerate(qs)]

    targets = {
        "memes": (_wrap_extra(args.extra_meme_query, "customm") + DEFAULT_TAGGED_QUERIES["memes"], args.memes_count, max(4, args.max_per_tag)),
        "stickers_skate": (_wrap_extra(args.extra_skate_query, "customs") + DEFAULT_TAGGED_QUERIES["stickers_skate"], args.skate_count, args.max_per_tag),
        "stickers_y2k": (_wrap_extra(args.extra_y2k_query, "customy") + DEFAULT_TAGGED_QUERIES["stickers_y2k"], args.y2k_count, args.max_per_tag),
        "stickers_cute": (_wrap_extra(args.extra_cute_query, "customc") + DEFAULT_TAGGED_QUERIES["stickers_cute"], args.cute_count, args.max_per_tag),
    }

    for cat in args.categories:
        queries, count, per_tag_cap = targets[cat]
        if count > 0:
            fetch_category(
                category=cat,
                tagged_queries=queries,
                cache_dir=args.cache_dir,
                target_new=count,
                max_per_tag=per_tag_cap,
                use_rembg=not args.no_rembg,
                reset=args.reset,
            )


if __name__ == "__main__":
    main()
