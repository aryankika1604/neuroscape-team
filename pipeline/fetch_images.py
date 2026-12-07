"""Fetch CC0 images and keep the ones CLIP agrees actually show the query term.

Sources (both return only CC0 / public-domain works):
  commons    Wikimedia Commons search restricted to files whose structured data
             says licence = CC0 (haswbstatement:P275=Q6938433).   [default, fast]
  openverse  Openverse API with license=cc0,pdm.                  [slow when busy]

Output: raw_images/<id>.jpg  and  cache/images_selected.json (with full credits).
No image requires attribution, but every image's creator, licence and source
page is recorded anyway and shown in the app.

Run:  uv run python fetch_images.py [--source commons] [--per-term 3] [--candidates 10]

Written with AI assistance (Claude Code); see ATTRIBUTION.md.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import io
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests
from PIL import Image

from common import CACHE, PIPE, TEMPLATE_SETS, clip_images, clip_text, load_clip, load_concepts

API = "https://api.openverse.org/v1/images/"
COMMONS = "https://commons.wikimedia.org/w/api.php"
HEADERS = {"User-Agent": "edu-graphics-demo/0.1 (student course project)"}
RAW = PIPE / "raw_images"

# Concrete, photographable concepts. Every term must exist in concepts/*.txt.
QUERIES = """
dog cat horse cow sheep rabbit lion tiger elephant giraffe zebra bear panda fox wolf deer
monkey gorilla kangaroo camel squirrel whale dolphin shark octopus jellyfish crab turtle frog
snake lizard crocodile eagle owl parrot penguin flamingo peacock swan duck butterfly bee
ladybug dragonfly spider snail bird fish
forest tree flower rose tulip sunflower cactus mushroom leaf mountain volcano glacier river
waterfall lake ocean beach island desert canyon cave rainbow sunset lightning snow cloud
fire moss fern meadow coral reef iceberg sand dune
bread pizza hamburger sushi pasta salad soup cake cookie chocolate ice cream cheese apple
banana orange strawberry grape lemon watermelon pineapple tomato carrot corn pumpkin coffee
tea wine donut pancake egg
chair table bed lamp clock key book pencil scissors hammer umbrella backpack shoes hat
sunglasses candle bottle cup teddy bear balloon car bus train boat bicycle motorcycle
city bridge castle lighthouse windmill church temple skyscraper harbor airport farm street
library market Eiffel Tower Colosseum Taj Mahal Stonehenge Statue of Liberty
guitar piano violin drum trumpet saxophone harp flute accordion microphone
soccer basketball tennis swimming surfing skiing cycling boxing golf chess skateboarding
computer laptop smartphone robot drone satellite rocket camera microscope telescope
airplane helicopter wind turbine solar panel circuit board
painting sculpture statue graffiti mosaic stained glass pottery origami mask
moon galaxy planet crystal skeleton
"""

MULTIWORD = [
    "ice cream", "teddy bear", "coral reef", "sand dune", "Eiffel Tower", "Taj Mahal",
    "Statue of Liberty", "wind turbine", "solar panel", "circuit board", "stained glass",
]


def parse_terms(vocab_lower):
    text = QUERIES
    terms = []
    for m in MULTIWORD:
        if m in text:
            text = text.replace(m, "")
            terms.append(m)
    terms += text.split()
    out, seen = [], set()
    for t in terms:
        if t.lower() in vocab_lower and t.lower() not in seen:
            seen.add(t.lower())
            out.append(t)
    return out


def get(url, **kw):
    for attempt in range(4):
        try:
            r = requests.get(url, headers=HEADERS, timeout=30, **kw)
            if r.status_code == 429:
                time.sleep(6 * (attempt + 1))
                continue
            if r.ok:
                return r
        except requests.RequestException:
            pass
        time.sleep(2 * (attempt + 1))
    return None


def fetch_one(res):
    """Download one candidate (cached on disk) and return it as a PIL image, or None."""
    path = RAW / f"{res['id']}.jpg"
    try:
        if not path.exists():
            r = get(res["download"])
            if r is None:
                return None
            Image.open(io.BytesIO(r.content)).convert("RGB").save(path, quality=90)
        return Image.open(path).convert("RGB")
    except Exception:
        return None


def strip_html(x: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", x or "")).strip()


def search_openverse(term, limit):
    r = get(API, params={"q": term, "license": "cc0,pdm", "page_size": limit,
                         "mature": "false", "aspect_ratio": "wide,square"})
    if r is None:
        return None
    return [{
        "id": res["id"], "download": res["thumbnail"], "title": res.get("title") or term,
        "creator": res.get("creator") or "unknown", "license": res["license"],
        "license_version": res.get("license_version") or "", "source": res.get("source") or "openverse",
        "landing_url": res.get("foreign_landing_url") or "",
    } for res in r.json().get("results", [])]


def search_commons(term, limit):
    r = get(COMMONS, params={
        "action": "query", "format": "json", "generator": "search", "gsrnamespace": 6,
        "gsrlimit": limit, "gsrsearch": f"{term} filetype:bitmap haswbstatement:P275=Q6938433",
        "prop": "imageinfo", "iiprop": "url|extmetadata|size", "iiurlwidth": 500,   # must be one of Wikimedia's standard thumbnail widths
        "iiextmetadatafilter": "LicenseShortName|Artist|ObjectName",
    })
    if r is None:
        return None
    pages = sorted(r.json().get("query", {}).get("pages", {}).values(), key=lambda p: p.get("index", 0))
    out = []
    for p in pages:
        ii = (p.get("imageinfo") or [{}])[0]
        em = ii.get("extmetadata", {})
        lic = em.get("LicenseShortName", {}).get("value", "")
        name = p["title"].removeprefix("File:")
        if not ii.get("thumburl") or name.lower().endswith((".gif", ".svg")) or "CC0" not in lic:
            continue
        if ii.get("width", 0) < 300 or ii.get("height", 0) < 300:
            continue
        ratio = ii["width"] / ii["height"]
        if ratio > 2.2 or ratio < 0.5:
            continue
        out.append({
            "id": "wm-" + hashlib.sha1(p["title"].encode()).hexdigest()[:16], "download": ii["thumburl"],
            "title": re.sub(r"\.[A-Za-z]{3,4}$", "", name), "creator": strip_html(em.get("Artist", {}).get("value", "")) or "unknown",
            "license": "cc0", "license_version": "1.0", "source": "wikimedia commons",
            "landing_url": ii.get("descriptionurl", ""),
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["commons", "openverse"], default="commons")
    ap.add_argument("--per-term", type=int, default=3)
    ap.add_argument("--candidates", type=int, default=16)
    ap.add_argument("--min-sim", type=float, default=0.24)
    args = ap.parse_args()

    RAW.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    labels, cats, _ = load_concepts()
    lower = {l.lower(): i for i, l in enumerate(labels)}
    terms = parse_terms(lower)
    print(f"{len(terms)} query terms")

    model, proc = load_clip()
    selected, seen_ids = [], set()
    for n, term in enumerate(terms):
        results = (search_commons if args.source == "commons" else search_openverse)(term, args.candidates)
        if results is None:
            print(f"  [{n}] {term}: search failed")
            continue
        todo = [r for r in results if r["id"] not in seen_ids]
        with ThreadPoolExecutor(4) as pool:
            imgs = list(pool.map(fetch_one, todo))
        cands = [(r, im) for r, im in zip(todo, imgs) if im is not None and min(im.size) >= 160]
        if not cands:
            print(f"  [{n}] {term}: no usable results")
            continue
        img_emb = clip_images(model, proc, [c[1] for c in cands])
        txt = clip_text(model, proc, [term], TEMPLATE_SETS["photo"])[0]
        sims = img_emb @ txt
        kept, kept_emb = 0, []
        for j in np.argsort(-sims):
            if kept >= args.per_term or sims[j] < args.min_sim:
                break
            # skip near-duplicates (the same subject photographed several times)
            if any(float(img_emb[j] @ e) > 0.88 for e in kept_emb):
                continue
            kept_emb.append(img_emb[j])
            res = cands[j][0]
            seen_ids.add(res["id"])
            selected.append({
                "id": res["id"], "term": labels[lower[term.lower()]], "cat": int(cats[lower[term.lower()]]),
                "title": res["title"][:120], "creator": res["creator"][:80],
                "license": res["license"], "license_version": res["license_version"],
                "source": res["source"], "landing_url": res["landing_url"],
                "sim": float(sims[j]),
            })
            kept += 1
        print(f"  [{n}/{len(terms)}] {term}: kept {kept}/{len(cands)} (best {sims.max():.2f})", flush=True)
        (CACHE / "images_selected.json").write_text(json.dumps(selected, indent=1))
        time.sleep(0.15)
    print(f"selected {len(selected)} images")


if __name__ == "__main__":
    main()
