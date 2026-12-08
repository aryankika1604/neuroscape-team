"""Fetch CC0 images and keep the ones CLIP agrees actually show the query term.

Sources (both return only CC0 / public-domain works):
  commons    Wikimedia Commons search restricted to files whose structured data
             says licence = CC0 (haswbstatement:P275=Q6938433).   [default, fast]
  openverse  Openverse API with license=cc0,pdm.                  [slow when busy]

Output: raw_images/<id>.jpg  and  cache/images_selected.json (with full credits).
No image requires attribution, but every image's creator, licence and source
page is recorded anyway and shown in the app.

Run:  uv run python fetch_images.py
Options and their defaults:  --source commons  --per-term 3  --candidates 16  --min-sim 0.24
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

# Where we search and how we introduce ourselves to the servers.
OPENVERSE_API = "https://api.openverse.org/v1/images/"
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
HEADERS = {"User-Agent": "edu-graphics-demo/0.1 (student course project)"}

# Where the results go.
RAW_IMAGES = PIPE / "raw_images"
SELECTION_FILE = CACHE / "images_selected.json"

# Downloading.
REQUEST_TIMEOUT_SECONDS = 30
REQUEST_ATTEMPTS = 4                 # tries per request before giving up
DOWNLOAD_THREADS = 4                 # images downloaded at the same time
JPEG_QUALITY = 90                    # quality of the copies saved in raw_images/
PAUSE_BETWEEN_TERMS_SECONDS = 0.15   # be polite to the search servers

# Which Wikimedia Commons results we accept.
THUMBNAIL_WIDTH = 500                # must be one of Wikimedia's standard thumbnail widths
MIN_ORIGINAL_SIDE = 300              # original width and height, in pixels
MAX_WIDTH_OVER_HEIGHT = 2.2          # not too wide
MIN_WIDTH_OVER_HEIGHT = 0.5          # not too tall

# Which downloaded images we keep.
MIN_DOWNLOADED_SIDE = 160            # smaller side of the downloaded image, in pixels
NEAR_DUPLICATE_SIMILARITY = 0.88     # two images this similar count as the same picture
MAX_TITLE_LENGTH = 120
MAX_CREATOR_LENGTH = 80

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

# Terms in QUERIES that are more than one word. They are taken out first, so
# that splitting the rest at spaces does not cut them in pieces.
MULTIWORD = [
    "ice cream", "teddy bear", "coral reef", "sand dune", "Eiffel Tower", "Taj Mahal",
    "Statue of Liberty", "wind turbine", "solar panel", "circuit board", "stained glass",
]


def parse_arguments():
    """Read the command-line options."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["commons", "openverse"], default="commons")
    parser.add_argument("--per-term", type=int, default=3)
    parser.add_argument("--candidates", type=int, default=16)
    parser.add_argument("--min-sim", type=float, default=0.24)
    return parser.parse_args()


def parse_terms(known_lowercase_labels):
    """Turn QUERIES into a list of search terms.

    Multi-word terms come first, then the single words. A term is kept only if
    it is one of our concepts, and only the first time it appears.
    """
    remaining_text = QUERIES
    found = []
    for phrase in MULTIWORD:
        if phrase in remaining_text:
            remaining_text = remaining_text.replace(phrase, "")
            found.append(phrase)
    found += remaining_text.split()

    terms = []
    seen_lowercase = set()
    for term in found:
        lowercase = term.lower()
        if lowercase in known_lowercase_labels and lowercase not in seen_lowercase:
            seen_lowercase.add(lowercase)
            terms.append(term)
    return terms


def get_with_retries(url, params=None):
    """Ask a web server for a page. Tries a few times; returns None if every try fails.

    Status 429 means "too many requests", so we wait longer before the next try.
    """
    for attempt in range(REQUEST_ATTEMPTS):
        try:
            response = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT_SECONDS, params=params)
            if response.status_code == 429:
                time.sleep(6 * (attempt + 1))
                continue
            if response.ok:
                return response
        except requests.RequestException:
            pass
        time.sleep(2 * (attempt + 1))
    return None


def load_candidate_image(candidate):
    """Return one candidate as a PIL image, or None if that fails.

    The image is downloaded only if raw_images/ does not have it yet.
    """
    path = RAW_IMAGES / f"{candidate['id']}.jpg"
    try:
        if not path.exists():
            response = get_with_retries(candidate["download"])
            if response is None:
                return None
            downloaded = Image.open(io.BytesIO(response.content))
            downloaded.convert("RGB").save(path, quality=JPEG_QUALITY)
        return Image.open(path).convert("RGB")
    except Exception:
        return None


def strip_html(text: str) -> str:
    """Remove HTML tags from a text and turn codes like &amp; back into characters."""
    without_tags = re.sub(r"<[^>]+>", "", text or "")
    return html.unescape(without_tags).strip()


def search_openverse(term, limit):
    """Search Openverse. Returns a list of candidates, or None if the search failed."""
    response = get_with_retries(OPENVERSE_API, params={
        "q": term, "license": "cc0,pdm", "page_size": limit,
        "mature": "false", "aspect_ratio": "wide,square",
    })
    if response is None:
        return None
    candidates = []
    for result in response.json().get("results", []):
        candidates.append({
            "id": result["id"],
            "download": result["thumbnail"],
            "title": result.get("title") or term,
            "creator": result.get("creator") or "unknown",
            "license": result["license"],
            "license_version": result.get("license_version") or "",
            "source": result.get("source") or "openverse",
            "landing_url": result.get("foreign_landing_url") or "",
        })
    return candidates


def position_in_search_results(page):
    """Where Commons ranked this page for the search (0 if it did not say)."""
    return page.get("index", 0)


def commons_candidate(page):
    """Turn one Commons search result into a candidate, or None if we cannot use it.

    We skip files without a thumbnail, animations and drawings (.gif, .svg),
    files that are not CC0, small files, and very wide or very tall files.
    """
    # Every answer below may be missing; then we carry on with an empty value.
    image_info_list = page.get("imageinfo") or [{}]
    image_info = image_info_list[0]
    metadata = image_info.get("extmetadata", {})
    licence_entry = metadata.get("LicenseShortName", {})
    licence = licence_entry.get("value", "")
    file_name = page["title"].removeprefix("File:")
    if not image_info.get("thumburl"):
        return None
    if file_name.lower().endswith((".gif", ".svg")):
        return None
    if "CC0" not in licence:
        return None
    if image_info.get("width", 0) < MIN_ORIGINAL_SIDE or image_info.get("height", 0) < MIN_ORIGINAL_SIDE:
        return None
    width_over_height = image_info["width"] / image_info["height"]
    if width_over_height > MAX_WIDTH_OVER_HEIGHT or width_over_height < MIN_WIDTH_OVER_HEIGHT:
        return None
    # Commons has no short id, so we make one from the file's title.
    title_hash = hashlib.sha1(page["title"].encode()).hexdigest()
    artist_entry = metadata.get("Artist", {})
    artist = artist_entry.get("value", "")
    return {
        "id": "wm-" + title_hash[:16],
        "download": image_info["thumburl"],
        "title": re.sub(r"\.[A-Za-z]{3,4}$", "", file_name),   # file name without ".jpg"
        "creator": strip_html(artist) or "unknown",
        "license": "cc0",
        "license_version": "1.0",
        "source": "wikimedia commons",
        "landing_url": image_info.get("descriptionurl", ""),
    }


def search_commons(term, limit):
    """Search Wikimedia Commons for CC0 pictures. Returns candidates, or None if the search failed."""
    response = get_with_retries(COMMONS_API, params={
        "action": "query", "format": "json", "generator": "search", "gsrnamespace": 6,
        "gsrlimit": limit, "gsrsearch": f"{term} filetype:bitmap haswbstatement:P275=Q6938433",
        "prop": "imageinfo", "iiprop": "url|extmetadata|size", "iiurlwidth": THUMBNAIL_WIDTH,
        "iiextmetadatafilter": "LicenseShortName|Artist|ObjectName",
    })
    if response is None:
        return None
    query = response.json().get("query", {})
    pages = query.get("pages", {}).values()
    candidates = []
    for page in sorted(pages, key=position_in_search_results):
        candidate = commons_candidate(page)
        if candidate is not None:
            candidates.append(candidate)
    return candidates


def search(source, term, limit):
    """Search the chosen source for a term."""
    if source == "commons":
        return search_commons(term, limit)
    return search_openverse(term, limit)


def load_new_candidates(candidates, used_ids):
    """Load the images of the candidates we have not used yet.

    Returns two lists of the same length: the candidates whose image could be
    loaded and is large enough, and their images.
    """
    new_candidates = []
    for candidate in candidates:
        if candidate["id"] not in used_ids:
            new_candidates.append(candidate)
    # Several downloads run at the same time; map() keeps the results in order.
    with ThreadPoolExecutor(DOWNLOAD_THREADS) as pool:
        images = list(pool.map(load_candidate_image, new_candidates))
    usable_candidates = []
    usable_images = []
    for candidate, image in zip(new_candidates, images):
        if image is not None and min(image.size) >= MIN_DOWNLOADED_SIDE:
            usable_candidates.append(candidate)
            usable_images.append(image)
    return usable_candidates, usable_images


def choose_best(similarities, image_embeddings, per_term, min_similarity):
    """Pick the images that match the term best. Returns their positions, best first.

    We go through the images from most to least similar to the term and stop
    when we have enough or the match gets too weak. An image that is nearly the
    same as one we already picked is skipped (the same subject photographed
    several times). Maths: the embeddings are unit vectors, so the dot product
    of two of them is their cosine similarity.
    """
    chosen = []
    for position in np.argsort(-similarities):
        if len(chosen) >= per_term or similarities[position] < min_similarity:
            break
        is_near_duplicate = False
        for chosen_position in chosen:
            similarity = float(image_embeddings[position] @ image_embeddings[chosen_position])
            if similarity > NEAR_DUPLICATE_SIMILARITY:
                is_near_duplicate = True
                break
        if is_near_duplicate:
            continue
        chosen.append(position)
    return chosen


def selection_entry(candidate, label, category_id, similarity):
    """The record we save for one kept image: what it shows and who made it."""
    return {
        "id": candidate["id"],
        "term": label,
        "cat": category_id,
        "title": candidate["title"][:MAX_TITLE_LENGTH],
        "creator": candidate["creator"][:MAX_CREATOR_LENGTH],
        "license": candidate["license"],
        "license_version": candidate["license_version"],
        "source": candidate["source"],
        "landing_url": candidate["landing_url"],
        "sim": similarity,
    }


def main():
    """For every query term: search, load the images, keep the best matches, save the list."""
    arguments = parse_arguments()
    RAW_IMAGES.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    labels, category_ids, _ = load_concepts()
    label_positions = {}   # lower-case label -> its position in labels
    for position, label in enumerate(labels):
        label_positions[label.lower()] = position
    terms = parse_terms(label_positions)
    print(f"{len(terms)} query terms")
    model, processor = load_clip()

    selected = []      # one entry per kept image
    used_ids = set()   # images already kept for an earlier term
    for term_number, term in enumerate(terms):
        found = search(arguments.source, term, arguments.candidates)
        if found is None:
            print(f"  [{term_number}] {term}: search failed")
            continue
        candidates, images = load_new_candidates(found, used_ids)
        if not candidates:
            print(f"  [{term_number}] {term}: no usable results")
            continue
        # How well does each image match the sentence "a photo of <term>"?
        image_embeddings = clip_images(model, processor, images)
        term_embedding = clip_text(model, processor, [term], TEMPLATE_SETS["photo"])[0]
        similarities = image_embeddings @ term_embedding
        kept_positions = choose_best(similarities, image_embeddings, arguments.per_term, arguments.min_sim)
        label_position = label_positions[term.lower()]
        for position in kept_positions:
            candidate = candidates[position]
            used_ids.add(candidate["id"])
            selected.append(selection_entry(candidate, labels[label_position],
                                            int(category_ids[label_position]), float(similarities[position])))
        print(f"  [{term_number}/{len(terms)}] {term}: kept {len(kept_positions)}/{len(candidates)} "
              f"(best {similarities.max():.2f})", flush=True)
        # Save after every term, so a stopped run keeps what it found so far.
        SELECTION_FILE.write_text(json.dumps(selected, indent=1))
        time.sleep(PAUSE_BETWEEN_TERMS_SECONDS)
    print(f"selected {len(selected)} images")


if __name__ == "__main__":
    main()
