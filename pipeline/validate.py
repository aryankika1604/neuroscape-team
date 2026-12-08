"""Independent check of the files in ../data against the data contract.
Reads only the exported files (not the pipeline's intermediate state) and
exits non-zero if anything is inconsistent.

Run:  uv run python validate.py
"""
from __future__ import annotations

import json
import sys

import numpy as np
from PIL import Image

from common import DATA

UNIT_LENGTH_TOLERANCE = 1e-4   # how far a vector's length may be from 1
CENTRED_TOLERANCE = 0.02       # how far the average vector may be from zero
RADIUS_TOLERANCE = 12          # how far a layout's radius may be from the stated one
SAMPLE_SIZE = 50               # items used for the nearest-neighbour spot check
SAMPLE_SEED = 0
ALLOWED_LICENCES = ("cc0", "pdm")
BOARD_WORDS = 8                # the "Related words" board shows this many words around the chosen one
PHOTO_CUT_OFF = 0.2            # a photo is shown under the board only if it is at least this similar to the word
PHOTOS_SHOWN = 3               # the row under the board shows at most this many photos
START_WORDS = ("dog", "ocean", "coffee", "piano", "bicycle")   # the five words offered when the tab opens
START_WORD_PHOTOS = 2          # each of them must have at least this many photos above the cut-off

# Messages of the checks that failed. Filled by check(), read at the end of main().
errors: list[str] = []


def check(passed: bool, message: str):
    """Print one check as ok or FAIL, and remember it if it failed."""
    if passed:
        print("  ok    " + message)
    else:
        print("  FAIL  " + message)
        errors.append(message)


def check_embeddings(item_count, dimension, text_count, image_count) -> np.ndarray:
    """Check the embedding vectors and return them as a table, one row per item."""
    embeddings = np.fromfile(DATA / "embeddings.f32", np.float32)
    check(embeddings.size == item_count * dimension, f"embeddings.f32 holds {item_count} x {dimension} floats")
    embeddings = embeddings.reshape(item_count, dimension)
    check(np.isfinite(embeddings).all(), "embeddings are finite")
    lengths = np.linalg.norm(embeddings, axis=1)
    check(np.allclose(lengths, 1, atol=UNIT_LENGTH_TOLERANCE), "embeddings are unit length")
    # Centred means: the average of all text vectors is (almost) the zero vector.
    # Texts come first in the file, images after them.
    text_average = embeddings[:text_count].mean(0)
    check(abs(text_average).max() < CENTRED_TOLERANCE, "text embeddings are centred")
    if image_count:
        image_average = embeddings[text_count:].mean(0)
        check(abs(image_average).max() < CENTRED_TOLERANCE, "image embeddings are centred")
    return embeddings


def check_means(dimension):
    """Check the file with the two average vectors (text, image) that were subtracted."""
    means = np.fromfile(DATA / "means.f32", np.float32)
    check(means.size == 2 * dimension, "means.f32 holds 2 x dim floats")


def check_layouts(universe, item_count, text_count):
    """Check every 3D layout and its trust scores."""
    for name in universe["layouts"]:
        positions = np.fromfile(DATA / f"layout_{name}.f32", np.float32)
        check(positions.size == item_count * 3 and np.isfinite(positions).all(),
              f"layout_{name}.f32 holds {item_count} finite positions")
        # 90% of the text items should be within the stated radius of the origin.
        text_positions = positions.reshape(item_count, 3)[:text_count]
        distances = np.linalg.norm(text_positions, axis=1)
        radius_90 = np.percentile(distances, 90)
        check(abs(radius_90 - universe["radius"]) < RADIUS_TOLERANCE,
              f"layout_{name} 90th-percentile radius is about {universe['radius']:.0f} (got {radius_90:.1f})")
        trust = np.fromfile(DATA / f"trust_{name}.f32", np.float32)
        check(trust.size == item_count and trust.min() >= 0 and trust.max() <= 1,
              f"trust_{name}.f32 holds {item_count} values in [0, 1] (mean {trust.mean():.3f})")


def check_layers(universe, layer_count, text_count):
    """Check the per-layer layouts (text items only)."""
    positions = np.fromfile(DATA / "layers.f32", np.float32)
    check(positions.size == layer_count * text_count * 3 and np.isfinite(positions).all(),
          f"layers.f32 holds {layer_count} x {text_count} finite positions")
    check(len(universe["layerPurity"]) == layer_count, "one purity value per layer")


def check_neighbours(embeddings, item_count, per_item):
    """Check the stored nearest neighbours (per_item of them for every item), and recompute some."""
    neighbours = np.fromfile(DATA / "knn.u16", np.uint16)
    check(neighbours.size == item_count * per_item and neighbours.max() < item_count,
          f"knn.u16 holds {item_count} x {per_item} valid indices")
    neighbours = neighbours.reshape(item_count, per_item)
    own_index = np.arange(item_count)[:, None]
    check(not (neighbours == own_index).any(), "no item lists itself as a neighbour")

    # spot-check: stored neighbours really are the most similar items.
    # Maths: the vectors are unit length, so the dot product is the cosine
    # similarity. We compute it between a few random items and all items, and
    # set each item's similarity with itself to -1 so it cannot win.
    random_generator = np.random.default_rng(SAMPLE_SEED)
    sample = random_generator.choice(item_count, SAMPLE_SIZE, replace=False)
    similarity = embeddings[sample] @ embeddings.T
    similarity[np.arange(SAMPLE_SIZE), sample] = -1
    most_similar = np.argmax(similarity, 1)
    check((most_similar == neighbours[sample, 0]).all(),
          f"stored nearest neighbour matches a fresh cosine search ({SAMPLE_SIZE} samples)")


def check_related_words(embeddings, text_count, per_item):
    """Check what the "Related words" board shows: for every word, its 8 most similar words.

    The browser works them out itself from embeddings.f32. Here they are worked out a second
    time and compared with the stored neighbour file, so two independent results must agree.
    """
    words = embeddings[:text_count]
    # Maths: the vectors have length 1, so the dot product of two of them is their cosine
    # similarity. A word's similarity with itself is set to -1 so that it cannot be its own neighbour.
    similarity = words @ words.T
    np.fill_diagonal(similarity, -1)
    fresh = np.argsort(-similarity, axis=1)[:, :BOARD_WORDS]

    # knn.u16 lists the nearest items of any kind. Keep the words (index below text_count), in order.
    stored = np.fromfile(DATA / "knn.u16", np.uint16).reshape(-1, per_item)[:text_count]
    words_that_agree = 0
    for word in range(text_count):
        stored_words = [index for index in stored[word] if index < text_count][:BOARD_WORDS]
        if stored_words == list(fresh[word][:len(stored_words)]) and len(stored_words) == BOARD_WORDS:
            words_that_agree += 1
    check(words_that_agree == text_count,
          f"the {BOARD_WORDS} most similar words of every word match the stored neighbours ({words_that_agree} of {text_count})")

    # The board puts a word at (1 - similarity) of its radius, so every value must lie between 0 and 1.
    shown = np.take_along_axis(similarity, fresh, axis=1)
    check(shown.min() >= 0 and shown.max() <= 1,
          f"all similarities shown on the board fit its scale (lowest {shown.min():.3f}, highest {shown.max():.3f})")
    check(bool((np.diff(shown, axis=1) <= 0).all()), "on every board the words are in order, most similar first")


def check_related_photos(universe, embeddings, text_count):
    """Check the row of photos under the board, and the five words the tab offers at the start."""
    words = embeddings[:text_count]
    photos = embeddings[text_count:]
    # Maths: dot product of unit vectors = cosine similarity. One row per word, one column per photo.
    similarity = words @ photos.T
    passing = (similarity >= PHOTO_CUT_OFF).sum(axis=1)          # photos above the cut-off, for every word
    with_none = int((passing == 0).sum())
    with_full_row = int((passing >= PHOTOS_SHOWN).sum())
    # for information only (nothing here can be wrong): how full the photo rows are
    print(f"  info  photo row: {with_full_row} words have a full row of {PHOTOS_SHOWN} photos, "
          f"{text_count - with_none - with_full_row} have 1 or 2, {with_none} have none")

    # Why photos are not placed on the board: a word's best photo is much less similar than its nearest word.
    word_to_word = words @ words.T
    np.fill_diagonal(word_to_word, -1)
    best_photo = float(np.median(similarity.max(axis=1)))
    nearest_word = float(np.median(word_to_word.max(axis=1)))
    check(best_photo < nearest_word,
          f"words and photos are on different scales (median best photo {best_photo:.2f}, median nearest word {nearest_word:.2f})")

    labels = universe["labels"][:text_count]
    for word in START_WORDS:
        is_stored = word in labels
        photo_count = int(passing[labels.index(word)]) if is_stored else 0
        check(is_stored and photo_count >= START_WORD_PHOTOS,
              f"start word '{word}' is a stored word with {photo_count} photos above the cut-off")


def check_labels(universe, item_count):
    """Check that every item has a label and a valid category."""
    check(len(universe["labels"]) == item_count and len(universe["cats"]) == item_count,
          "one label and one category per item")
    check(max(universe["cats"]) < len(universe["categories"]), "category ids are valid")


def check_images(universe, image_count):
    """Check the atlas, the credits and the preview files of the images."""
    atlas = universe["atlas"]
    atlas_picture = Image.open(DATA / atlas["file"])
    expected_size = (atlas["cols"] * atlas["tile"], atlas["rows"] * atlas["tile"])
    check(atlas_picture.size == expected_size,
          f"atlas is {atlas['cols']} x {atlas['rows']} tiles of {atlas['tile']} px")
    check(atlas["cols"] * atlas["rows"] >= image_count, "atlas has a tile for every image")

    credits = json.loads((DATA / "credits.json").read_text())
    check(len(credits) == image_count, "one credit entry per image")
    all_licences_allowed = True
    for credit in credits:
        if credit["license"] not in ALLOWED_LICENCES:
            all_licences_allowed = False
            break
    check(all_licences_allowed, "every image is CC0 or public domain")

    all_previews_exist = True
    for index in range(image_count):
        if not (DATA / "images" / f"{index}.webp").exists():
            all_previews_exist = False
            break
    check(all_previews_exist, "every image has a preview file")


def print_result(universe):
    """Print the numbers build.py recorded, then pass or stop with an error code."""
    print("\nstats recorded by build.py")
    for name, value in universe["stats"].items():
        print(f"  {name:42s} {value}")
    if errors:
        print(f"\n{len(errors)} check(s) failed")
        sys.exit(1)
    print("\nall checks passed")


def main():
    """Read universe.json, then check every data file against what it says."""
    universe = json.loads((DATA / "universe.json").read_text())
    item_count = universe["count"]
    dimension = universe["dim"]
    text_count = universe["nText"]
    image_count = universe["nImage"]
    neighbours_per_item = universe["k"]
    layer_count = universe["nLayers"]
    print(f"universe: {item_count} items = {text_count} text + {image_count} images, "
          f"dim {dimension}, {layer_count} layers")

    embeddings = check_embeddings(item_count, dimension, text_count, image_count)
    check_means(dimension)
    check_layouts(universe, item_count, text_count)
    check_layers(universe, layer_count, text_count)
    check_neighbours(embeddings, item_count, neighbours_per_item)
    check_related_words(embeddings, text_count, neighbours_per_item)
    check_labels(universe, item_count)
    if image_count:
        check_related_photos(universe, embeddings, text_count)
        check_images(universe, image_count)
    print_result(universe)


if __name__ == "__main__":
    main()
