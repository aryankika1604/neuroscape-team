"""Build every file the NeuroScape web app loads (see data contract in README).

  concepts/*.txt (+ cache/images_selected.json if present)
    -> CLIP embeddings -> per-modality centring -> PCA / UMAP layouts
    -> per-layer layouts -> true neighbours, trust scores, texture atlas
    -> ../data/*

Run:  uv run python build.py            (text only if no images were fetched)
"""
from __future__ import annotations

import json
import math
import warnings

import numpy as np
from PIL import Image
from scipy.linalg import orthogonal_procrustes
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

from common import (
    CACHE, CLIP_ID, DATA, PIPE, ROOT, TEMPLATE_SETS, centre, clip_images, clip_text,
    clip_text_layers, knn, l2, load_clip, load_concepts, purity,
)

# UMAP prints warnings we cannot act on, so they are switched off before it is imported.
warnings.filterwarnings("ignore")
import umap  # noqa: E402

# Inputs.
RAW_IMAGES = PIPE / "raw_images"
SELECTION_FILE = CACHE / "images_selected.json"   # written by fetch_images.py
TEMPLATES = TEMPLATE_SETS["ensemble"]
BROWSER_MODEL = "Xenova/clip-vit-base-patch32"

# Neighbours.
NEIGHBOURS_STORED = 16    # true neighbours saved per item
PURITY_NEIGHBOURS = 10    # neighbours looked at when measuring category purity

# Layouts.
RADIUS = 100.0            # 90th-percentile radius of every layout, in world units
PCA_SEED = 0
UMAP_NEIGHBOURS = 15
UMAP_MIN_DISTANCE = 0.35
UMAP_SEED = 42
UMAP_START_RADIUS = 10    # UMAP likes to start from coordinates of about this size
TIE_NOISE_SIZE = 1e-4     # tiny noise that separates identical vectors in early layers
TIE_NOISE_SEED = 0

# Images.
TILE = 128                # atlas tile size in pixels
ATLAS_COLUMNS = 32
ATLAS_QUALITY = 86
PREVIEW_SIZE = 384        # longest side of a preview image in pixels
PREVIEW_QUALITY = 80
CREDIT_FIELDS = ("term", "title", "creator", "license", "license_version", "source", "landing_url")

# Texts for the check that the browser computes the same vectors as this pipeline.
PARITY_STRINGS = [
    "dog", "a futuristic underwater research laboratory", "quantum computer", "sadness",
    "a red sports car parked by the beach", "Mount Everest", "jazz", "the smell of rain",
    "grandmother's kitchen", "black hole", "street food in Bangkok", "freedom",
]
PARITY_IMAGE_COUNT = 6


# ------------------------------------------------------------- small helpers

def fit_scale(positions: np.ndarray):
    """Find the shift and scale that bring a cloud of points to our standard size.

    Returns (centre point, scale). After "(positions - centre point) * scale"
    the cloud is centred on the origin and 90% of its points are within RADIUS
    of it. We use the 90th percentile and not the farthest point, so that a few
    far-away points do not shrink everything else.
    """
    centre_point = positions.mean(0)
    distances = np.linalg.norm(positions - centre_point, axis=1)
    scale = RADIUS / np.percentile(distances, 90)
    return centre_point, scale


def rotation_to_match(positions: np.ndarray, target: np.ndarray) -> np.ndarray:
    """The rotation (or mirror image) of positions that brings them closest to target.

    Maths: this is the orthogonal Procrustes problem. It finds the matrix R,
    which may only rotate or mirror, that makes "positions @ R" as close as
    possible to target (smallest sum of squared distances). We use it so that
    two layouts of the same items face the same way, and moving from one to
    the other does not spin the whole cloud.
    """
    rotation, _ = orthogonal_procrustes(positions, target)
    return rotation


def nearest_in_3d(positions: np.ndarray, neighbour_count: int) -> np.ndarray:
    """For every point, the indices of its nearest points in the 3D layout."""
    # We ask for one more, because the nearest point to every point is itself;
    # that first column is then dropped.
    finder = NearestNeighbors(n_neighbors=neighbour_count + 1).fit(positions)
    neighbours = finder.kneighbors(positions, return_distance=False)
    return neighbours[:, 1:]


def trust(true_neighbours: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """How far a 3D layout can be trusted, per point (0 to 1).

    It is the share of a point's true neighbours (in the full 512 dimensions)
    that are also among its nearest neighbours in 3D.
    """
    layout_neighbours = nearest_in_3d(positions, NEIGHBOURS_STORED)
    scores = []
    for true_row, layout_row in zip(true_neighbours, layout_neighbours):
        shared = set(true_row) & set(layout_row)
        scores.append(len(shared) / NEIGHBOURS_STORED)
    return np.array(scores, dtype=np.float32)


def purity_3d(positions: np.ndarray, categories: np.ndarray) -> float:
    """Like purity() in common.py, but with neighbours measured in the 3D layout."""
    neighbours = nearest_in_3d(positions, PURITY_NEIGHBOURS)
    same_category = categories[neighbours] == categories[:, None]
    return float(same_category.mean())


def crop_square(picture: Image.Image) -> Image.Image:
    """Cut the largest centred square out of a picture."""
    width, height = picture.size
    side = min(width, height)
    left = (width - side) // 2
    top = (height - side) // 2
    return picture.crop((left, top, left + side, top + side))


# ---------------------------------------------------------------- embeddings

def embed_text(model, processor, labels, categories, stats):
    """Embed every concept. Returns (raw embeddings, centred embeddings, their mean)."""
    print(f"embedding {len(labels)} concepts with templates {TEMPLATES}")
    text_raw = clip_text(model, processor, labels, TEMPLATES)
    text_embeddings, text_mean = centre(text_raw)
    stats["purity_text_raw"] = purity(text_raw, categories)
    stats["purity_text_centred"] = purity(text_embeddings, categories)
    return text_raw, text_embeddings, text_mean


def load_image_manifest():
    """The list of selected images whose file is really on disk (empty if none were fetched)."""
    if not SELECTION_FILE.exists():
        return []
    manifest = []
    for entry in json.loads(SELECTION_FILE.read_text()):
        if (RAW_IMAGES / f"{entry['id']}.jpg").exists():
            manifest.append(entry)
    return manifest


def embed_images(model, processor, manifest, dimension):
    """Open and embed every image.

    Returns (pictures, raw embeddings, centred embeddings, their mean).
    Without images the arrays are empty, so the later steps need no special case.
    """
    if not manifest:
        return [], None, np.zeros((0, dimension), np.float32), np.zeros(dimension, np.float32)
    print(f"embedding {len(manifest)} images")
    pictures = []
    for entry in manifest:
        pictures.append(Image.open(RAW_IMAGES / f"{entry['id']}.jpg").convert("RGB"))
    image_raw = clip_images(model, processor, pictures)
    image_embeddings, image_mean = centre(image_raw)
    return pictures, image_raw, image_embeddings, image_mean


def add_gap_stats(stats, name, image_vectors, text_vectors, true_concept):
    """Measure how well images and texts mix, for one version of the embeddings."""
    text_count = len(text_vectors)
    # Cosine similarity of every image with every concept (all rows are unit vectors).
    similarity = image_vectors @ text_vectors.T
    # For every image: the concepts in order, most similar first.
    ranking = (-similarity).argsort(1)
    stats[f"gap_{name}_mean_cross_cos"] = float(similarity.mean())
    best_is_right = ranking[:, 0] == true_concept
    stats[f"gap_{name}_top1"] = float(best_is_right.mean())
    right_in_top_five = (ranking[:, :5] == true_concept[:, None]).any(1)
    stats[f"gap_{name}_top5"] = float(right_in_top_five.mean())
    # Put texts and images in one set: how many of an image's neighbours are texts?
    joint = np.concatenate([text_vectors, image_vectors])
    image_neighbours = knn(joint, PURITY_NEIGHBOURS)[text_count:]
    stats[f"gap_{name}_img_neighbours_that_are_text"] = float((image_neighbours < text_count).mean())


def measure_modality_gap(stats, manifest, labels, text_raw, text_embeddings, image_raw, image_embeddings):
    """Gate 2: modality gap. How often is an image's nearest *text* concept its own query term?

    CLIP puts images and texts in two separate regions (the "modality gap").
    We measure it before centring ("raw") and after ("centred").
    """
    label_positions = {}
    for position, label in enumerate(labels):
        label_positions[label.lower()] = position
    true_concept = []
    for entry in manifest:
        true_concept.append(label_positions[entry["term"].lower()])
    true_concept = np.array(true_concept)
    add_gap_stats(stats, "raw", image_raw, text_raw, true_concept)
    add_gap_stats(stats, "centred", image_embeddings, text_embeddings, true_concept)


def image_category_ids(manifest) -> np.ndarray:
    """The category id of every image."""
    ids = []
    for entry in manifest:
        ids.append(entry["cat"])
    return np.array(ids, dtype=np.int32)


# ------------------------------------------------------------------- layouts
# Layouts are fitted on text only; images are projected into them afterwards
# (PCA: same linear map. UMAP: its out-of-sample transform).

def layout_pca(text_embeddings, image_embeddings, stats):
    """3D positions from PCA: the three directions along which the concepts differ most."""
    print("layouts: PCA")
    pca = PCA(n_components=3, random_state=PCA_SEED).fit(text_embeddings)
    positions = pca.transform(text_embeddings)
    centre_point, scale = fit_scale(positions)
    if len(image_embeddings):
        positions = np.concatenate([positions, pca.transform(image_embeddings)])
    positions = (positions - centre_point) * scale
    stats["pca_explained_variance"] = float(pca.explained_variance_ratio_.sum())
    return positions


def layout_umap(text_embeddings, image_embeddings, pca_positions):
    """3D positions from UMAP, which tries to keep similar concepts close together.

    The result is turned to face the same way as the PCA layout, so switching
    between the two in the app is a gentle move and not a spin.
    """
    print("layouts: UMAP")
    reducer = umap.UMAP(n_components=3, n_neighbors=UMAP_NEIGHBOURS, min_dist=UMAP_MIN_DISTANCE,
                        metric="cosine", random_state=UMAP_SEED)
    text_positions = reducer.fit_transform(text_embeddings)
    if len(image_embeddings):
        image_positions = reducer.transform(image_embeddings)
    else:
        image_positions = np.zeros((0, 3))
    centre_point, scale = fit_scale(text_positions)
    positions = (np.concatenate([text_positions, image_positions]) - centre_point) * scale
    text_count = len(text_embeddings)
    rotation = rotation_to_match(positions[:text_count], pca_positions[:text_count])
    return positions @ rotation


def layout_one_layer(states, positions_above, noise_generator):
    """UMAP layout of one text-encoder layer, started from and turned towards the layer above."""
    # break exact ties in early layers
    noise = noise_generator.normal(0, TIE_NOISE_SIZE, states.shape).astype(np.float32)
    states = states + noise
    reducer = umap.UMAP(n_components=3, n_neighbors=UMAP_NEIGHBOURS, min_dist=UMAP_MIN_DISTANCE,
                        metric="cosine", random_state=UMAP_SEED,
                        init=positions_above / RADIUS * UMAP_START_RADIUS)
    positions = reducer.fit_transform(states)
    centre_point, scale = fit_scale(positions)
    positions = (positions - centre_point) * scale
    return positions @ rotation_to_match(positions, positions_above)


def layout_layers(model, processor, labels, categories, final_positions):
    """A 3D layout of the concepts after every layer of the CLIP text encoder.

    We use the end-of-text token state after every layer (the token CLIP reads
    out). Each layer gets its own UMAP, initialised from the next layer's
    layout and then Procrustes-aligned to it, so scrubbing the slider morphs
    smoothly. That is why the loop runs from the last layer down to the first.

    Returns (positions of every layer, purity of every layer).
    """
    print("layers")
    end_token_states, _ = clip_text_layers(model, processor, labels)
    layer_count = end_token_states.shape[0]
    layer_positions = np.zeros((layer_count, len(labels), 3), np.float32)
    layer_purity = []
    positions_above = final_positions
    noise_generator = np.random.default_rng(TIE_NOISE_SEED)
    for layer in range(layer_count - 1, -1, -1):
        states, _ = centre(l2(end_token_states[layer]))
        layer_purity.append(purity(states, categories))
        positions = layout_one_layer(states, positions_above, noise_generator)
        layer_positions[layer] = positions
        positions_above = positions
        layer_purity_3d = purity_3d(positions, categories)
        print(f"  layer {layer:2d}: purity {layer_purity[-1]:.3f}  (3D {layer_purity_3d:.3f})")
    layer_purity.reverse()   # the loop went from last to first; store first to last
    return layer_positions, layer_purity


# -------------------------------------------------------------- output files

def write_images(manifest, pictures):
    """Write the atlas (all images as small tiles in one picture), a larger
    preview of every image, and the credits list."""
    image_folder = DATA / "images"
    image_folder.mkdir(exist_ok=True)
    for old_file in image_folder.glob("*.webp"):
        old_file.unlink()
    rows = math.ceil(len(manifest) / ATLAS_COLUMNS)
    atlas = Image.new("RGB", (ATLAS_COLUMNS * TILE, rows * TILE))
    credits = []
    for index, (entry, picture) in enumerate(zip(manifest, pictures)):
        tile = crop_square(picture).resize((TILE, TILE), Image.LANCZOS)
        column = index % ATLAS_COLUMNS
        row = index // ATLAS_COLUMNS
        atlas.paste(tile, (column * TILE, row * TILE))
        preview = picture.copy()
        preview.thumbnail((PREVIEW_SIZE, PREVIEW_SIZE), Image.LANCZOS)
        preview.save(image_folder / f"{index}.webp", quality=PREVIEW_QUALITY)
        credit = {}
        for field in CREDIT_FIELDS:
            credit[field] = entry[field]
        credits.append(credit)
    atlas.save(DATA / "atlas_0.webp", quality=ATLAS_QUALITY)
    (DATA / "credits.json").write_text(json.dumps(credits, indent=1))


def write_arrays(embeddings, text_mean, image_mean, pca_positions, umap_positions,
                 layer_positions, true_neighbours, trust_pca, trust_umap):
    """Write the number arrays as raw binary files (.f32 = 32-bit floats, .u16 = 16-bit integers)."""
    embeddings.tofile(DATA / "embeddings.f32")
    np.stack([text_mean, image_mean]).astype(np.float32).tofile(DATA / "means.f32")
    pca_positions.astype(np.float32).tofile(DATA / "layout_pca.f32")
    umap_positions.astype(np.float32).tofile(DATA / "layout_umap.f32")
    layer_positions.tofile(DATA / "layers.f32")
    true_neighbours.astype(np.uint16).tofile(DATA / "knn.u16")
    trust_pca.tofile(DATA / "trust_pca.f32")
    trust_umap.tofile(DATA / "trust_umap.f32")


def write_universe(labels, manifest, category_info, item_categories, dimension,
                   layer_count, layer_purity, stats):
    """Write universe.json: the labels, categories, counts and settings the app needs."""
    image_count = len(manifest)
    image_labels = []
    for entry in manifest:
        image_labels.append(entry["term"])
    rounded_layer_purity = []
    for value in layer_purity:
        rounded_layer_purity.append(round(value, 4))
    rounded_stats = {}
    for name, value in stats.items():
        rounded_stats[name] = round(value, 4)
    atlas = None
    if image_count:
        atlas = {"file": "atlas_0.webp", "tile": TILE, "cols": ATLAS_COLUMNS,
                 "rows": math.ceil(image_count / ATLAS_COLUMNS)}
    universe = {
        "model": CLIP_ID, "browserModel": BROWSER_MODEL, "dim": dimension,
        "templates": TEMPLATES, "count": len(labels) + image_count, "nText": len(labels),
        "nImage": image_count, "k": NEIGHBOURS_STORED,
        "layouts": ["umap", "pca"], "nLayers": layer_count, "radius": RADIUS,
        "layerPurity": rounded_layer_purity,
        "categories": category_info, "labels": labels + image_labels,
        "cats": item_categories.tolist(),
        "atlas": atlas,
        "stats": rounded_stats,
    }
    (DATA / "universe.json").write_text(json.dumps(universe, separators=(",", ":")))


def write_parity_fixture(model, processor, image_count):
    """Write tools/parity_fixture.json: known texts and images with the vectors
    this pipeline gets for them (before centring). The browser/Node parity
    check computes the same vectors and compares."""
    single = clip_text(model, processor, PARITY_STRINGS, ["{}"])
    ensemble = clip_text(model, processor, PARITY_STRINGS, TEMPLATES)
    fixture = {
        "model": CLIP_ID, "templates": TEMPLATES, "strings": PARITY_STRINGS,
        "single": np.round(single, 5).tolist(), "ensemble": np.round(ensemble, 5).tolist(),
    }
    if image_count:
        # Image parity uses the exported preview files, exactly as a browser would fetch them.
        files = []
        pictures = []
        for index in range(min(PARITY_IMAGE_COUNT, image_count)):
            files.append(f"images/{index}.webp")
            pictures.append(Image.open(DATA / files[-1]).convert("RGB"))
        vectors = clip_images(model, processor, pictures)
        fixture["imageFiles"] = files
        fixture["images"] = np.round(vectors, 5).tolist()
    (ROOT / "tools" / "parity_fixture.json").write_text(json.dumps(fixture))


def print_summary(stats, text_count, image_count):
    """Print the measured numbers and what was written."""
    print("\nstats")
    for name, value in stats.items():
        print(f"  {name:42s} {value:.4f}")
    print(f"\nwrote {text_count + image_count} items ({text_count} text, {image_count} images) to {DATA}")


def main():
    """Build everything, step by step."""
    DATA.mkdir(exist_ok=True)
    labels, text_categories, category_info = load_concepts()
    text_count = len(labels)
    model, processor = load_clip()
    stats = {}   # numbers about the result: printed at the end and saved in universe.json

    # 1. Embeddings: one vector of 512 numbers for every concept and every image.
    text_raw, text_embeddings, text_mean = embed_text(model, processor, labels, text_categories, stats)
    manifest = load_image_manifest()
    image_count = len(manifest)
    dimension = text_embeddings.shape[1]
    pictures, image_raw, image_embeddings, image_mean = embed_images(model, processor, manifest, dimension)
    if image_count:
        measure_modality_gap(stats, manifest, labels, text_raw, text_embeddings, image_raw, image_embeddings)
    embeddings = np.concatenate([text_embeddings, image_embeddings]).astype(np.float32)
    item_categories = np.concatenate([text_categories, image_category_ids(manifest)])

    # 2. True neighbours: measured on the full vectors, before anything is squeezed into 3D.
    true_neighbours = knn(embeddings, NEIGHBOURS_STORED)

    # 3. Two 3D layouts of the same items, and how much each one can be trusted.
    pca_positions = layout_pca(text_embeddings, image_embeddings, stats)
    umap_positions = layout_umap(text_embeddings, image_embeddings, pca_positions)
    trust_pca = trust(true_neighbours, pca_positions)
    trust_umap = trust(true_neighbours, umap_positions)
    stats["trust_pca"] = float(trust_pca.mean())
    stats["trust_umap"] = float(trust_umap.mean())
    stats["purity3d_pca"] = purity_3d(pca_positions[:text_count], text_categories)
    stats["purity3d_umap"] = purity_3d(umap_positions[:text_count], text_categories)

    # 4. One layout per layer of the text encoder (concepts only).
    layer_positions, layer_purity = layout_layers(model, processor, labels, text_categories,
                                                  umap_positions[:text_count])

    # 5. Write everything the web app loads.
    if image_count:
        write_images(manifest, pictures)
    write_arrays(embeddings, text_mean, image_mean, pca_positions, umap_positions,
                 layer_positions, true_neighbours, trust_pca, trust_umap)
    write_universe(labels, manifest, category_info, item_categories, dimension,
                   len(layer_positions), layer_purity, stats)
    write_parity_fixture(model, processor, image_count)
    print_summary(stats, text_count, image_count)


if __name__ == "__main__":
    main()
