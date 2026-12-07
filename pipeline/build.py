"""Build every file the NeuroScape web app loads (see data contract in README).

  concepts/*.txt (+ cache/images_selected.json if present)
    -> CLIP embeddings -> per-modality centring -> PCA / UMAP layouts
    -> per-layer layouts -> true neighbours, trust scores, texture atlas
    -> ../data/*

Run:  uv run python build.py            (text only if no images were fetched)

Written with AI assistance (Claude Code); see ATTRIBUTION.md.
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

warnings.filterwarnings("ignore")
import umap  # noqa: E402

K = 16            # neighbours stored per item
TILE = 128        # atlas tile size in pixels
ATLAS_COLS = 32
RADIUS = 100.0    # 90th-percentile radius of every layout, in world units
TEMPLATES = TEMPLATE_SETS["ensemble"]
BROWSER_MODEL = "Xenova/clip-vit-base-patch32"

PARITY_STRINGS = [
    "dog", "a futuristic underwater research laboratory", "quantum computer", "sadness",
    "a red sports car parked by the beach", "Mount Everest", "jazz", "the smell of rain",
    "grandmother's kitchen", "black hole", "street food in Bangkok", "freedom",
]


def fit_scale(x: np.ndarray, ref: np.ndarray | None = None):
    """Centre on the reference cloud and scale so its 90th-percentile radius is RADIUS."""
    ref = x if ref is None else ref
    c = ref.mean(0)
    s = RADIUS / np.percentile(np.linalg.norm(ref - c, axis=1), 90)
    return c, s


def align(x: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Orthogonal Procrustes: the rotation/reflection of x that best matches target."""
    r, _ = orthogonal_procrustes(x, target)
    return r


def trust(emb_nn: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """Per point: share of its K true neighbours that are also among its K neighbours in 3D."""
    nn3 = NearestNeighbors(n_neighbors=K + 1).fit(pos).kneighbors(pos, return_distance=False)[:, 1:]
    return np.array([len(set(a) & set(b)) / K for a, b in zip(emb_nn, nn3)], dtype=np.float32)


def crop_square(img: Image.Image) -> Image.Image:
    w, h = img.size
    s = min(w, h)
    return img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))


def main():
    DATA.mkdir(exist_ok=True)
    labels, cats, meta = load_concepts()
    n_text = len(labels)
    model, proc = load_clip()
    stats = {}

    # ---------------------------------------------------------------- text
    print(f"embedding {n_text} concepts with templates {TEMPLATES}")
    t_raw = clip_text(model, proc, labels, TEMPLATES)
    t_emb, t_mean = centre(t_raw)
    stats["purity_text_raw"] = purity(t_raw, cats)
    stats["purity_text_centred"] = purity(t_emb, cats)

    # -------------------------------------------------------------- images
    manifest_path = CACHE / "images_selected.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else []
    manifest = [m for m in manifest if (PIPE / "raw_images" / f"{m['id']}.jpg").exists()]
    n_img = len(manifest)
    if n_img:
        print(f"embedding {n_img} images")
        pil = [Image.open(PIPE / "raw_images" / f"{m['id']}.jpg").convert("RGB") for m in manifest]
        i_raw = clip_images(model, proc, pil)
        i_emb, i_mean = centre(i_raw)
        # Gate 2: modality gap. How often is an image's nearest *text* concept its own query term?
        lower = {l.lower(): i for i, l in enumerate(labels)}
        truth = np.array([lower[m["term"].lower()] for m in manifest])
        for name, a, b in (("raw", i_raw, t_raw), ("centred", i_emb, t_emb)):
            sim = a @ b.T
            rank = (-sim).argsort(1)
            stats[f"gap_{name}_mean_cross_cos"] = float(sim.mean())
            stats[f"gap_{name}_top1"] = float((rank[:, 0] == truth).mean())
            stats[f"gap_{name}_top5"] = float((rank[:, :5] == truth[:, None]).any(1).mean())
            joint = np.concatenate([b, a])
            nn = knn(joint, 10)[n_text:]
            stats[f"gap_{name}_img_neighbours_that_are_text"] = float((nn < n_text).mean())
        img_cats = np.array([m["cat"] for m in manifest], dtype=np.int32)
    else:
        i_emb = np.zeros((0, t_emb.shape[1]), np.float32)
        i_mean = np.zeros(t_emb.shape[1], np.float32)
        img_cats = np.zeros(0, np.int32)

    emb = np.concatenate([t_emb, i_emb]).astype(np.float32)
    all_cats = np.concatenate([cats, img_cats])
    n = len(emb)
    nn_true = knn(emb, K)

    # ------------------------------------------------------------- layouts
    # Layouts are fitted on text only; images are projected into them afterwards
    # (PCA: same linear map. UMAP: its out-of-sample transform).
    print("layouts: PCA")
    pca = PCA(n_components=3, random_state=0).fit(t_emb)
    p_t = pca.transform(t_emb)
    c, s = fit_scale(p_t)
    p_all = (np.concatenate([p_t, pca.transform(i_emb)]) - c) * s if n_img else (p_t - c) * s
    stats["pca_explained_variance"] = float(pca.explained_variance_ratio_.sum())

    print("layouts: UMAP")
    um = umap.UMAP(n_components=3, n_neighbors=15, min_dist=0.35, metric="cosine", random_state=42)
    u_t = um.fit_transform(t_emb)
    u_i = um.transform(i_emb) if n_img else np.zeros((0, 3))
    c, s = fit_scale(u_t)
    u_all = (np.concatenate([u_t, u_i]) - c) * s
    rot = align(u_all[:n_text], p_all[:n_text])
    u_all = u_all @ rot

    trust_pca, trust_umap = trust(nn_true, p_all), trust(nn_true, u_all)
    stats["trust_pca"], stats["trust_umap"] = float(trust_pca.mean()), float(trust_umap.mean())
    stats["purity3d_pca"] = purity_3d(p_all[:n_text], cats)
    stats["purity3d_umap"] = purity_3d(u_all[:n_text], cats)

    # -------------------------------------------------------------- layers
    # End-of-text token state after every text-encoder layer (the token CLIP reads out).
    # Each layer gets its own UMAP, initialised from the next layer's layout and then
    # Procrustes-aligned to it, so scrubbing the slider morphs smoothly.
    print("layers")
    eos, _ = clip_text_layers(model, proc, labels)
    n_layers = eos.shape[0]
    layer_pos = np.zeros((n_layers, n_text, 3), np.float32)
    layer_purity, layer_purity3d = [], []
    nxt = u_all[:n_text]
    rng = np.random.default_rng(0)
    for layer in range(n_layers - 1, -1, -1):
        h, _ = centre(l2(eos[layer]))
        layer_purity.append(purity(h, cats))
        h = h + rng.normal(0, 1e-4, h.shape).astype(np.float32)  # break exact ties in early layers
        lu = umap.UMAP(n_components=3, n_neighbors=15, min_dist=0.35, metric="cosine",
                       random_state=42, init=nxt / RADIUS * 10).fit_transform(h)
        c, s = fit_scale(lu)
        lu = (lu - c) * s
        lu = lu @ align(lu, nxt)
        layer_pos[layer] = lu
        layer_purity3d.append(purity_3d(lu, cats))
        nxt = lu
        print(f"  layer {layer:2d}: purity {layer_purity[-1]:.3f}  (3D {layer_purity3d[-1]:.3f})")
    layer_purity.reverse()
    layer_purity3d.reverse()

    # --------------------------------------------------------------- atlas
    images_meta = []
    if n_img:
        (DATA / "images").mkdir(exist_ok=True)
        for old in (DATA / "images").glob("*.webp"):
            old.unlink()
        rows = math.ceil(n_img / ATLAS_COLS)
        atlas = Image.new("RGB", (ATLAS_COLS * TILE, rows * TILE))
        for j, (m, img) in enumerate(zip(manifest, pil)):
            atlas.paste(crop_square(img).resize((TILE, TILE), Image.LANCZOS),
                        ((j % ATLAS_COLS) * TILE, (j // ATLAS_COLS) * TILE))
            big = img.copy()
            big.thumbnail((384, 384), Image.LANCZOS)
            big.save(DATA / "images" / f"{j}.webp", quality=80)
            images_meta.append({k: m[k] for k in
                                ("term", "title", "creator", "license", "license_version", "source", "landing_url")})
        atlas.save(DATA / "atlas_0.webp", quality=86)
        (DATA / "credits.json").write_text(json.dumps(images_meta, indent=1))

    # -------------------------------------------------------------- export
    emb.tofile(DATA / "embeddings.f32")
    np.stack([t_mean, i_mean]).astype(np.float32).tofile(DATA / "means.f32")
    p_all.astype(np.float32).tofile(DATA / "layout_pca.f32")
    u_all.astype(np.float32).tofile(DATA / "layout_umap.f32")
    layer_pos.tofile(DATA / "layers.f32")
    nn_true.astype(np.uint16).tofile(DATA / "knn.u16")
    trust_pca.tofile(DATA / "trust_pca.f32")
    trust_umap.tofile(DATA / "trust_umap.f32")

    universe = {
        "model": CLIP_ID, "browserModel": BROWSER_MODEL, "dim": int(emb.shape[1]),
        "templates": TEMPLATES, "count": n, "nText": n_text, "nImage": n_img, "k": K,
        "layouts": ["umap", "pca"], "nLayers": int(n_layers), "radius": RADIUS,
        "layerPurity": [round(x, 4) for x in layer_purity],
        "categories": meta, "labels": labels + [m["term"] for m in manifest],
        "cats": all_cats.tolist(),
        "atlas": {"file": "atlas_0.webp", "tile": TILE, "cols": ATLAS_COLS,
                  "rows": math.ceil(n_img / ATLAS_COLS)} if n_img else None,
        "stats": {k: round(v, 4) for k, v in stats.items()},
    }
    (DATA / "universe.json").write_text(json.dumps(universe, separators=(",", ":")))

    # Fixture for the browser/Node parity check (vectors before centring).
    single = clip_text(model, proc, PARITY_STRINGS, ["{}"])
    ens = clip_text(model, proc, PARITY_STRINGS, TEMPLATES)
    fixture = {
        "model": CLIP_ID, "templates": TEMPLATES, "strings": PARITY_STRINGS,
        "single": np.round(single, 5).tolist(), "ensemble": np.round(ens, 5).tolist(),
    }
    if n_img:
        # Image parity uses the exported preview files, exactly as a browser would fetch them.
        files = [f"images/{j}.webp" for j in range(min(6, n_img))]
        vecs = clip_images(model, proc, [Image.open(DATA / f).convert("RGB") for f in files])
        fixture["imageFiles"] = files
        fixture["images"] = np.round(vecs, 5).tolist()
    (ROOT / "tools" / "parity_fixture.json").write_text(json.dumps(fixture))

    print("\nstats")
    for k, v in stats.items():
        print(f"  {k:42s} {v:.4f}")
    print(f"\nwrote {n} items ({n_text} text, {n_img} images) to {DATA}")


def purity_3d(pos: np.ndarray, cats: np.ndarray, k: int = 10) -> float:
    nn = NearestNeighbors(n_neighbors=k + 1).fit(pos).kneighbors(pos, return_distance=False)[:, 1:]
    return float((cats[nn] == cats[:, None]).mean())


if __name__ == "__main__":
    main()
