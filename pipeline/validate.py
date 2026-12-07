"""Independent check of the files in ../data against the data contract.
Reads only the exported files (not the pipeline's intermediate state) and
exits non-zero if anything is inconsistent.

Run:  uv run python validate.py

Written with AI assistance (Claude Code); see ATTRIBUTION.md.
"""
from __future__ import annotations

import json
import sys

import numpy as np
from PIL import Image

from common import DATA

errors: list[str] = []


def check(cond: bool, msg: str):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        errors.append(msg)


def main():
    meta = json.loads((DATA / "universe.json").read_text())
    n, d, nt, ni, k, layers = meta["count"], meta["dim"], meta["nText"], meta["nImage"], meta["k"], meta["nLayers"]
    print(f"universe: {n} items = {nt} text + {ni} images, dim {d}, {layers} layers")

    emb = np.fromfile(DATA / "embeddings.f32", np.float32)
    check(emb.size == n * d, f"embeddings.f32 holds {n} x {d} floats")
    emb = emb.reshape(n, d)
    check(np.isfinite(emb).all(), "embeddings are finite")
    check(np.allclose(np.linalg.norm(emb, axis=1), 1, atol=1e-4), "embeddings are unit length")
    check(abs(emb[:nt].mean(0)).max() < 0.02, "text embeddings are centred")
    if ni:
        check(abs(emb[nt:].mean(0)).max() < 0.02, "image embeddings are centred")

    means = np.fromfile(DATA / "means.f32", np.float32)
    check(means.size == 2 * d, "means.f32 holds 2 x dim floats")

    for name in meta["layouts"]:
        pos = np.fromfile(DATA / f"layout_{name}.f32", np.float32)
        check(pos.size == n * 3 and np.isfinite(pos).all(), f"layout_{name}.f32 holds {n} finite positions")
        r90 = np.percentile(np.linalg.norm(pos.reshape(n, 3)[:nt], axis=1), 90)
        check(abs(r90 - meta["radius"]) < 12, f"layout_{name} 90th-percentile radius is about {meta['radius']:.0f} (got {r90:.1f})")
        tr = np.fromfile(DATA / f"trust_{name}.f32", np.float32)
        check(tr.size == n and tr.min() >= 0 and tr.max() <= 1, f"trust_{name}.f32 holds {n} values in [0, 1] (mean {tr.mean():.3f})")

    lay = np.fromfile(DATA / "layers.f32", np.float32)
    check(lay.size == layers * nt * 3 and np.isfinite(lay).all(), f"layers.f32 holds {layers} x {nt} finite positions")
    check(len(meta["layerPurity"]) == layers, "one purity value per layer")

    nn = np.fromfile(DATA / "knn.u16", np.uint16)
    check(nn.size == n * k and nn.max() < n, f"knn.u16 holds {n} x {k} valid indices")
    nn = nn.reshape(n, k)
    check(not (nn == np.arange(n)[:, None]).any(), "no item lists itself as a neighbour")
    # spot-check: stored neighbours really are the most similar items
    rng = np.random.default_rng(0)
    sample = rng.choice(n, 50, replace=False)
    sims = emb[sample] @ emb.T
    sims[np.arange(50), sample] = -1
    check((np.argmax(sims, 1) == nn[sample, 0]).all(), "stored nearest neighbour matches a fresh cosine search (50 samples)")

    check(len(meta["labels"]) == n and len(meta["cats"]) == n, "one label and one category per item")
    check(max(meta["cats"]) < len(meta["categories"]), "category ids are valid")

    if ni:
        at = meta["atlas"]
        img = Image.open(DATA / at["file"])
        check(img.size == (at["cols"] * at["tile"], at["rows"] * at["tile"]), f"atlas is {at['cols']} x {at['rows']} tiles of {at['tile']} px")
        check(at["cols"] * at["rows"] >= ni, "atlas has a tile for every image")
        credits = json.loads((DATA / "credits.json").read_text())
        check(len(credits) == ni, "one credit entry per image")
        check(all(c["license"] in ("cc0", "pdm") for c in credits), "every image is CC0 or public domain")
        check(all((DATA / "images" / f"{j}.webp").exists() for j in range(ni)), "every image has a preview file")

    print("\nstats recorded by build.py")
    for key, v in meta["stats"].items():
        print(f"  {key:42s} {v}")
    if errors:
        print(f"\n{len(errors)} check(s) failed")
        sys.exit(1)
    print("\nall checks passed")


if __name__ == "__main__":
    main()
