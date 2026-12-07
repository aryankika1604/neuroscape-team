"""Shared helpers for the NeuroScape offline pipeline.

Written with AI assistance (Claude Code); see ATTRIBUTION.md.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

PIPE = Path(__file__).resolve().parent
ROOT = PIPE.parent
DATA = ROOT / "data"
CACHE = PIPE / "cache"

CLIP_ID = "openai/clip-vit-base-patch32"
MINILM_ID = "sentence-transformers/all-MiniLM-L6-v2"

TEMPLATE_SETS = {
    "raw": ["{}"],
    "photo": ["a photo of {}"],
    "ensemble": ["{}", "a photo of {}", "the concept of {}"],
}


def device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_concepts():
    """Return (labels, category ids, category metadata). First occurrence of a label wins."""
    cats = json.loads((PIPE / "concepts" / "categories.json").read_text())
    labels, cat_ids, seen = [], [], set()
    for c in cats:
        for line in (PIPE / "concepts" / f"{c['slug']}.txt").read_text().splitlines():
            label = line.strip()
            if not label or label.startswith("#") or label.lower() in seen:
                continue
            seen.add(label.lower())
            labels.append(label)
            cat_ids.append(c["id"])
    return labels, np.array(cat_ids, dtype=np.int32), cats


def l2(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12, None)


def load_clip():
    from transformers import CLIPModel, CLIPProcessor

    model = CLIPModel.from_pretrained(CLIP_ID).eval().to(device())
    proc = CLIPProcessor.from_pretrained(CLIP_ID)
    return model, proc


@torch.no_grad()
def clip_text(model, proc, texts, templates=("{}",), batch=256) -> np.ndarray:
    """Projected CLIP text embeddings. Each template is embedded and L2-normalised,
    the results are averaged, and the average is L2-normalised again.
    The browser (src/ai/embedWorker.js) must do exactly the same."""
    acc = None
    for t in templates:
        outs = []
        for i in range(0, len(texts), batch):
            chunk = [t.format(x) for x in texts[i : i + batch]]
            inp = proc(text=chunk, return_tensors="pt", padding=True, truncation=True).to(device())
            outs.append(model.get_text_features(**inp).float().cpu().numpy())
        e = l2(np.concatenate(outs))
        acc = e if acc is None else acc + e
    return l2(acc).astype(np.float32)


@torch.no_grad()
def clip_text_layers(model, proc, texts, batch=256):
    """Per-layer hidden states of the CLIP text encoder, pooled two ways.

    Returns (eos, mean): each is [L+1, N, 512] where index 0 is the embedding layer.
    eos  = state at the end-of-text token (what CLIP itself pools at the last layer)
    mean = average over the content tokens (between start and end tokens, end included)
    """
    eos_all, mean_all = [], []
    for i in range(0, len(texts), batch):
        inp = proc(text=texts[i : i + batch], return_tensors="pt", padding=True, truncation=True).to(device())
        out = model.text_model(**inp, output_hidden_states=True)
        ids = inp["input_ids"]
        eos_idx = ids.argmax(dim=-1)  # end-of-text has the largest token id
        pos = torch.arange(ids.shape[1], device=ids.device)[None, :]
        mask = ((pos >= 1) & (pos <= eos_idx[:, None])).float()[..., None]
        hs = torch.stack(out.hidden_states)  # [L+1, B, T, D]
        rows = torch.arange(ids.shape[0], device=ids.device)
        eos_all.append(hs[:, rows, eos_idx].float().cpu().numpy())
        mean_all.append(((hs * mask).sum(2) / mask.sum(1)).float().cpu().numpy())
    return np.concatenate(eos_all, axis=1), np.concatenate(mean_all, axis=1)


@torch.no_grad()
def clip_images(model, proc, pil_images, batch=64) -> np.ndarray:
    outs = []
    for i in range(0, len(pil_images), batch):
        inp = proc(images=pil_images[i : i + batch], return_tensors="pt").to(device())
        outs.append(model.get_image_features(**inp).float().cpu().numpy())
    return l2(np.concatenate(outs)).astype(np.float32)


def knn(emb: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k nearest neighbours by cosine similarity (self excluded)."""
    sim = emb @ emb.T
    np.fill_diagonal(sim, -np.inf)
    idx = np.argpartition(-sim, k, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(sim, idx, 1), axis=1)
    return np.take_along_axis(idx, order, 1)


def purity(emb: np.ndarray, cats: np.ndarray, k: int = 10) -> float:
    """Mean fraction of each item's k nearest neighbours that share its category."""
    nn = knn(emb, k)
    return float((cats[nn] == cats[:, None]).mean())


def centre(emb: np.ndarray):
    mean = emb.mean(0)
    return l2(emb - mean).astype(np.float32), mean.astype(np.float32)
