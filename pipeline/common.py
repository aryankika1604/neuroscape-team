"""Shared helpers for the NeuroScape offline pipeline.

Everything here is used by more than one script: where the folders are, which
models we load, how words and pictures are turned into CLIP vectors, and a few
small pieces of vector maths (unit length, nearest neighbours, centring).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

# Folders.
PIPE = Path(__file__).resolve().parent   # the pipeline/ folder this file is in
ROOT = PIPE.parent                       # the project folder
DATA = ROOT / "data"                     # files the web app loads
CACHE = PIPE / "cache"                   # results kept between runs

# Models, by their name on the Hugging Face Hub.
CLIP_ID = "openai/clip-vit-base-patch32"
MINILM_ID = "sentence-transformers/all-MiniLM-L6-v2"

# Ways to wrap a concept in a sentence before giving it to CLIP.
# "{}" is replaced by the concept, for example "a photo of dog".
TEMPLATE_SETS = {
    "raw": ["{}"],
    "photo": ["a photo of {}"],
    "ensemble": ["{}", "a photo of {}", "the concept of {}"],
}

TEXT_BATCH_SIZE = 256     # how many texts go through the model at once
IMAGE_BATCH_SIZE = 64     # how many images go through the model at once
SMALLEST_LENGTH = 1e-12   # stops a division by zero for an all-zero vector


def device() -> str:
    """Name of the fastest device PyTorch can use here: Apple GPU, NVIDIA GPU or CPU."""
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_concepts():
    """Read the concept lists. Returns (labels, category id of each label, category info).

    There is one text file per category, with one concept per line. Empty lines
    and lines that start with # are skipped. If a concept appears twice (upper
    and lower case count as the same), only the first one is kept.
    """
    concepts_folder = PIPE / "concepts"
    categories = json.loads((concepts_folder / "categories.json").read_text())
    labels = []
    category_ids = []
    seen_lowercase = set()
    for category in categories:
        concept_file = concepts_folder / f"{category['slug']}.txt"
        for line in concept_file.read_text().splitlines():
            label = line.strip()
            if not label or label.startswith("#"):
                continue
            if label.lower() in seen_lowercase:
                continue
            seen_lowercase.add(label.lower())
            labels.append(label)
            category_ids.append(category["id"])
    return labels, np.array(category_ids, dtype=np.int32), categories


def l2(vectors: np.ndarray) -> np.ndarray:
    """Scale every vector (every row) so that its length is 1.

    Maths: a vector's length is its L2 norm, the square root of the sum of its
    squared numbers. Dividing by it gives a unit vector. We do this because the
    dot product of two unit vectors is their cosine similarity, which is how
    CLIP compares meanings.
    """
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    safe_lengths = np.clip(lengths, SMALLEST_LENGTH, None)
    return vectors / safe_lengths


def load_clip():
    """Load the CLIP model and its processor (the part that prepares text and images)."""
    from transformers import CLIPModel, CLIPProcessor

    model = CLIPModel.from_pretrained(CLIP_ID).eval().to(device())
    processor = CLIPProcessor.from_pretrained(CLIP_ID)
    return model, processor


# "torch.no_grad()" on the functions below: we only run the model, we never
# train it, so PyTorch does not need to remember how to compute gradients.

@torch.no_grad()
def clip_text(model, processor, texts, templates=("{}",), batch_size=TEXT_BATCH_SIZE) -> np.ndarray:
    """CLIP embedding of every text: one unit-length row of 512 numbers each.

    Each template is embedded and L2-normalised, the results are averaged, and
    the average is L2-normalised again. (We add instead of dividing by the
    number of templates: the final normalisation makes the two the same.)
    The browser (src/ai/embedWorker.js) must do exactly the same.
    """
    total = None
    for template in templates:
        batch_outputs = []
        for start in range(0, len(texts), batch_size):
            sentences = []
            for text in texts[start : start + batch_size]:
                sentences.append(template.format(text))
            inputs = processor(text=sentences, return_tensors="pt", padding=True, truncation=True).to(device())
            features = model.get_text_features(**inputs)
            batch_outputs.append(features.float().cpu().numpy())
        template_embeddings = l2(np.concatenate(batch_outputs))
        if total is None:
            total = template_embeddings
        else:
            total = total + template_embeddings
    return l2(total).astype(np.float32)


@torch.no_grad()
def clip_text_layers(model, processor, texts, batch_size=TEXT_BATCH_SIZE):
    """What the CLIP text encoder holds for every text after each of its layers.

    A text becomes a row of tokens: a start token, the word pieces, an
    end-of-text token, then padding. Every layer keeps one vector per token.
    To get one vector per text we summarise the tokens in two ways:

    end_token  the vector at the end-of-text token (the one CLIP itself reads
               out after the last layer)
    mean       the average over the content tokens (everything after the start
               token up to and including the end-of-text token)

    Returns (end_token, mean). Each has the shape [layers + 1, texts, 512];
    index 0 is the embedding layer, before any transformer layer has run.
    """
    end_token_batches = []
    mean_batches = []
    for start in range(0, len(texts), batch_size):
        inputs = processor(text=texts[start : start + batch_size], return_tensors="pt",
                           padding=True, truncation=True).to(device())
        outputs = model.text_model(**inputs, output_hidden_states=True)
        token_ids = inputs["input_ids"]                       # [texts, tokens]
        hidden_states = torch.stack(outputs.hidden_states)    # [layers + 1, texts, tokens, 512]

        # The end-of-text token has the largest token id, so argmax finds where it is.
        end_positions = token_ids.argmax(dim=-1)

        # Summary 1: for every text, pick the vector at its end-of-text position.
        text_rows = torch.arange(token_ids.shape[0], device=token_ids.device)
        end_token_states = hidden_states[:, text_rows, end_positions]

        # Summary 2: average over the content tokens. The mask is 1 for positions
        # 1 .. end-of-text and 0 for the start token and the padding, so
        # "multiply by the mask, add up, divide by the mask's total" is a mean
        # over just the content tokens.
        token_positions = torch.arange(token_ids.shape[1], device=token_ids.device)[None, :]
        is_content = (token_positions >= 1) & (token_positions <= end_positions[:, None])
        content_mask = is_content.float()[..., None]
        mean_states = (hidden_states * content_mask).sum(2) / content_mask.sum(1)

        end_token_batches.append(end_token_states.float().cpu().numpy())
        mean_batches.append(mean_states.float().cpu().numpy())
    # Join the batches along the "texts" axis (axis 1).
    return np.concatenate(end_token_batches, axis=1), np.concatenate(mean_batches, axis=1)


@torch.no_grad()
def clip_images(model, processor, pil_images, batch_size=IMAGE_BATCH_SIZE) -> np.ndarray:
    """CLIP embedding of every image: one unit-length row of 512 numbers each."""
    batch_outputs = []
    for start in range(0, len(pil_images), batch_size):
        inputs = processor(images=pil_images[start : start + batch_size], return_tensors="pt").to(device())
        features = model.get_image_features(**inputs)
        batch_outputs.append(features.float().cpu().numpy())
    return l2(np.concatenate(batch_outputs)).astype(np.float32)


def knn(embeddings: np.ndarray, neighbour_count: int) -> np.ndarray:
    """For every item, the indices of its nearest neighbours, most similar first.

    Maths: the rows are unit vectors, so the matrix product below holds the
    cosine similarity of every pair of items (1 = same direction). An item is
    not allowed to be its own neighbour.
    """
    similarity = embeddings @ embeddings.T
    np.fill_diagonal(similarity, -np.inf)
    # Step 1: argpartition finds the most similar items of every row, in no
    # particular order. That is faster than sorting the whole row.
    nearest_unsorted = np.argpartition(-similarity, neighbour_count, axis=1)[:, :neighbour_count]
    # Step 2: sort just those few, from most to least similar.
    nearest_similarity = np.take_along_axis(similarity, nearest_unsorted, 1)
    order = np.argsort(-nearest_similarity, axis=1)
    return np.take_along_axis(nearest_unsorted, order, 1)


def purity(embeddings: np.ndarray, categories: np.ndarray, neighbour_count: int = 10) -> float:
    """How well categories stay together: the average share of an item's
    nearest neighbours that are in the same category as the item (0 to 1)."""
    neighbours = knn(embeddings, neighbour_count)
    same_category = categories[neighbours] == categories[:, None]
    return float(same_category.mean())


def centre(embeddings: np.ndarray):
    """Subtract the average vector from every row, then make the rows unit length again.

    Returns (centred embeddings, the average that was subtracted). All CLIP
    vectors share a large common part; removing it leaves what makes each
    concept different, and it brings text and image vectors closer together.
    """
    mean = embeddings.mean(0)
    centred = l2(embeddings - mean)
    return centred.astype(np.float32), mean.astype(np.float32)
