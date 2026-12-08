"""Day-1 gates: decide whether CLIP is good enough before building on it.

Gate 1  text cluster quality (CLIP template variants vs MiniLM)
Gate 4  is concept fusion interesting?
Gate 5  which pooling makes the layer view show a progression?

Gates 2 (modality gap) and 3 (browser parity) need images / a browser and are
run later by build.py and tools/parity.html. The results are in SPIKE.md.

Run:  uv run python spike.py

main() at the bottom runs the three gates in order; each gate is one function.
"""
from __future__ import annotations

import numpy as np

from common import (
    MINILM_ID, TEMPLATE_SETS, centre, clip_text, clip_text_layers, device, knn, l2,
    load_clip, load_concepts, purity,
)

# Pairs of concepts that are blended in gate 4.
FUSION_PAIRS = [
    ("human", "robot"), ("forest", "city"), ("music", "mathematics"), ("ocean", "galaxy"),
    ("dog", "wolf"), ("king", "dragon"), ("doctor", "robot"), ("painting", "computer"),
    ("fear", "joy"), ("bird", "airplane"), ("horse", "car"), ("fire", "ice"),
    ("brain", "computer"), ("guitar", "violin"), ("pizza", "sushi"), ("soccer", "chess"),
    ("castle", "skyscraper"), ("wizard", "scientist"), ("love", "war"), ("tree", "lung"),
]
FUSION_STEPS = (0.25, 0.5, 0.75)   # how far along the way from A to B each blend is taken
FUSION_SHOWN = 5                   # nearest concepts printed for each blend
NEIGHBOUR_COUNT = 10               # neighbours looked at for the purity of a category
MINILM_BATCH_SIZE = 256            # how many texts go through MiniLM at once


def slerp(start, end, fraction):
    """Blend two unit vectors along the arc between them (spherical interpolation).

    Maths: `angle` is the angle between the two vectors. fraction = 0 gives `start`,
    fraction = 1 gives `end`, and in between the result moves along the arc at an even
    pace. A straight-line blend would cut through the inside of the sphere, so its length
    and pace would change on the way.
    """
    angle = np.arccos(np.clip(start @ end, -1, 1))
    if angle < 1e-6:
        # the two vectors are (almost) the same: nothing to blend
        return start
    return (np.sin((1 - fraction) * angle) * start + np.sin(fraction * angle) * end) / np.sin(angle)


def gate_1_cluster_quality(model, processor, labels, categories, category_info):
    """Gate 1: do concepts of the same category end up near each other?

    "Purity" is the share of a concept's 10 nearest neighbours that are in its own category.
    It is printed for every way of wrapping a concept in a sentence for CLIP (the template
    sets), raw and centred, and for the MiniLM text model as a comparison.
    Returns the centred embeddings of the CLIP template set with the best centred purity.
    """
    # chance: the purity to expect if neighbours were picked at random
    chance = float(np.mean(np.bincount(categories) / len(categories)))
    print("GATE 1  10-NN category purity (chance = %.3f)" % chance)
    variants = {}
    best_name = None
    best_purity = None
    for name, templates in TEMPLATE_SETS.items():
        embeddings = clip_text(model, processor, labels, templates)
        variants[name] = embeddings
        centred, _ = centre(embeddings)
        centred_purity = purity(centred, categories)
        print(f"  CLIP {name:9s} raw={purity(embeddings, categories):.3f}  centred={centred_purity:.3f}")
        if best_purity is None or centred_purity > best_purity:
            best_name = name
            best_purity = centred_purity

    # imported here because loading this library takes a while
    from sentence_transformers import SentenceTransformer

    minilm = SentenceTransformer(MINILM_ID, device=device())
    minilm_embeddings = l2(minilm.encode(labels, batch_size=MINILM_BATCH_SIZE, convert_to_numpy=True, normalize_embeddings=True))
    minilm_centred, _ = centre(minilm_embeddings)
    print(f"  MiniLM          raw={purity(minilm_embeddings, categories):.3f}  centred={purity(minilm_centred, categories):.3f}")

    embeddings, _ = centre(variants[best_name])
    print(f"  -> best CLIP template set: {best_name}\n")

    # the same purity, for every category on its own
    neighbours = knn(embeddings, NEIGHBOUR_COUNT)
    per_category = []
    for category in category_info:
        in_category = categories == category["id"]
        category_purity = float((categories[neighbours[in_category]] == category["id"]).mean())
        per_category.append((category_purity, category["name"]))
    parts = []
    for category_purity, name in sorted(per_category):
        parts.append(f"{name} {category_purity:.2f}")
    print("  per-category purity:", ", ".join(parts))
    return embeddings


def gate_4_fusion(labels, embeddings):
    """Gate 4: blend two concepts and print which other concepts are nearest to the blend."""
    print("\nGATE 4  fusion: nearest concepts to slerp(A, B, t), A and B excluded")
    index_of = {}                      # lower-case label -> its row in embeddings
    for index, label in enumerate(labels):
        index_of[label.lower()] = index

    for first, second in FUSION_PAIRS:
        if first not in index_of or second not in index_of:
            print(f"  (skipping {first}/{second}: not in vocabulary)")
            continue
        first_index = index_of[first]
        second_index = index_of[second]
        rows = []
        for fraction in FUSION_STEPS:
            blend = l2(slerp(embeddings[first_index], embeddings[second_index], fraction))
            # the rows are unit vectors, so this is the cosine similarity of every concept with the blend
            similarity = embeddings @ blend
            similarity[[first_index, second_index]] = -1      # A and B themselves must not win
            nearest = np.argsort(-similarity)[:FUSION_SHOWN]
            names = []
            for index in nearest:
                names.append(labels[index])
            rows.append(f"t={fraction}: " + ", ".join(names))
        pair_cosine = embeddings[first_index] @ embeddings[second_index]
        print(f"  {first} + {second}  (cos {pair_cosine:.2f})\n     " + "\n     ".join(rows))


def gate_5_layers(model, processor, labels, categories):
    """Gate 5: purity after every layer of CLIP's text model, for two ways of turning the
    token vectors of a text into one vector (the end-of-text token, or the mean)."""
    print("\nGATE 5  per-layer purity by pooling (layer 0 = token embeddings)")
    end_token, mean = clip_text_layers(model, processor, labels)
    print("  layer   eos    mean")
    for layer in range(end_token.shape[0]):
        end_token_centred, _ = centre(l2(end_token[layer]))
        mean_centred, _ = centre(l2(mean[layer]))
        print(f"  {layer:5d}  {purity(end_token_centred, categories):.3f}  {purity(mean_centred, categories):.3f}")


def main():
    """Load the concepts and CLIP, then run the three gates in order."""
    labels, categories, category_info = load_concepts()
    print(f"{len(labels)} concepts, {len(category_info)} categories, device={device()}\n")
    model, processor = load_clip()

    embeddings = gate_1_cluster_quality(model, processor, labels, categories, category_info)
    gate_4_fusion(labels, embeddings)
    gate_5_layers(model, processor, labels, categories)


if __name__ == "__main__":
    main()
