# Day-1 gates: what was measured and what was decided

These checks were run before building on CLIP. Numbers come from `spike.py`, `build.py`, `tools/parity.html` and a headless-Chrome run on an Apple M4 Max; re-run them to reproduce.

## Gate 1: are CLIP's text clusters clean enough?

10-nearest-neighbour category purity over the 2,200 concepts in the vocabulary at the time (chance is 0.062). The final 2,225-concept vocabulary scores 0.607 with the chosen recipe.

| Embedding | Raw | Mean-centred |
|---|---|---|
| CLIP, label only `{}` | 0.476 | 0.588 |
| CLIP, `a photo of {}` | 0.506 | 0.592 |
| CLIP, 3-template ensemble | 0.498 | **0.611** |
| MiniLM (`all-MiniLM-L6-v2`), text-only baseline | 0.591 | 0.601 |

**Decision:** keep CLIP. With the template ensemble and mean-centring it matches a dedicated sentence model, and it also gives us images. The ensemble `["{}", "a photo of {}", "the concept of {}"]` is stored in `universe.json` and used identically in the browser. The MiniLM fallback in the plan was not needed.

Weakest categories: Abstract Ideas (0.45), Science (0.46), Mythology (0.50). Strongest: Animals (0.84), Food (0.80).

## Gate 2: the modality gap

Measured on the final set of 612 images (also recorded in `data/universe.json` under `stats`).

| | Raw CLIP | After per-modality centring |
|---|---|---|
| Mean image-to-text cosine | 0.20 | 0.00 |
| An image's nearest text concept is its own query term (top-1) | 74% | **78%** |
| ... within the top 5 | 95.9% | **96.2%** |
| Share of an image's 10 nearest neighbours that are text | 0% | 7% |

Raw CLIP puts text and images on two separate islands: not a single image had a text neighbour. Centring each modality puts the two on a comparable footing and improves retrieval a little, but images still prefer other images.

**Decisions:**
1. Store centred vectors and ship the two means (`means.f32`) so live queries can be moved into the same space.
2. Fit layouts on text only and project images into them (PCA: same matrix; UMAP: its out-of-sample `transform`), so pictures land inside the word clusters they depict.
3. Rank text and image neighbours separately everywhere in the app (`Universe.nearest`), because the two similarity scales are not comparable. Images below 0.2 are not shown as matches at all.

## Gate 3: does the browser produce the same vectors as the pipeline?

Cosine between browser vectors (transformers.js 4.3.2, ONNX Runtime Web, WASM) and PyTorch vectors.

| Weights | Download (text / vision) | Text parity, mean (min) | Image parity, mean (min) | One query |
|---|---|---|---|---|
| 8-bit `q8` | 64 MB / 89 MB | 0.931 (0.821) | 0.939 (0.890) | 34 ms |
| half precision `fp16` | 127 MB / 176 MB | **1.000 (1.000)** | **0.988 (0.975)** | 31 ms |
| full `fp32` | 254 MB / 352 MB | 1.000 (1.000) | not run | 30 ms |

The same 8-bit file scores 0.997 under ONNX Runtime for Node, so the loss is specific to the browser runtime. The plan assumed the 8-bit weights; they fail the gate (pass mark: mean ≥ 0.97).

**Decision:** the app uses `fp16`. It costs a larger one-time download but a phrase typed in the browser lands exactly where the pipeline would have put it. `?lite` in the URL switches to the 8-bit weights for slow connections. The remaining image difference comes from image resizing, not the weights.

## Gate 4: is fusion interesting?

Nearest concepts to `slerp(A, B, t)` with A and B excluded (centred ensemble vectors):

| Pair | t = 0.25 | t = 0.5 | t = 0.75 |
|---|---|---|---|
| doctor + robot | surgeon, scientist, professor | humanoid robot, surgeon, scientist, artificial intelligence, cyborg | humanoid robot, artificial intelligence, chatbot |
| dog + wolf | puppy, fox, cat | puppy, fox, coyote, werewolf | coyote, fox, werewolf |
| wizard + scientist | witch, warlock, sorcerer | physicist, professor, sorcerer | biologist, physicist, chemist |
| ocean + galaxy | sea, oceanography, coast | sea, Milky Way, infinity of space | Milky Way, nebula, night sky |
| castle + skyscraper | fortress, cathedral, city hall | fortress, city hall, apartment building | apartment building, lighthouse, office building |

**Decision:** fusion stays as the signature feature, with the rule that the two endpoints are excluded from retrieval and placement. Without that rule the answer is always "A and B". Some pairs are dominated by spelling rather than meaning (`brain + computer` returns "computer virus", "computer mouse"), which the app shows honestly rather than hiding.

## Gate 5: which token to follow through the layers?

Category purity of the text encoder's hidden state after each layer (0 = token embeddings):

| Layer | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| End-of-text token | 0.08 | 0.20 | 0.31 | 0.41 | 0.56 | 0.58 | 0.56 | 0.57 | 0.58 | 0.65 | 0.63 | 0.64 | 0.58 |
| Mean of content tokens | 0.42 | 0.55 | 0.58 | 0.61 | 0.66 | 0.67 | 0.66 | 0.66 | 0.64 | 0.65 | 0.63 | 0.56 | 0.49 |

**Decision:** the Layers view follows the end-of-text token. It is the token CLIP actually reads out, and it shows a clear story: at layer 0 it knows only the phrase length, and structure builds up to layer 9. Mean pooling starts already clustered (word identity is in the embeddings) and gets worse towards the end, which is a less faithful picture of what the model uses.

## LLM Lab: what was measured before building the viewer

From `check_llm.py` on Qwen3-0.6B-Base (28 layers, 16 heads, hidden size 1,024).

- **The local Qwen 3.8 27B could not be used.** Ollama holds it as `nvfp4`-quantised MLX tensors (18 GB), which PyTorch cannot load; its bf16 weights are about 54 GB against 48 GB of memory; and 48 of its 64 layers are `linear_attn` (no attention weights). The installed Transformers also does not know the newer `qwen3_5` architecture of the small models in that family, so the lab uses the standard-transformer Qwen3-0.6B-Base.
- **`hidden_states[-1]` is post-norm** in Transformers for this model. Used as is, the last layer would not be comparable with the others and the logit lens would normalise it twice. A hook on the final norm captures its input instead; with that, the lens at the last layer matches the model's logits to 4e-5.
- **The first position is an outlier in layers 3 to 27.** There its norm is about 6,500 to 7,000, against about 15 (layer 3) to 590 (layer 27) for other positions: 450 times larger at layer 3, 11 times at layer 27. At layers 0 to 2 and at the last layer it is ordinary. It is excluded from the fit of the projection and from the layer mean, still projected, and drawn at the edge when off-scale.
- **Raw cosines are informative**, so they are the default: mean off-diagonal cosine goes from 0.09 at layer 0 to 0.73 at layer 28. A mean-removed version is offered as a labelled switch.
- **The shared 3-D basis explains 24 to 54%** of the layer-normalised variance, depending on the example. The lab prints the figure.
- **Example behaviours** (all in the recorded traces): money "bank" vs money "bank" never falls below cosine 0.87 (minimum 0.878 at layer 9), river "bank" vs money "bank" drops to 0.53 at layer 9 and ends at 0.80 to 0.83; "Tokyo" becomes the top guess at layer 24, "Paris" at 21 to 24; "it" is identical (cosine 1.00) in two sentences that differ only later; layer 4 head 11 gives 0.71 attention to the token after the previous occurrence in a repeated list; "The dog near the trees" predicts "is" and "The dogs near the tree" predicts "are".

## Other things the measurements showed

- **PCA is a poor map of this space.** Three principal components explain 8.6% of the variance; only 7% of true neighbours survive in the PCA layout against 29% for UMAP. That contrast is what the Honesty view is for.
- **CLIP reads spelling.** A lens from "desert" surfaces "dessert"; "courage" surfaces "cottage" and "haute couture"; "dog" is close to "hot dog". These are properties of the model, not bugs in the app.
