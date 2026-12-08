"""Runs the language model and records what happens inside it, for the NeuroScape LLM Lab.

A small language model (default: Qwen3-0.6B-Base) is run with PyTorch and Hugging Face
Transformers. For one or more sentences this file records:

  * the hidden state of every token before the first layer and after every layer
    (a hidden state is the list of numbers the model holds for one token at one layer)
  * the attention weights of every layer and head (how much a token looks at each
    earlier token)
  * a "logit lens" reading: the model's own read-out (final norm, then unembedding)
    applied to every layer, which gives a next-word guess per layer
  * cosine similarities between tokens in the original hidden dimension
  * how much every token's state changed from one layer to the next ("change")
  * 3D positions from ONE projection matrix shared by all layers and sentences

It can also repeat a run with ONE attention head switched off at one layer (an
"intervention"), and pack the changed run next to the original one.

Nothing here is simulated: every number written comes from a real run of the model
(a "forward pass").

Used by build_llm.py (recorded examples), check_llm.py (checks) and llm_server.py (live text).

Letters used in the shape comments:
  L layers, H attention heads, T tokens of one sentence, N tokens of all sentences together,
  D numbers in one hidden state, K guesses kept per token, V words in the vocabulary.
"""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass

import numpy as np
import torch

from common import device

DEFAULT_MODEL = "Qwen/Qwen3-0.6B-Base"
MAX_SENTENCES = 4
MAX_TOKENS = 24          # per sentence
TOPK = 5                 # logit-lens candidates kept per layer and position
RADIUS = 60.0            # display radius (90th percentile over all layers), world units
FROZEN_DEG = 1.0         # a state that turns less than this in a layer is called "still"
MIN_FIT_TOKENS = 4       # first tokens are only left out of the fits if this many others remain
TRACE_FORMAT = 2         # version number written into every trace file
ALIGNMENT = 8            # every block of a trace file starts at a multiple of 8 bytes
COSINE_SCALE = 32767     # cosines (-1..1) are stored as 16-bit whole numbers
ATTENTION_SCALE = 255    # attention weights (0..1) are stored as 8-bit whole numbers


@dataclass
class LLM:
    """A loaded language model and the sizes the rest of the code needs."""
    model_id: str        # name on the Hugging Face Hub
    tok: object          # the tokenizer: turns text into token ids and back
    model: object        # the model itself
    n_layers: int        # L
    n_heads: int         # H, attention heads per layer
    dim: int             # D, numbers in one hidden state


def load_llm(model_id: str = DEFAULT_MODEL) -> LLM:
    """Load the tokenizer and the model, and read the model's sizes from its config."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    # "eager" attention is required to get attention weights back; float32 keeps the
    # recorded activations free of half-precision rounding.
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float32, attn_implementation="eager"
    )
    model = model.eval().to(device())
    config = model.config
    return LLM(model_id, tokenizer, model, config.num_hidden_layers, config.num_attention_heads, config.hidden_size)


def decoder(llm: LLM):
    """The part of the model that holds the layers (its attribute name depends on the model family)."""
    if hasattr(llm.model, "model"):
        return llm.model.model
    return llm.model.transformer


def final_norm(llm: LLM):
    """The normalisation applied before the unembedding (model-specific attribute name)."""
    base = decoder(llm)
    if hasattr(base, "norm"):
        return base.norm
    return base.ln_f


def decoder_layers(llm: LLM):
    """The model's transformer blocks, in order."""
    base = decoder(llm)
    if hasattr(base, "layers"):
        return base.layers
    return base.h


def head_slice(llm: LLM, layer: int, head: int):
    """Where one attention head writes: (the block's output projection, the slice of its input
    that belongs to the head).

    The sizes are read from the loaded model, not assumed: in Qwen3-0.6B a head is 128 wide
    and the 16 heads together are 2,048 wide, twice the hidden size, before `o_proj` maps them
    back to 1,024. The projection has no bias, so the attention output is exactly the sum of
    the 16 heads' contributions and removing one head removes exactly its share.
    """
    if not 1 <= layer <= llm.n_layers:
        raise ValueError(f"layer must be 1..{llm.n_layers}")
    attention_block = decoder_layers(llm)[layer - 1].self_attn
    projection = attention_block.o_proj
    head_width = int(attention_block.head_dim)
    head_count = projection.in_features // head_width
    if projection.in_features != head_count * head_width:
        raise RuntimeError("the attention output is not a whole number of heads wide")
    if not 0 <= head < head_count:
        raise ValueError(f"head must be 0..{head_count - 1}")
    first_column = head * head_width
    return projection, slice(first_column, first_column + head_width)


def zero_columns(values: torch.Tensor, columns: slice) -> torch.Tensor:
    """A copy of `values` with the given columns (along the last axis) set to zero."""
    values = values.clone()
    values[..., columns] = 0
    return values


def switch_head_off(llm: LLM, layer: int, head: int):
    """Switch one attention head off for the next runs. Returns a handle; call its remove()
    to switch the head back on.

    A "pre-hook" is a function PyTorch calls just before a module runs; what it returns is
    used as the module's input. Ours sits on the attention block's output projection and
    sets the head's part of the input to zero, so the head writes nothing.
    """
    projection, head_columns = head_slice(llm, layer, head)

    def remove_head(_module, inputs):
        # the pre-hook: hand the projection its input with the head's columns set to zero
        return (zero_columns(inputs[0], head_columns),)

    return projection.register_forward_pre_hook(remove_head)


@torch.no_grad()
def next_token_probs(llm: LLM, ids: torch.Tensor, ablate: tuple[int, int] | None = None) -> torch.Tensor:
    """Only the model's final next-token distribution (used to scan many interventions quickly).
    ablate = (layer, head) switches that head off for this run."""
    hook = None
    if ablate is not None:
        layer, head = ablate
        hook = switch_head_off(llm, layer, head)
    try:
        logits = llm.model(input_ids=ids).logits
        return torch.softmax(logits[0, -1].float(), -1)
    finally:
        if hook is not None:
            hook.remove()


def forward_pass(llm: LLM, ids: torch.Tensor, ablate: tuple[int, int] | None):
    """Run the model once on the token ids. Returns (the model's output, the input of the final norm).

    Transformers returns hidden_states[-1] AFTER the final norm for this model family, which
    is not comparable with the other layers and would be normalised twice by the logit lens.
    A hook on the final norm captures its input, i.e. the true output of the last block.
    (A hook is a function PyTorch calls when a module runs.)
    """
    captured = {}

    def keep_norm_input(_module, inputs, _output):
        # the hook: remember what went into the final norm
        captured["pre"] = inputs[0].detach()

    hooks = [final_norm(llm).register_forward_hook(keep_norm_input)]
    if ablate is not None:
        layer, head = ablate
        hooks.append(switch_head_off(llm, layer, head))
    try:
        output = llm.model(input_ids=ids, output_hidden_states=True, output_attentions=True)
    finally:
        for hook in hooks:
            hook.remove()
    return output, captured["pre"]


def logit_lens(llm: LLM, hidden: torch.Tensor, ids: torch.Tensor):
    """Read a next-word guess off every layer.

    Logit lens: the model's own read-out (final norm, then unembedding) applied to every
    layer. At the last layer this reproduces the model's real output (asserted in check_llm.py).
    Returns (logits [L+1, T, V], top-K probabilities, their token ids, the probability each
    layer gives to the token that really follows).
    """
    logits = llm.model.lm_head(final_norm(llm)(hidden))
    probabilities = torch.softmax(logits.float(), dim=-1)
    top_probabilities, top_ids = probabilities.topk(TOPK, dim=-1)

    layer_states, token_count = hidden.shape[0], ids.shape[1]
    next_probability = torch.zeros(layer_states, token_count, device=hidden.device)
    if token_count > 1:
        # for every position but the last: pick the probability of the token that comes next
        following = ids[0, 1:].expand(layer_states, -1).unsqueeze(-1)
        next_probability[:, :-1] = probabilities[:, :-1].gather(-1, following).squeeze(-1)
    return logits, top_probabilities, top_ids, next_probability


@torch.no_grad()
def run_sentence(llm: LLM, text: str, ablate: tuple[int, int] | None = None) -> dict:
    """One forward pass. Returns numpy arrays for a single sentence of T tokens.

    ablate = (layer, head): switch that attention head off at that layer (layer 1..L, head
    0-based). Its attention pattern is still computed and returned, but what it writes into
    the residual stream is set to zero; every later layer then runs on the changed state.
    (The residual stream is the running state of a token that every layer adds to.)

    hidden   [L+1, T, D]  hidden[0] is the input embedding, hidden[l] the state after layer l
    attn     [L, H, T, T] attn[l, h, i, j] = how much position i attends to position j
    lens_p   [L+1, T, K]  logit-lens probabilities of the top-K next tokens
    lens_id  [L+1, T, K]  their token ids
    next_p   [L+1, T]     logit-lens probability of the token that actually follows (0 for the last)
    """
    encoded = llm.tok(text, return_tensors="pt", add_special_tokens=False)
    truncated = encoded["input_ids"].shape[1] > MAX_TOKENS
    ids = encoded["input_ids"][:, :MAX_TOKENS].to(device())
    if ids.shape[1] == 0:
        raise ValueError("empty sentence")

    output, last_block_output = forward_pass(llm, ids, ablate)
    hidden = torch.stack(output.hidden_states)[:, 0].clone()        # [L+1, T, D]
    hidden[-1] = last_block_output[0]                               # residual stream after the last block
    if output.attentions is None or output.attentions[0] is None:
        raise RuntimeError("the model returned no attention weights (needs attn_implementation='eager')")
    attention = torch.stack(output.attentions)[:, 0]                # [L, H, T, T]

    logits, top_probabilities, top_ids, next_probability = logit_lens(llm, hidden, ids)

    token_ids = ids[0].tolist()
    tokens = []
    for token_id in token_ids:
        tokens.append(llm.tok.decode([token_id]))
    return {
        "ids": ids[0].cpu().numpy(),
        "truncated": truncated,
        "kept_text": llm.tok.decode(token_ids),
        "tokens": tokens,
        "hidden": hidden.float().cpu().numpy(),
        "attn": attention.float().cpu().numpy(),
        "lens_p": top_probabilities.cpu().numpy(),
        "lens_id": top_ids.cpu().numpy(),
        "next_p": next_probability.cpu().numpy(),
        "model_logits": output.logits[0].float().cpu().numpy(),
        "reported_last": output.hidden_states[-1][0].float().cpu().numpy(),   # as returned (post-norm)
        "lens_last_logits": logits[-1].float().cpu().numpy(),
    }


def layer_means(hidden: np.ndarray, fit_mask: np.ndarray) -> np.ndarray:
    """The average state of every layer, over the tokens in fit_mask: [L+1, 1, D]."""
    return hidden[:, fit_mask].mean(1, keepdims=True)


def scale_to_radius(positions: np.ndarray, fit_mask: np.ndarray) -> np.ndarray:
    """Scale 3-D positions so that 90% of the fitted tokens lie within RADIUS of the origin."""
    distances = np.linalg.norm(positions[:, fit_mask], axis=-1)
    radius_90 = np.percentile(distances, 90)
    return (positions * (RADIUS / max(radius_90, 1e-8))).astype(np.float32)


def shared_projection(hidden: np.ndarray, fit_mask: np.ndarray):
    """Positions for every layer from ONE 3-D basis.

    hidden   [L+1, N, D] states of all N tokens (all sentences) at every layer
    fit_mask [N] bool    tokens used to fit the basis (first-position tokens are left out:
                         their norm is an extreme outlier and would otherwise define the axes)

    The basis (3 x D) is the top principal directions of the *layer-normalised* states of
    all layers stacked together: each layer has its own mean removed and is divided by its
    own RMS norm before the fit, so that every layer contributes equally and the axes are
    not simply "which layer is this". The same basis is then applied to every layer in two ways:

      centred  basis (h - mean_l) / rms_l    a rigid shift and uniform scale per layer; the axes
                                             never rotate between layers
      raw      basis (h - mean_all)          no per-layer adjustment at all: shows the real drift
                                             and growth of the residual stream

    Both are returned so the viewer can switch; all layers of a mode share one display scale.
    Returns (centred positions, raw positions, share of the variance each of the 3 axes explains).
    """
    dimension = hidden.shape[2]
    # Layer-normalise: remove each layer's mean, then divide by the layer's RMS length
    # (the square root of the average squared length of its states).
    centred = hidden - layer_means(hidden, fit_mask)
    squared_lengths = (centred[:, fit_mask] ** 2).sum(-1)                     # [L+1, fitted tokens]
    layer_rms = np.sqrt(squared_lengths.mean(1))[:, None, None] + 1e-8
    normalised = centred / layer_rms

    # PCA by SVD: the rows of `directions` are the directions in which the stacked states
    # differ most, strongest first. We keep three, one per screen axis.
    # (PCA through the Gram matrix would also work; SVD on (L+1)*N x D is small enough.)
    stacked = normalised[:, fit_mask].reshape(-1, dimension).astype(np.float64)
    _, strengths, directions = np.linalg.svd(stacked, full_matrices=False)
    basis = directions[:3]                                                    # [3, D]
    explained = (strengths[:3] ** 2) / (strengths ** 2).sum()

    overall_mean = hidden[:, fit_mask].mean((0, 1), keepdims=True)
    # float64, and Apple's Accelerate BLAS raises spurious floating-point warnings on matmul
    with np.errstate(all="ignore"):
        centred_positions = normalised.astype(np.float64) @ basis.T
        raw_positions = (hidden - overall_mean).astype(np.float64) @ basis.T
    assert np.isfinite(centred_positions).all() and np.isfinite(raw_positions).all()

    return (scale_to_radius(centred_positions, fit_mask), scale_to_radius(raw_positions, fit_mask),
            explained.astype(np.float32))


def cosine_table(states: np.ndarray) -> np.ndarray:
    """Cosine similarity of every pair of tokens at every layer: [layers, N, D] -> [layers, N, N].

    Maths: every state is scaled to length 1; the dot product of two unit vectors is the
    cosine of the angle between them (1 = same direction, 0 = unrelated). The einsum takes
    that dot product for every pair of tokens i, j within each layer l.
    """
    unit = states / (np.linalg.norm(states, axis=-1, keepdims=True) + 1e-8)
    return np.einsum("lid,ljd->lij", unit, unit)


def cosine_matrices(hidden: np.ndarray, fit_mask: np.ndarray):
    """Token-to-token cosine similarity at every layer, in the full hidden dimension.

    raw      cosine of the hidden states as they are
    centred  cosine after removing the layer's mean state (hidden states share a large common
             component, so raw cosines are all high; the centred version shows the differences)
    """
    raw = cosine_table(hidden)
    centred = cosine_table(hidden - layer_means(hidden, fit_mask))
    return raw, centred


def change_matrix(hidden: np.ndarray) -> np.ndarray:
    """How much every token's state changed from the layer below, in the full hidden dimension.

    hidden [L+1, N, D]  ->  change [L, N], change[l - 1, i] = 1 - cosine(state[l, i], state[l - 1, i])

    0 means the direction did not move at all, 1 means the new state is at right angles to the
    old one. It measures the change of direction only; growth in length is in `norms`.
    """
    states = hidden.astype(np.float64)
    unit = states / (np.linalg.norm(states, axis=-1, keepdims=True) + 1e-12)
    with np.errstate(all="ignore"):
        # dot product of each unit state with the unit state one layer below = their cosine
        cosine = (unit[1:] * unit[:-1]).sum(-1)
    return (1.0 - cosine).astype(np.float32)


def change_degrees(change: np.ndarray) -> np.ndarray:
    """The same quantity as an angle: arccos(1 - change), in degrees."""
    cosine = np.clip(1.0 - change.astype(np.float64), -1.0, 1.0)
    return np.degrees(np.arccos(cosine))


def longest_still_run(still: np.ndarray):
    """The longest unbroken run of True values in `still` (one value per layer).
    Returns (index of its first value, index of its last value), or None if nothing is True."""
    best = None
    run_start = None
    # one extra False at the end closes a run that reaches the last layer
    for index, is_still in enumerate(list(still) + [False]):
        if is_still and run_start is None:
            run_start = index
        if not is_still and run_start is not None:
            if best is None or index - run_start > best[1] - best[0] + 1:
                best = (run_start, index - 1)
            run_start = None
    return best


def change_summary(change: np.ndarray, first: np.ndarray) -> dict:
    """The one scale the viewer uses for `change`, and what the first token does.
    `first` [N] marks the first token of every sentence.

    Measured on the recorded examples (see check_llm.py): from layer 0 to layer 1 every token
    turns by roughly 80 to 90 degrees; after that a typical step is about 20 degrees and the
    largest about 50. Shown as an angle, both ranges are readable on ONE linear scale with no
    clipping, so the scale is simply 0 to the largest angle in the trace (rounded up).

    The first token of a sentence is a known outlier: its length explodes after a few layers
    and it then stops turning almost completely. It is recorded as it is, but it is left out
    when the scale is chosen, and the layers where it is still are reported so the viewer can
    say so.
    """
    degrees = change_degrees(change)                                          # [L, N]
    has_first = bool(first.any())
    has_others = bool((~first).any())

    # the angles of every token that is not a first token (all tokens if there are no others)
    if has_others:
        others = degrees[:, ~first]
    else:
        others = degrees

    # layers on which every first token turns by less than FROZEN_DEG
    if has_first:
        still = degrees[:, first].max(1) < FROZEN_DEG
    else:
        still = np.zeros(len(degrees), bool)
    still_run = longest_still_run(still)
    if still_run is None:
        first_still = None
    else:
        first_still = [int(still_run[0]) + 1, int(still_run[1]) + 1]

    if len(others) > 1:
        later_max = round(float(others[1:].max()), 1)
    else:
        later_max = 0.0

    return {
        "scaleDeg": float(np.ceil(others.max())),
        "medianDeg": round(float(np.median(others)), 1),
        "floor1Deg": [round(float(others[0].min()), 1), round(float(others[0].max()), 1)],
        "laterMaxDeg": later_max,
        "scaleExcludesFirst": has_first and has_others,
        # layers (1-based, inclusive) where every first token turns by less than FROZEN_DEG
        "firstStill": first_still,
        "stillDeg": FROZEN_DEG,
    }


def answer_floor(top_ids: np.ndarray) -> int:
    """The floor where the answer appears: the first layer from which the top next-word guess
    is the model's final one on every layer up to the top. `top_ids` is that guess per layer,
    [L+1]. The top layer always qualifies, so there is always such a floor."""
    top_ids = np.asarray(top_ids)
    final_guess = top_ids[-1]
    floor = len(top_ids) - 1
    # walk down from the top for as long as the guess one floor below is still the final one
    while floor > 0 and top_ids[floor - 1] == final_guess:
        floor -= 1
    return floor


def top_guess(llm: LLM, run: dict) -> dict:
    """The model's real next word after a sentence (top layer, last token) and its probability."""
    token_id = int(run["lens_id"][-1, -1, 0])
    return {"text": llm.tok.decode([token_id]), "p": float(run["lens_p"][-1, -1, 0])}


def intervene(llm: LLM, sentence: str, layer: int, head: int, title: str = "") -> bytes:
    """Switch one attention head off and pack the result next to the untouched run.

    The trace holds the SAME sentence twice: first the run with the head removed, then the
    original. The viewer draws the first as the tower and the second as its faint ghost, and
    because both are in one trace the stored cosines compare them token by token, layer by layer.
    """
    sentence = sentence.strip()
    if not sentence:
        raise ValueError("give a sentence")
    head_slice(llm, layer, head)                                             # validates layer and head
    original_run = run_sentence(llm, sentence)
    changed_run = run_sentence(llm, sentence, ablate=(layer, head))

    original_answer_id = int(original_run["lens_id"][-1, -1, 0])
    changed_probabilities = torch.softmax(torch.tensor(changed_run["model_logits"][-1]), -1)
    info = {
        "kind": "zero-head", "layer": int(layer), "head": int(head),
        "before": top_guess(llm, original_run),
        "after": top_guess(llm, changed_run),
        # what became of the original answer: its probability once the head is gone
        "beforeNow": float(changed_probabilities[original_answer_id]),
    }
    return trace(llm, [sentence, sentence], title=title, runs=[changed_run, original_run], intervention=info)


def clean_sentences(sentences: list[str]) -> list[str]:
    """Strip the sentences, drop empty ones and keep at most MAX_SENTENCES."""
    cleaned = []
    for sentence in sentences:
        if sentence.strip():
            cleaned.append(sentence.strip())
    return cleaned[:MAX_SENTENCES]


def join_runs(runs: list[dict], key: str) -> np.ndarray:
    """Put one array of every run side by side along the token axis: [..., T, ...] -> [..., N, ...]."""
    parts = []
    for run in runs:
        parts.append(run[key])
    return np.concatenate(parts, axis=1)


def lens_vocabulary(llm: LLM, lens_ids: np.ndarray):
    """The words the logit lens needs, sent once.

    The trace does not store the model's token ids for the guesses. It stores a short list of
    the words that occur (`vocab`) and, for every guess, its place in that list.
    Returns (vocab, the guesses as places in vocab).
    """
    vocab_ids = np.unique(lens_ids)                    # every id that occurs, sorted, once each
    vocab = []
    for token_id in vocab_ids:
        vocab.append(llm.tok.decode([int(token_id)]))
    # vocab_ids is sorted, so searchsorted gives the place of every id in it
    places = np.searchsorted(vocab_ids, lens_ids).astype(np.uint16)
    return vocab, places


def sentence_starts(runs: list[dict]) -> np.ndarray:
    """Where every sentence begins when all tokens are put in one row, plus the total at the
    end: for sentences of 6 and 7 tokens this is [0, 6, 13]."""
    lengths = []
    for run in runs:
        lengths.append(len(run["ids"]))
    return np.cumsum([0] + lengths)


def first_token_mask(starts: np.ndarray, token_count: int) -> np.ndarray:
    """One True or False per token: True for the first token of every sentence."""
    first = np.zeros(token_count, bool)
    first[starts[:-1]] = True
    return first


def tokens_for_fit(first: np.ndarray) -> np.ndarray:
    """The tokens that the axes and the layer means are fitted on: every token that is not
    a first token (see shared_projection), unless fewer than MIN_FIT_TOKENS would be left;
    then all tokens are used."""
    if (~first).sum() >= MIN_FIT_TOKENS:
        return ~first
    return np.ones(len(first), bool)


def sentence_entries(llm: LLM, sentences: list[str], runs: list[dict], starts: np.ndarray) -> list[dict]:
    """The description of every sentence that goes into the trace's JSON header."""
    entries = []
    # there is one run per sentence
    for index, run in enumerate(runs[:len(sentences)]):
        token_ids = []
        for token_id in run["ids"]:
            token_ids.append(int(token_id))
        # the model's real next word (top layer), and the floor from which the guess read
        # off the last token is that word and stays that word
        guess = top_guess(llm, run)
        answer = {"floor": int(answer_floor(run["lens_id"][:, -1, 0])), "text": guess["text"], "p": guess["p"]}
        entries.append({
            # the text the model actually saw (long sentences are cut to MAX_TOKENS tokens)
            "text": run["kept_text"], "truncated": bool(run["truncated"]),
            "start": int(starts[index]), "tokens": run["tokens"], "ids": token_ids,
            "answer": answer,
        })
    return entries


def trace_arrays(runs: list[dict], hidden: np.ndarray, fit_mask: np.ndarray, change: np.ndarray, lens_places: np.ndarray):
    """The number arrays of a trace file, by name. Also returns how much of the variance
    the three axes of the 3-D positions explain.

    To keep the file small, cosines are stored as 16-bit whole numbers (cosine x 32767) and
    attention weights as 8-bit whole numbers (weight x 255).
    """
    centred_positions, raw_positions, explained = shared_projection(hidden, fit_mask)
    raw_cosine, centred_cosine = cosine_matrices(hidden, fit_mask)
    arrays = {
        "posCentred": centred_positions, "posRaw": raw_positions,
        "norms": np.linalg.norm(hidden, axis=-1).astype(np.float32),         # length of every state, [L+1, N]
        "change": change,                                                    # [L, N]
        "cosRaw": np.round(raw_cosine * COSINE_SCALE).astype(np.int16),
        "cosCentred": np.round(centred_cosine * COSINE_SCALE).astype(np.int16),
        "lensP": join_runs(runs, "lens_p").astype(np.float32),
        "lensId": lens_places,                                               # [L+1, N, K]
        "nextP": join_runs(runs, "next_p").astype(np.float32),
    }
    for index, run in enumerate(runs):
        arrays[f"attn{index}"] = np.round(run["attn"] * ATTENTION_SCALE).astype(np.uint8)   # [L, H, T, T]
    return arrays, explained


def trace(llm: LLM, sentences: list[str], title: str = "", note: str = "", focus: str | None = None,
          story: list[dict] | None = None, compare: bool = False,
          runs: list[dict] | None = None, intervention: dict | None = None, question: str = "") -> bytes:
    """Run the sentences and pack everything the viewer needs into one binary container.
    `runs` may hold forward passes that were already made (one per sentence)."""
    sentences = clean_sentences(sentences)
    if not sentences:
        raise ValueError("give at least one sentence")
    if runs is None:
        runs = []
        for sentence in sentences:
            runs.append(run_sentence(llm, sentence))

    # All sentences side by side: tokens 0 .. N-1.
    hidden = join_runs(runs, "hidden")                                       # [L+1, N, D]
    token_count = hidden.shape[1]
    starts = sentence_starts(runs)
    first = first_token_mask(starts, token_count)
    fit_mask = tokens_for_fit(first)

    change = change_matrix(hidden)                                           # [L, N]
    vocab, lens_places = lens_vocabulary(llm, join_runs(runs, "lens_id"))
    arrays, explained = trace_arrays(runs, hidden, fit_mask, change, lens_places)
    explained_rounded = []
    for share in explained:
        explained_rounded.append(round(float(share), 4))

    meta = {
        "format": TRACE_FORMAT, "model": llm.model_id, "nLayers": llm.n_layers, "nHeads": llm.n_heads,
        "dim": llm.dim, "topK": TOPK, "radius": RADIUS, "count": int(token_count),
        "title": title, "note": note, "focus": focus,
        # one line shown above the tower, e.g. "What word comes next?" ("" = none)
        "question": question,
        "change": change_summary(change, first),
        # a short guided reading of the example: [{layer, sentence, pos, text, head?}]
        "story": story or [], "storyCompare": bool(compare),
        # set when sentence 0 is sentence 1 re-run with one attention head switched off
        "intervention": intervention,
        "explained": explained_rounded,
        "fitExcludesFirst": bool(first.any() and (~fit_mask).any()),
        "sentences": sentence_entries(llm, sentences, runs, starts),
        "vocab": vocab,
    }
    return pack(meta, arrays)


def padding(length: int) -> bytes:
    """The zero bytes that bring `length` up to the next multiple of ALIGNMENT."""
    return b"\0" * ((-length) % ALIGNMENT)


def pack(meta: dict, arrays: dict[str, np.ndarray]) -> bytes:
    """Container: uint32 json length, json (utf-8), zero padding to 8 bytes, then raw arrays.
    meta['arrays'][name] = {dtype, shape, offset} with offsets relative to the start of the data
    section and aligned to 8 bytes, so the browser can view them as typed arrays in place."""
    blocks = []
    table = {}
    offset = 0
    for name, array in arrays.items():
        array = np.ascontiguousarray(array)
        raw = array.tobytes()
        table[name] = {"dtype": array.dtype.name, "shape": list(array.shape), "offset": offset}
        block = raw + padding(len(raw))
        blocks.append(block)
        offset += len(block)

    meta = dict(meta)
    meta["arrays"] = table
    json_bytes = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    header = struct.pack("<I", len(json_bytes)) + json_bytes      # "<I": 4 bytes, little-endian whole number
    header += padding(len(header))
    return header + b"".join(blocks)


def unpack(blob: bytes) -> tuple[dict, dict[str, np.ndarray]]:
    """Read a container written by pack(). Used by the checks to test what the viewer will load."""
    (json_length,) = struct.unpack_from("<I", blob, 0)
    meta = json.loads(blob[4:4 + json_length].decode("utf-8"))
    data_start = 4 + json_length
    data_start += (-data_start) % ALIGNMENT
    arrays = {}
    for name, entry in meta["arrays"].items():
        shape = entry["shape"]
        if shape:
            count = int(np.prod(shape))
        else:
            count = 1
        values = np.frombuffer(blob, dtype=entry["dtype"], count=count, offset=data_start + entry["offset"])
        arrays[name] = values.reshape(shape)
    return meta, arrays
