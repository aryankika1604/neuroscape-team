"""Invariants the LLM Lab relies on, asserted against real forward passes, plus the
measurements that decided the viewer's defaults. Exits non-zero if an invariant fails.

Run:  uv run python check_llm.py [--model Qwen/Qwen3-0.6B-Base]

main() at the bottom is the list of sections. Each section is one function that prints a
heading and then one "ok" or "FAIL" line per check.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import torch

from llm_trace import (DEFAULT_MODEL, FROZEN_DEG, answer_floor, change_degrees, change_matrix, change_summary, cosine_matrices,
                       final_norm, head_slice, intervene, load_llm, run_sentence, shared_projection, trace, unpack)

LLM_DATA = pathlib.Path(__file__).resolve().parent.parent / "data" / "llm"

RIVER_SENTENCE = "The fisherman sat on the river bank"
MONEY_SENTENCE = "She deposited the money in the bank"
CAPITAL_SENTENCE = "The capital of Japan is"
PATTERN_SENTENCE = "red blue green yellow red blue green yellow red blue"
MAX_TRACE_BYTES = 2_000_000    # a trace file must stay below 2 MB
COSINE_SCALE = 32767           # cosines are stored in the trace file as cosine x 32767

# Messages of the checks that failed. Filled by check(), read at the end of main().
errors: list[str] = []


def check(cond: bool, msg: str):
    """Print one check as ok or FAIL, and remember it if it failed."""
    if cond:
        print("  ok    " + msg)
    else:
        print("  FAIL  " + msg)
        errors.append(msg)


def cosine(state_a: np.ndarray, state_b: np.ndarray) -> float:
    """Cosine similarity of two states: the dot product divided by both lengths.
    1 means they point the same way, 0 means they are unrelated."""
    return float(state_a @ state_b / (np.linalg.norm(state_a) * np.linalg.norm(state_b)))


def position_of_last_word(run: dict) -> int:
    """The first position in the sentence that holds the same token as its last position."""
    return list(run["ids"]).index(run["ids"][-1])


def check_example_list(river_run: dict, money_run: dict):
    """The list of recorded examples the page reads (data/llm/index.json): which two get a
    button, and that the "two rows" example is the river sentence and one money sentence.
    `river_run` and `money_run` are the fresh runs of those two sentences."""
    print("the recorded examples (tower: two buttons, the rest under More)")
    examples = json.loads((LLM_DATA / "index.json").read_text())["examples"]
    with_button = []
    files_missing = []
    for example in examples:
        if example["button"]:
            with_button.append(example["id"])
        if not (LLM_DATA / f"{example['id']}.nst").exists():
            files_missing.append(example["id"])
    check(with_button == ["capital", "bank"] and examples[0]["id"] == "capital",
          f"two examples have a button, and the page opens on the first: {with_button}")
    check(len(examples) == 6 and not files_missing, f"all {len(examples)} examples still have their trace file")

    two_row_examples = []
    for example in examples:
        if example["twoRows"]:
            two_row_examples.append(example)
    check(len(two_row_examples) == 1 and two_row_examples[0]["id"] == "bank", "only the bank example is shown as two rows")
    bank = two_row_examples[0]
    meta, _ = unpack((LLM_DATA / "bank.nst").read_bytes())
    stored_texts = [sentence["text"] for sentence in meta["sentences"][:2]]
    check(stored_texts == [bank["sentences"][0], bank["sentences"][1]] and "river" in stored_texts[0] and "money" in stored_texts[1],
          f"its two rows are the river sentence and one money sentence: {stored_texts}")
    check(len(meta["sentences"]) == 3, "the trace file itself still holds all three sentences (old links and the Space view use them)")
    # both rows end in the same token, so there is a pair of words for the meter
    check(int(river_run["ids"][-1]) == int(money_run["ids"][-1]),
          f"both rows end in the same token ({river_run['tokens'][-1]!r}), so the meter has a pair to compare")


def check_hidden_states(llm, river: dict):
    """The recorded states have the right shape, start at the input embedding, and the
    last one is the state BEFORE the model's final normalisation."""
    print("hidden states")
    n_layers, dim = llm.n_layers, llm.dim
    n_tokens = len(river["ids"])
    check(river["hidden"].shape == (n_layers + 1, n_tokens, dim), f"L+1 = {n_layers + 1} states of shape [T, D]")
    with torch.no_grad():
        ids = torch.tensor(river["ids"], device=llm.model.device)
        embedding = llm.model.get_input_embeddings()(ids).float().cpu().numpy()
    check(np.allclose(river["hidden"][0], embedding, atol=1e-5), "state 0 is exactly the input embedding lookup")

    # Apply the final norm to the stored last state. If Transformers reported a post-norm
    # state, the result must equal what Transformers reported.
    with torch.no_grad():
        last_state = torch.tensor(river["hidden"][-1], device=llm.model.device)
        renormalised = final_norm(llm)(last_state).float().cpu().numpy()
    post = np.allclose(river["reported_last"], renormalised, atol=1e-3)
    same = np.allclose(river["reported_last"], river["hidden"][-1], atol=1e-3)
    if post and not same:
        reported_kind = "post-norm"
    elif same:
        reported_kind = "pre-norm"
    else:
        reported_kind = "neither?"
    print(f"        Transformers' hidden_states[-1] is {reported_kind}"
          " (the trace stores the pre-norm state for every layer)")
    check(post or same, "the stored last state is the input of the final norm")


def check_attention(llm, attention: np.ndarray, n_tokens: int):
    """Attention weights: right shape, every row is a distribution, no looking ahead."""
    print("attention")
    n_layers, n_heads = llm.n_layers, llm.n_heads
    check(attention.shape == (n_layers, n_heads, n_tokens, n_tokens), f"[L, H, T, T] = {attention.shape}")
    check(np.allclose(attention.sum(-1), 1, atol=1e-4), "every attention row sums to 1")
    # np.triu(..., 1) keeps only the entries above the diagonal: a token looking at a later one
    check(np.abs(np.triu(attention, 1)).max() < 1e-6, "causal: nothing attends to a later position")


def check_logit_lens(river: dict):
    """The guess read off the last layer must be the model's real output."""
    print("logit lens")
    largest_gap = np.abs(river["lens_last_logits"] - river["model_logits"]).max()
    check(np.allclose(river["lens_last_logits"], river["model_logits"], atol=2e-2),
          f"lens at the last layer equals the model's logits (max diff {largest_gap:.2e})")
    check((river["lens_id"][-1, :, 0] == river["model_logits"].argmax(-1)).all(), "last-layer top-1 equals the model's argmax at every position")
    kept_sums = river["lens_p"].sum(-1)          # sum of the K kept probabilities, per layer and token
    # (the first part compares the largest sum with itself: it only fails if that sum is not a number)
    check(np.allclose(kept_sums.max(), kept_sums.max()) and (river["lens_p"] >= 0).all() and (kept_sums <= 1 + 1e-4).all(),
          "top-k probabilities are valid")


def check_causality(llm, river: dict, money: dict, river_bank: int, money_bank: int):
    """A token's state depends only on itself and the tokens before it."""
    print("causality")
    n_layers = llm.n_layers
    same_token = river["ids"][-1] == money["ids"][-1]
    check(bool(same_token), f"'{river['tokens'][-1]}' is the same token id in both sentences")
    check(cosine(river["hidden"][0, river_bank], money["hidden"][0, money_bank]) > 0.999999, "same token id: identical state at layer 0 (no context yet)")
    check(cosine(river["hidden"][n_layers, river_bank], money["hidden"][n_layers, money_bank]) < 0.99, "... and a different state by the last layer")
    # two sentences that only differ in their last word
    big = run_sentence(llm, "The trophy did not fit in the suitcase because it was too big")
    small = run_sentence(llm, "The trophy did not fit in the suitcase because it was too small")
    last = len(big["ids"]) - 1
    check((big["ids"][:last] == small["ids"][:last]).all() and np.allclose(big["hidden"][:, :last], small["hidden"][:, :last], atol=1e-4),
          "identical prefixes give identical states at every layer (the model cannot see ahead)")


def check_change(llm, river: dict) -> np.ndarray:
    """How much every state turns from one layer to the next, and the scale the viewer
    draws it with. Returns the change array, [L, T], for the trace file check."""
    print("change between layers (tower: glow and column thickness)")
    n_layers, n_tokens = llm.n_layers, len(river["ids"])
    change = change_matrix(river["hidden"])
    check(change.shape == (n_layers, n_tokens), f"one value per layer 1..{n_layers} and token: {change.shape}")
    with torch.no_grad():                                   # the same quantity computed independently in torch, in float64
        states = torch.tensor(river["hidden"], dtype=torch.float64)
        reference = 1 - torch.nn.functional.cosine_similarity(states[1:], states[:-1], dim=-1)
    check(np.allclose(change, reference.numpy(), atol=1e-5), "change = 1 - cosine(state[l], state[l-1]) in the full hidden dimension")
    check(bool((change > -1e-6).all() and (change < 2 + 1e-6).all()), "every value lies in [0, 2]")

    # The same as angles. degrees[layer - 1, token]; column 0 is the first token.
    degrees = change_degrees(change)
    first_mask = np.zeros(n_tokens, bool)
    first_mask[0] = True
    summary = change_summary(change, first_mask)
    check(summary["scaleDeg"] == float(np.ceil(degrees[:, 1:].max())) and summary["scaleExcludesFirst"],
          f"the scale is the largest angle among non-first tokens, rounded up: {summary['scaleDeg']:.0f} degrees")
    check(bool((degrees[:, 1:] <= summary["scaleDeg"]).all()), "no non-first token is clipped by the scale")
    check(degrees[0, 1:].min() > degrees[1:, 1:].max(),
          f"layer 1 is the largest step for every non-first token ({degrees[0, 1:].min():.0f}-{degrees[0, 1:].max():.0f} degrees; later at most {degrees[1:, 1:].max():.0f})")
    later_max = float(degrees[1:, 1:].max())
    check(summary["laterMaxDeg"] == round(later_max, 1),
          f"the scale the viewer draws with is the largest angle on layers 2..{n_layers} among non-first tokens: {later_max:.1f} degrees")
    check(bool((degrees[0] > summary["laterMaxDeg"]).all()),
          "on layer 1 every token turns more than that, so floor 1 is drawn at full")

    still = summary["firstStill"]          # [first layer, last layer] where the first token stays still, or None
    if still is None:
        check(False, "the first token has a still range")
    else:
        stays_still = bool((degrees[still[0] - 1:still[1], 0] < FROZEN_DEG).all())
        check(still[0] <= 4 and still[1] >= 26 and stays_still,
              f"the first token turns less than {FROZEN_DEG:g} degree per layer on layers {still[0]}..{still[1]}")
    return change


def check_mean_attention(llm, attention: np.ndarray, n_tokens: int):
    """The tower draws attention averaged over the heads of a layer."""
    print("attention averaged over heads (tower: arcs)")
    n_layers = llm.n_layers
    mean = attention.mean(1)                                # [L, T, T]
    check(np.allclose(mean.sum(-1), 1, atol=1e-4), "the mean over heads is still a distribution: every row sums to 1")
    stored = np.round(attention * 255).astype(np.uint8).astype(np.float64) / 255   # what the trace file keeps
    check(np.abs(stored.mean(1) - mean).max() < 0.5 / 255 + 1e-9, "8-bit storage moves a head-average by less than 0.002")
    to_first = mean[3:, -1, 0]
    print(f"        share of the last token's averaged attention that goes to the FIRST token, layers 4..{n_layers}: "
          f"{to_first.min():.2f} to {to_first.max():.2f} (median {np.median(to_first):.2f})")

    # The tower lights a tile by its share divided by the strongest share among the words
    # other than the first. That division needs a strongest share above zero.
    weakest_scale = 1.0
    for layer in range(n_layers):
        for position in range(1, n_tokens):
            strongest = float(mean[layer, position, 1:position + 1].max())
            weakest_scale = min(weakest_scale, strongest)
    check(weakest_scale > 0, f"for every word after the first, on every layer, some word other than the first gets attention (smallest such share {weakest_scale:.3f})")
    first_leads = int((mean[:, -1, 0] > mean[:, -1, 1:].max(-1)).sum())
    print(f"        the first word gets the largest share of the last word's attention on {first_leads} of {n_layers} layers: "
          "that is why it gets a note and is not lit")


def check_trace_file(llm, change: np.ndarray, n_tokens: int):
    """Pack the river and the money sentence into one trace and read it back.
    Returns (meta, arrays) of that trace for the sections below."""
    print("trace file")
    n_layers = llm.n_layers
    blob = trace(llm, [RIVER_SENTENCE, MONEY_SENTENCE])
    meta, arrays = unpack(blob)
    check(meta["format"] == 2 and arrays["change"].shape == (n_layers, meta["count"]), "format 2 with a [L, N] change array")
    check(np.allclose(arrays["change"][:, :n_tokens], change, atol=1e-6), "the stored change equals the one checked above")
    check(len(blob) < MAX_TRACE_BYTES, f"the file is {len(blob) / 1e3:.0f} kB (limit 2 MB)")
    return meta, arrays


def check_alike_meter(llm, river: dict, money: dict, river_bank: int, money_bank: int, meta: dict, arrays: dict):
    """The meter between two rows prints the cosine similarity stored in the trace file."""
    print("how alike the same word is in two sentences (tower: the meter between two rows)")
    n_layers, n_tokens = llm.n_layers, len(river["ids"])
    # The meter prints the cosine similarity that is stored in the trace file. Here the same
    # number is worked out again from the two fresh runs, for "bank" on every layer.
    stored_cos = arrays["cosRaw"].reshape(n_layers + 1, meta["count"], meta["count"]) / COSINE_SCALE
    worst_gap = 0.0
    bank_alike = []
    for layer in range(n_layers + 1):
        fresh = cosine(river["hidden"][layer, river_bank], money["hidden"][layer, money_bank])
        kept = float(stored_cos[layer, river_bank, n_tokens + money_bank])
        worst_gap = max(worst_gap, abs(kept - fresh))
        bank_alike.append(kept)
    check(worst_gap < 1e-4, f"the stored value equals the cosine of the two 1,024-number states on every layer (largest gap {worst_gap:.1e})")
    lowest_layer = int(np.argmin(bank_alike))
    check(round(bank_alike[0] * 100) == 100 and lowest_layer == 9 and round(bank_alike[9] * 100) == 53 and round(bank_alike[n_layers] * 100) == 80,
          f"river bank and money bank: 100% alike at layer 0, least alike at layer {lowest_layer} ({bank_alike[lowest_layer]:.0%}), {bank_alike[n_layers]:.0%} at the top")


def check_answer_of_sentence(llm, name: str, run: dict, meta: dict, arrays: dict, sentence_index: int):
    """One sentence of a trace: the stored answer and its floor against the fresh run."""
    answer = meta["sentences"][sentence_index]["answer"]
    floor = answer["floor"]
    top_guesses = run["lens_id"][:, -1, 0]                  # the top guess on every floor, as token ids
    final = int(run["model_logits"][-1].argmax())           # the model's own next word, as a token id
    check(answer["text"] == llm.tok.decode([final]) and abs(answer["p"] - float(run["lens_p"][-1, -1, 0])) < 1e-6,
          f"{name}: the stored answer {answer['text']!r} ({answer['p']:.2f}) is the model's own top next word")
    check(floor == answer_floor(top_guesses) and (top_guesses[floor:] == final).all() and (floor == 0 or top_guesses[floor - 1] != final),
          f"{name}: from floor {floor} up the top guess is that word on every floor, and on floor {floor - 1} it is not")
    # the same floor, read back from the arrays the browser gets
    last = meta["sentences"][sentence_index]["start"] + len(run["ids"]) - 1
    stored = np.array(meta["vocab"])[arrays["lensId"][:, last, 0]]
    check((stored[floor:] == answer["text"]).all() and (floor == 0 or stored[floor - 1] != answer["text"]), f"{name}: the trace file gives the same floor")


def check_answer_floor(llm, river: dict, money: dict, meta: dict, arrays: dict):
    """The floor where the answer appears, as stored in the trace file.
    Returns the run, meta and arrays of the capital sentence for the next section."""
    print("the floor where the answer appears (tower: first look)")
    n_layers = llm.n_layers
    # the two sentences above only settle on the top floor; the third one settles lower down
    capital = run_sentence(llm, CAPITAL_SENTENCE)
    capital_meta, capital_arrays = unpack(trace(llm, [CAPITAL_SENTENCE], runs=[capital]))
    check_answer_of_sentence(llm, "river bank", river, meta, arrays, 0)
    check_answer_of_sentence(llm, "money bank", money, meta, arrays, 1)
    check_answer_of_sentence(llm, "capital", capital, capital_meta, capital_arrays, 0)
    check(0 < capital_meta["sentences"][0]["answer"]["floor"] < n_layers, "capital: the answer appears part of the way up, not only at the top")
    check(answer_floor(np.array([3, 5, 5, 2, 5, 5])) == 4 and answer_floor(np.array([7])) == 0 and answer_floor(np.array([1, 2, 3])) == 2,
          "a guess that appears, goes and comes back counts from where it stays")
    return capital, capital_meta, capital_arrays


def floors_where_guess_changes(top_guesses: np.ndarray, top_floor: int) -> list[int]:
    """Floors (from 2 up) where the top guess is a different token than on the floor below."""
    floors = []
    for layer in range(2, top_floor + 1):
        if top_guesses[layer] != top_guesses[layer - 1]:
            floors.append(layer)
    return floors


def check_answer_card(llm, capital: dict, capital_meta: dict, capital_arrays: dict):
    """What the answer card shows for the capital sentence, read from the trace file."""
    print("what the answer card shows (tower: top guess, runner-ups, where the top guess changes)")
    n_layers = llm.n_layers
    last = len(capital["ids"]) - 1
    vocab = capital_meta["vocab"]
    card_p = capital_arrays["lensP"][:, last, :3]            # the three probabilities the card can show, on every floor
    falling = bool((card_p[:, 0] >= card_p[:, 1]).all() and (card_p[:, 1] >= card_p[:, 2]).all())
    check(falling and bool((card_p.sum(axis=1) <= 1 + 1e-5).all()),
          "on every floor the card's three probabilities are in falling order and add up to at most 100%")

    # the top floor of the card against the model's own output, computed here without the lens
    own_p = torch.softmax(torch.tensor(capital["model_logits"][-1]).float(), dim=-1).numpy()
    own_top = np.argsort(-own_p)[:3]                         # the three most likely token ids
    own_words = []
    for token_id in own_top:
        own_words.append(llm.tok.decode([int(token_id)]))
    stored_top = []
    for place in capital_arrays["lensId"][n_layers, last, :3]:
        stored_top.append(vocab[place])
    check(stored_top == own_words and np.allclose(card_p[n_layers], own_p[own_top], atol=2e-3),
          f"on the top floor they are the model's own three most likely next words: {stored_top}")

    # floors where the top guess is a different token than on the floor below (marked on the ruler)
    file_tops = capital_arrays["lensId"][:, last, 0]
    from_run = floors_where_guess_changes(capital["lens_id"][:, -1, 0], n_layers)
    from_file = floors_where_guess_changes(file_tops, n_layers)
    check(from_run == from_file and capital_meta["sentences"][0]["answer"]["floor"] == from_file[-1],
          f"the top guess changes on floors {from_file}; the last change is the floor where the answer appears")

    spaces = []                                              # floors whose top guess is only white space
    blanks = []                                              # floors whose top guess is only underscores
    for layer in range(1, n_layers + 1):
        guess = vocab[file_tops[layer]].strip()
        if guess == "":
            spaces.append(layer)
        if set(guess) == {"_"}:
            blanks.append(layer)
    print(f"        top guess is only white space on floors {spaces} and only underscores on floors {blanks}: the card spells these out")


def check_head_off(llm, layer: int, head: int) -> int:
    """Switching one head off removes exactly what that head writes, and nothing else.
    Returns the number of tokens of the sentence used."""
    print("switching one attention head off (tower: remove a head)")
    n_heads, dim = llm.n_heads, llm.dim
    projection, columns = head_slice(llm, layer, head)
    width = columns.stop - columns.start
    check(projection.in_features == n_heads * width and projection.bias is None and projection.out_features == dim,
          f"read from the model: {n_heads} heads of width {width} = {projection.in_features} wide before the output projection, no bias")

    # A hook is a function PyTorch calls when a module has run. These two keep what goes
    # into and comes out of the attention block's output projection.
    kept = {}

    def keep_input_and_output(_module, inputs, output):
        # used for the untouched run
        kept["input"] = inputs[0].detach().clone()
        kept["output"] = output.detach().clone()

    def keep_output_without_head(_module, _inputs, output):
        # used for the run with the head switched off
        kept["output_without_head"] = output.detach().clone()

    hook = projection.register_forward_hook(keep_input_and_output)
    whole = run_sentence(llm, PATTERN_SENTENCE)
    hook.remove()
    with torch.no_grad():                                   # each head's own write, computed from the projection's weights
        head_writes = []
        for head_index in range(n_heads):
            head_columns = slice(head_index * width, (head_index + 1) * width)
            head_writes.append(kept["input"][..., head_columns] @ projection.weight[:, head_columns].T)
        writes = torch.stack(head_writes)
    check(torch.allclose(writes.sum(0), kept["output"], atol=1e-4), f"the attention output is exactly the sum of the {n_heads} heads' writes")

    hook = projection.register_forward_hook(keep_output_without_head)
    cut = run_sentence(llm, PATTERN_SENTENCE, ablate=(layer, head))
    hook.remove()
    check(torch.allclose(kept["output_without_head"], kept["output"] - writes[head], atol=1e-4), "switching a head off removes exactly that head's write, nothing else")
    check(np.array_equal(cut["hidden"][:layer], whole["hidden"][:layer]), f"states below layer {layer} are untouched (bit for bit)")
    check(np.abs(cut["hidden"][layer:] - whole["hidden"][layer:]).max() > 1e-3, "... and the state changes from that layer up")
    check(np.allclose(cut["attn"][:layer], whole["attn"][:layer], atol=1e-6), "the head's own attention pattern is still computed and reported")
    again = run_sentence(llm, PATTERN_SENTENCE)
    check(np.array_equal(again["hidden"], whole["hidden"]), "the hook is removed afterwards: the next ordinary run is identical to the first")
    return len(whole["ids"])


def check_intervention_trace(llm, layer: int, head: int, n_tokens: int):
    """The trace file of an intervention: the changed run and the untouched run side by side."""
    n_layers = llm.n_layers
    meta, arrays = unpack(intervene(llm, PATTERN_SENTENCE, layer, head))
    result = meta["intervention"]
    # The trace holds the sentence twice: the changed run (tokens 0 .. T-1), then the
    # original (tokens T .. 2T-1). So [layer, i, T + i] compares token i of the two runs.
    token_numbers = np.arange(n_tokens)
    pair = arrays["cosRaw"].reshape(n_layers + 1, 2 * n_tokens, 2 * n_tokens)[:, token_numbers, n_tokens + token_numbers] / COSINE_SCALE
    check(len(meta["sentences"]) == 2 and meta["sentences"][0]["ids"] == meta["sentences"][1]["ids"] and result["layer"] == layer and result["head"] == head,
          "an intervention trace holds the same sentence twice: with the head removed, then untouched")
    check(bool((pair[:layer] > 0.9999).all()) and pair[layer:].min() < 0.9999,
          f"its stored cosines compare the two runs token by token: 1 below layer {layer}, lower above (min {pair[layer:].min():.3f})")
    print(f"        answer before: {result['before']['text']!r} {result['before']['p']:.2f};  with layer {layer} head {head + 1} off: "
          f"{result['after']['text']!r} {result['after']['p']:.2f} (the original answer is now at {result['beforeNow']:.2f})")


def print_measurements(llm, river: dict, money: dict, river_bank: int, money_bank: int):
    """Numbers that are not checked, only printed: they are what the viewer's defaults were chosen from."""
    print("\nmeasurements (these chose the viewer's defaults)")
    n_layers, n_tokens = llm.n_layers, len(river["ids"])
    hidden = np.concatenate([river["hidden"], money["hidden"]], axis=1)       # both sentences side by side
    total_tokens = hidden.shape[1]
    first = np.zeros(total_tokens, bool)                     # True for the first token of each sentence
    first[[0, n_tokens]] = True

    norms = np.linalg.norm(hidden, axis=-1)                 # length of every state
    print("  hidden-state norm by layer:  first position | other positions (mean)")
    for layer in (0, 1, 2, 4, 8, 16, 24, n_layers):
        print(f"    layer {layer:2d}:  {norms[layer, first].mean():9.1f} | {norms[layer, ~first].mean():8.1f}")

    raw_cosine, centred_cosine = cosine_matrices(hidden, ~first)
    # every pair of two different tokens, neither of them a first token
    off_diagonal = ~np.eye(total_tokens, dtype=bool) & (~first)[:, None] & (~first)[None, :]
    print("  mean off-diagonal cosine (non-first tokens):  raw | layer mean removed")
    for layer in (0, 4, 8, 16, 24, n_layers):
        print(f"    layer {layer:2d}:  {raw_cosine[layer][off_diagonal].mean():.3f} | {centred_cosine[layer][off_diagonal].mean():.3f}")

    _, _, explained = shared_projection(hidden, ~first)
    per_axis = []
    for share in explained:
        per_axis.append(f"{share * 100:.1f}%")
    print(f"  shared 3-D basis explains {explained.sum() * 100:.1f}% of the layer-normalised variance ({', '.join(per_axis)})")

    by_layer = []
    for layer in (0, 2, 4, 8, 12, 16, 20, 24, n_layers):
        alike = cosine(river["hidden"][layer, river_bank], money["hidden"][layer, money_bank])
        by_layer.append(f"{layer}:{alike:.2f}")
    print(f"  'bank' in the two sentences, cosine by layer (raw): " + ", ".join(by_layer))

    for text in (CAPITAL_SENTENCE, "The Eiffel Tower is located in the city of", "Two plus two equals"):
        run = run_sentence(llm, text)
        top_guesses = run["lens_id"][:, -1, 0]
        answer = llm.tok.decode([int(top_guesses[-1])])
        print(f"  \"{text}\" -> {answer!r} (p={run['lens_p'][-1, -1, 0]:.2f}); top-1 from layer {answer_floor(top_guesses)} on")


def main():
    """Load the model, run every section in order, then pass or stop with an error code."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()
    llm = load_llm(args.model)
    print(f"{llm.model_id}: {llm.n_layers} layers, {llm.n_heads} heads, hidden size {llm.dim}\n")

    river = run_sentence(llm, RIVER_SENTENCE)
    money = run_sentence(llm, MONEY_SENTENCE)
    n_tokens = len(river["ids"])
    river_bank = position_of_last_word(river)               # where "bank" is in each sentence
    money_bank = position_of_last_word(money)

    check_hidden_states(llm, river)
    check_attention(llm, river["attn"], n_tokens)
    check_logit_lens(river)
    check_causality(llm, river, money, river_bank, money_bank)
    change = check_change(llm, river)
    check_mean_attention(llm, river["attn"], n_tokens)
    meta, arrays = check_trace_file(llm, change, n_tokens)
    check_alike_meter(llm, river, money, river_bank, money_bank, meta, arrays)
    capital, capital_meta, capital_arrays = check_answer_floor(llm, river, money, meta, arrays)
    check_answer_card(llm, capital, capital_meta, capital_arrays)
    layer, head = 4, 10                                     # layer 4, head 11 as the viewer counts them
    pattern_tokens = check_head_off(llm, layer, head)
    check_intervention_trace(llm, layer, head, pattern_tokens)
    check_example_list(river, money)
    print_measurements(llm, river, money, river_bank, money_bank)

    if errors:
        print(f"\n{len(errors)} invariant(s) failed")
        sys.exit(1)
    print("\nall invariants hold")


if __name__ == "__main__":
    main()
