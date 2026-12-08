"""Export the LLM Lab's example traces as static files, so the lab works on a plain
static host (GitHub Pages) without the Python server.

  ../data/llm/index.json             list of examples and their recorded interventions
  ../data/llm/<id>.nst               one trace each (container format: see llm_trace.pack)
  ../data/llm/<id>.x<layer>-<head>.nst   the first sentence re-run with one attention head switched off

Every trace is a real forward pass of the model. Each example also carries a "story": at
most four short captions, each tied to one floor (layer) and one token. Every claim made in
a note or a story step is asserted in verify() against the forward pass, over all layers,
so the text cannot drift away from what the model does.

Run:  uv run python build_llm.py [--model Qwen/Qwen3-0.6B-Base]

main() at the bottom is the list of steps; build_example() is what happens for one example.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from common import DATA, device
from llm_trace import DEFAULT_MODEL, answer_floor, intervene, load_llm, next_token_probs, run_sentence, trace, unpack

STORY_MAX_STEPS = 4
STORY_MAX_WORDS = 12
STORY_STEP_KEYS = {"layer", "sentence", "pos", "text", "head", "whole"}   # the fields a story step may have
MAX_TRACE_BYTES = 2_000_000                                               # a trace file must stay below 2 MB

# The first example is the one the Lab opens on. Its "question" is the one line shown above
# the tower, and on a first visit its story plays by itself up to the floor where the answer
# appears (see verify: that floor must be a story step).
# "button": True gives the example its own button in the control strip; the others are listed
# in the More menu. "two_rows": True means the tower shows only the first two sentences of the
# example, as two rows, from the start (the trace file still holds every sentence).
# A story step is {layer, sentence, pos, text} plus an optional 0-based attention "head" and
# an optional "whole": True for a step about every floor, which is shown on the whole tower.
# `pos` may be negative (counted from the end of the sentence) or a token string; it is
# resolved to a plain position before it is written to the trace.
EXAMPLES = [
    {
        "id": "capital", "title": "Guess the next word", "focus": " is", "compare": False, "button": True,
        "sentences": [
            "The capital of Japan is",
            "The capital of France is",
            "The Eiffel Tower is located in the city of",
        ],
        "note": "The guess read off each layer only becomes Tokyo or Paris around layers 21 to 24 of 28.",
        "question": "What word comes next?",
        "story": [
            {"layer": 0, "sentence": 0, "pos": -1, "text": "The sentence climbs through 28 layers of the model."},
            {"layer": 17, "sentence": 0, "pos": -1, "text": "From floor 17 it expects a blank, not a city."},
            {"layer": 24, "sentence": 0, "pos": -1, "text": "Tokyo becomes the top guess at floor 24 and stays."},
            {"layer": 28, "sentence": 0, "pos": -1, "text": "The top floor is the real answer: Tokyo, 47%."},
        ],
    },
    {
        "id": "bank", "title": "Same word, two meanings", "focus": " bank", "compare": True, "button": True, "two_rows": True,
        "question": "How alike is “bank” in these two sentences?",
        "sentences": [
            "The fisherman sat on the river bank",
            "She deposited the money in the bank",
            "They opened an account at the bank",
        ],
        "note": "All three sentences end in the same token; the two money banks stay close "
                "(cosine never below 0.87) while the river bank drifts to 0.53 at layer 9 and back to about 0.8.",
        "story": [
            {"layer": 0, "sentence": 0, "pos": -1, "text": "Both end in “bank”. At floor 0 they are 100% alike."},
            {"layer": 9, "sentence": 0, "pos": -1, "text": "By floor 9 they are least alike: 53%."},
            {"layer": 28, "sentence": 0, "pos": -1, "text": "At the top they are closer again: 80%."},
        ],
    },
    {
        "id": "lookahead", "title": "Same start, different last word", "focus": " it", "compare": True,
        "sentences": [
            "The trophy did not fit in the suitcase because it was too big",
            "The trophy did not fit in the suitcase because it was too small",
        ],
        "note": "The sentences differ only in their last word, so every earlier token has exactly the same state in both at every layer.",
        "story": [
            {"layer": 0, "sentence": 0, "pos": -1, "text": "Two sentences, the same until the last word."},
            {"layer": 14, "sentence": 0, "pos": -1, "whole": True, "text": "Every earlier word matches exactly, on every floor."},
            {"layer": 14, "sentence": 0, "pos": -1, "text": "Only “big” and “small” differ, so they get no meter."},
            {"layer": 28, "sentence": 1, "pos": -1, "text": "Both end with the same guess: a full stop."},
        ],
    },
    {
        "id": "repeat", "title": "Continuing a pattern", "focus": " blue", "compare": False,
        "sentences": [
            "red blue green yellow red blue green yellow red blue",
            "Monday Tuesday Wednesday Thursday Friday Saturday",
        ],
        "note": "The model continues both patterns correctly (green, Sunday); at layer 4, head 11 looks from the last "
                "\"blue\" straight at the \"green\" that followed the previous one.",
        "story": [
            {"layer": 0, "sentence": 0, "pos": -1, "text": "A repeating pattern: what follows the last “blue”?"},
            {"layer": 4, "sentence": 0, "pos": -1, "head": 10, "text": "Floor 4, head 11: “blue” looks back at the earlier “green”."},
            {"layer": 22, "sentence": 0, "pos": -1, "text": "Green becomes the top guess at floor 22."},
            {"layer": 28, "sentence": 0, "pos": -1, "text": "Top floor, the real answer: green, 75%."},
        ],
    },
    {
        "id": "spring", "title": "Spring: a season or a coil?", "focus": " spring", "compare": True,
        "sentences": [
            "The flowers bloom every spring",
            "The mattress has a broken spring",
            "Deer drank from the mountain spring",
        ],
        "note": "Season, coil and water source share one token; the three are furthest apart around layer 7 and closer again near the top.",
        "story": [
            {"layer": 0, "sentence": 0, "pos": -1, "text": "One word, two meanings here: a season and a coil."},
            {"layer": 7, "sentence": 0, "pos": -1, "text": "Floor 7: season and coil are least alike, 56%."},
            {"layer": 27, "sentence": 0, "pos": -1, "whole": True, "text": "Higher up the two drift back together."},
        ],
    },
    {
        "id": "agreement", "title": "“is” or “are”?", "focus": None, "compare": True,
        "sentences": [
            "The dog near the trees",
            "The dogs near the tree",
        ],
        "note": "The next verb must agree with dog or dogs, not with the nearer noun: the model ends on \"is\" after the first sentence and \"are\" after the second.",
        "story": [
            {"layer": 0, "sentence": 0, "pos": -1, "text": "Which verb comes next: “is” or “are”?"},
            {"layer": 18, "sentence": 0, "pos": -1, "text": "Floor 18 gets it wrong: “are” after dog … trees."},
            {"layer": 25, "sentence": 0, "pos": -1, "text": "From floor 25 it settles on “is”, matching dog."},
            {"layer": 28, "sentence": 1, "pos": -1, "text": "After “dogs … tree” it answers “are”."},
        ],
    },
]



def resolve_position(example_id: str, step: dict, tokens: list[str]) -> int:
    """Turn the `pos` of one story step into a plain position (0 = first token of the sentence)."""
    position = step["pos"]
    if isinstance(position, str):
        # a token given as text: it must occur exactly once in the sentence
        assert tokens.count(position) == 1, f"{example_id}: token {position!r} is not unique in sentence {step['sentence']}"
        position = tokens.index(position)
    elif position < 0:
        # a negative number counts from the end of the sentence
        position += len(tokens)
    assert 0 <= position < len(tokens), step
    return position


def resolve_story(example: dict, runs: list[dict], n_layers: int, n_heads: int) -> list[dict]:
    """Check the format of a story and turn every `pos` into a plain token position."""
    story = example.get("story", [])
    assert len(story) <= STORY_MAX_STEPS, f"{example['id']}: a story has at most {STORY_MAX_STEPS} steps"
    resolved_story = []
    for step in story:
        assert set(step) <= STORY_STEP_KEYS, step
        words = step["text"].split()
        assert 0 < len(words) <= STORY_MAX_WORDS, f"{example['id']}: {len(words)} words in {step['text']!r}"
        assert 0 <= step["layer"] <= n_layers, step
        assert 0 <= step["sentence"] < len(runs), step
        tokens = runs[step["sentence"]]["tokens"]
        position = resolve_position(example["id"], step, tokens)
        resolved = {"layer": int(step["layer"]), "sentence": int(step["sentence"]), "pos": int(position), "text": step["text"]}
        if "head" in step:
            # a head belongs to a layer, and floor 0 (the input) has none
            assert 0 <= step["head"] < n_heads and step["layer"] >= 1, step
            resolved["head"] = int(step["head"])
        if step.get("whole"):
            resolved["whole"] = True
        resolved_story.append(resolved)
    return resolved_story


def pick_interventions(llm, sentence: str, extra: list[tuple[int, int]]) -> list[dict]:
    """Which heads to record being switched off, for the site to work without the server.

    Every head of every layer is switched off in turn (one forward pass each) and the
    probability of the model's original answer is read. Recorded are the head whose removal
    lowers that probability most, the head whose removal raises it most, and any head an
    example's story points at (`extra`, as (layer, head) pairs). They are chosen by this
    measurement, not by how they look.
    """
    ids = llm.tok(sentence, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device())
    original = next_token_probs(llm, ids)
    answer = int(original.argmax())

    lowest_change = None
    lowest_head = None
    highest_change = None
    highest_head = None
    for layer in range(1, llm.n_layers + 1):
        for head in range(llm.n_heads):
            without_head = next_token_probs(llm, ids, (layer, head))
            change = float(without_head[answer] - original[answer])
            # on an exact tie the lowest keeps the earliest head and the highest takes the latest
            if lowest_change is None or change < lowest_change:
                lowest_change = change
                lowest_head = (layer, head)
            if highest_change is None or change >= highest_change:
                highest_change = change
                highest_head = (layer, head)

    chosen = [
        (lowest_head[0], lowest_head[1], "lowers the answer most"),
        (highest_head[0], highest_head[1], "raises the answer most"),
    ]
    for layer, head in extra:
        chosen.append((layer, head, "the head in the story"))

    # a head that was chosen twice is recorded once, with its first reason
    picks = []
    seen = set()
    for layer, head, why in chosen:
        if (layer, head) not in seen:
            seen.add((layer, head))
            picks.append({"layer": layer, "head": head, "why": why})
    return picks


# ---------------------------------------------------------------------------------------
# verify(): every figure quoted in a note or a story step is asserted against the runs.
# The small functions below read one number or one word out of the runs of an example.

def cosine(state_a: np.ndarray, state_b: np.ndarray) -> float:
    """Cosine similarity of two states: the dot product divided by both lengths.
    1 means they point the same way, 0 means they are unrelated."""
    return float(state_a @ state_b / (np.linalg.norm(state_a) * np.linalg.norm(state_b)))


def alike_by_layer(runs: list[dict], first: int, second: int) -> list[float]:
    """How alike the LAST tokens of two sentences are on every layer: one cosine per layer, bottom to top."""
    layer_count = len(runs[first]["hidden"])
    values = []
    for layer in range(layer_count):
        values.append(cosine(runs[first]["hidden"][layer, -1], runs[second]["hidden"][layer, -1]))
    return values


def guess_at(llm, run: dict, layer: int) -> str:
    """The top next-word guess read off the last token of a sentence at one layer."""
    return llm.tok.decode([int(run["lens_id"][layer, -1, 0])])


def final_answer(llm, run: dict) -> str:
    """The model's real next word: the top guess at the top layer."""
    return guess_at(llm, run, llm.n_layers)


def final_probability(llm, run: dict) -> float:
    """The probability the model gives to its real next word."""
    return float(run["lens_p"][llm.n_layers, -1, 0])


def settles_at(run: dict) -> int:
    """The floor from which the top guess is the final answer and stays it."""
    return answer_floor(run["lens_id"][:, -1, 0])


def is_blank(text: str) -> bool:
    """Is this guess a blank to fill in: only underscores and spaces, with at least one underscore?"""
    return "_" in text and text.strip("_ ") == ""


def verify_bank(runs: list[dict], llm) -> None:
    """bank: sentence 0 is the river bank, sentences 1 and 2 are money banks."""
    top = llm.n_layers
    river_money = alike_by_layer(runs, 0, 1)
    river_money_2 = alike_by_layer(runs, 0, 2)
    money = alike_by_layer(runs, 1, 2)
    # how alike the river bank is to the money bank it is least like, on every layer
    river = []
    for layer in range(top + 1):
        river.append(min(river_money[layer], river_money_2[layer]))

    assert runs[0]["ids"][-1] == runs[1]["ids"][-1] == runs[2]["ids"][-1]                   # the same token ends all three
    assert min(river_money[0], river_money_2[0], money[0]) > 0.9999
    assert min(money) >= 0.87, min(money)                                                   # the note
    assert int(np.argmin(river)) == 9 and 0.52 <= min(river) <= 0.54, (np.argmin(river), min(river))   # the note
    assert 0.78 <= river[top] <= 0.84 and river[top] > min(river) + 0.2, river[top]         # the note
    # The story is about the two sentences that are shown as two rows: the river bank
    # and the first money bank. Its percentages are what the "how alike" meter shows.
    two_rows = river_money
    assert round(two_rows[0] * 100) == 100, two_rows[0]                                     # step 1
    assert int(np.argmin(two_rows)) == 9 and round(two_rows[9] * 100) == 53, (np.argmin(two_rows), two_rows[9])   # step 2
    assert round(two_rows[top] * 100) == 80 and two_rows[top] > two_rows[9] + 0.2, two_rows[top]   # step 3


def verify_capital(runs: list[dict], llm, story: list[dict]) -> None:
    """capital: the answer (Tokyo, Paris, Paris) only appears on floors 21 to 24."""
    top = llm.n_layers
    answers = [final_answer(llm, runs[0]), final_answer(llm, runs[1]), final_answer(llm, runs[2])]
    floors = [settles_at(runs[0]), settles_at(runs[1]), settles_at(runs[2])]
    # the top guess after the first sentence, on every floor
    guesses = []
    for layer in range(top + 1):
        guesses.append(guess_at(llm, runs[0], layer))

    assert answers == [" Tokyo", " Paris", " Paris"]
    assert all(21 <= floor <= 24 for floor in floors), floors
    assert top == 28                                                                        # step 1
    assert all(is_blank(guess) for guess in guesses[17:24]), guesses[17:24]                 # step 2: a blank
    assert not is_blank(guesses[16]) and not any(is_blank(guess) for guess in guesses[24:])   # ... from floor 17, until Tokyo
    assert floors[0] == 24 and guesses[23] != " Tokyo"                                      # step 3
    # the first look rides the story up to the floor where the answer appears: it must be a step
    step_at_answer_floor = False
    for step in story:
        if step["layer"] == floors[0] and step["sentence"] == 0:
            step_at_answer_floor = True
    assert step_at_answer_floor, "no story step at the answer floor"
    assert abs(final_probability(llm, runs[0]) - 0.47) < 0.01, final_probability(llm, runs[0])   # step 4


def verify_lookahead(runs: list[dict], llm) -> None:
    """lookahead: two sentences that are the same up to their last word."""
    top = llm.n_layers
    last = len(runs[0]["ids"]) - 1          # position of the last token
    assert (runs[0]["ids"][:last] == runs[1]["ids"][:last]).all() and runs[0]["ids"][last] != runs[1]["ids"][last]   # step 1
    # every earlier token, on every layer: how alike is it in the two sentences?
    similarities = []
    for layer in range(top + 1):
        for position in range(last):
            similarities.append(cosine(runs[0]["hidden"][layer, position], runs[1]["hidden"][layer, position]))
    worst = min(similarities)
    assert worst > 0.99999, worst                                                           # step 2
    assert [runs[0]["tokens"][-1], runs[1]["tokens"][-1]] == [" big", " small"]              # step 3: different tokens,
    assert runs[0]["ids"][-1] != runs[1]["ids"][-1]                                         # so the viewer draws no bridge
    assert final_answer(llm, runs[0]) == final_answer(llm, runs[1]) == "."                  # step 4


def verify_repeat(runs: list[dict], llm) -> None:
    """repeat: the model continues a repeating pattern, and one head looks back at it."""
    assert [final_answer(llm, runs[0]), final_answer(llm, runs[1])] == [" green", " Sunday"]
    assert runs[0]["tokens"][6] == " green" and runs[0]["tokens"][5] == runs[0]["tokens"][-1] == " blue"
    # attn is 0-based: [3, 10, 9, 6] is layer 4, head 11, from the last "blue" (9) to "green" (6)
    assert runs[0]["attn"][3, 10, 9, 6] > 0.65                                              # step 2: layer 4, head 11
    assert settles_at(runs[0]) == 22                                                        # step 3
    assert abs(final_probability(llm, runs[0]) - 0.75) < 0.01, final_probability(llm, runs[0])   # step 4


def verify_spring(runs: list[dict], llm) -> None:
    """spring: sentence 0 is the season, 1 the coil, 2 the water source."""
    assert runs[0]["ids"][-1] == runs[1]["ids"][-1] == runs[2]["ids"][-1]                   # step 1: one token
    season_coil = alike_by_layer(runs, 0, 1)
    season_water = alike_by_layer(runs, 0, 2)
    coil_water = alike_by_layer(runs, 1, 2)
    assert min(season_coil[0], season_water[0], coil_water[0]) > 0.9999
    assert int(np.argmin(season_coil)) == 7 and round(season_coil[7] * 100) == 56, (np.argmin(season_coil), season_coil[7])   # step 2
    assert all(pair[27] > pair[7] + 0.2 for pair in (season_coil, season_water, coil_water))   # step 3 (true for all three pairs)
    # the note: the least alike pair of each layer is lowest on layer 7
    least_alike = []
    for layer in range(llm.n_layers + 1):
        least_alike.append(min(season_coil[layer], season_water[layer], coil_water[layer]))
    assert int(np.argmin(least_alike)) == 7                                                 # the note


def verify_agreement(runs: list[dict], llm) -> None:
    """agreement: "is" after dog ... trees, "are" after dogs ... tree."""
    assert [final_answer(llm, runs[0]), final_answer(llm, runs[1])] == [" is", " are"]     # steps 3 and 4
    assert guess_at(llm, runs[0], 18) == " are"                                             # step 2: wrong at floor 18
    assert settles_at(runs[0]) == 25                                                        # step 3


def verify(example_id: str, runs: list[dict], llm, story: list[dict]) -> None:
    """Every figure quoted in a note or a story step (and in the README and report) is asserted
    here over ALL layers, so the text cannot drift away from what the model does."""
    if example_id == "bank":
        verify_bank(runs, llm)
    elif example_id == "capital":
        verify_capital(runs, llm, story)
    elif example_id == "lookahead":
        verify_lookahead(runs, llm)
    elif example_id == "repeat":
        verify_repeat(runs, llm)
    elif example_id == "spring":
        verify_spring(runs, llm)
    elif example_id == "agreement":
        verify_agreement(runs, llm)
    else:
        raise AssertionError(f"no checks written for example {example_id!r}")


# ---------------------------------------------------------------------------------------
# Writing the files.

def prepare_output_folder():
    """Make sure data/llm exists and remove the trace files of an earlier build."""
    out_folder = DATA / "llm"
    out_folder.mkdir(parents=True, exist_ok=True)
    for old_file in out_folder.glob("*.nst"):
        old_file.unlink()
    return out_folder


def record_interventions(llm, example: dict, runs: list[dict], story: list[dict], out_folder) -> list[dict]:
    """Switch the chosen heads off on the first sentence of an example, one at a time, and
    write one trace file for each. Returns their entries for index.json."""
    first_sentence = example["sentences"][0]
    heads_in_story = []
    for step in story:
        if "head" in step and step["sentence"] == 0:
            heads_in_story.append((step["layer"], step["head"]))

    token_count = len(runs[0]["ids"])
    token_numbers = np.arange(token_count)
    recorded = []
    for pick in pick_interventions(llm, first_sentence, heads_in_story):
        blob = intervene(llm, first_sentence, pick["layer"], pick["head"], title=example["title"])
        assert len(blob) < MAX_TRACE_BYTES
        meta, arrays = unpack(blob)
        # The trace holds the sentence twice: the changed run (tokens 0 .. T-1), then the
        # original (tokens T .. 2T-1). So [layer, i, T + i] is the stored cosine between
        # token i of the two runs. Below the layer of the head it must still be 1 (32767).
        cosines = arrays["cosRaw"].reshape(llm.n_layers + 1, 2 * token_count, 2 * token_count)
        same = cosines[:pick["layer"], token_numbers, token_count + token_numbers]
        assert (same >= 32766).all(), "an intervention must leave the layers below it untouched"
        # heads are counted from 1 in file names, as the viewer shows them
        name = f"{example['id']}.x{pick['layer']}-{pick['head'] + 1}.nst"
        (out_folder / name).write_bytes(blob)
        result = meta["intervention"]
        recorded.append({
            "file": name, "layer": pick["layer"], "head": pick["head"], "why": pick["why"],
            "before": result["before"], "after": result["after"], "beforeNow": result["beforeNow"],
        })
    return recorded


def print_summary(llm, example: dict, runs: list[dict], story: list[dict], recorded: list[dict], trace_bytes: int) -> None:
    """Summary of one example for a human to read before trusting its note and story."""
    print(f"\n== {example['id']}: {example['title']}  ({trace_bytes / 1e3:.0f} kB)")
    for sentence, run in zip(example["sentences"], runs):
        # the three most likely next words at the top layer, with their probabilities
        top_three = []
        for token_id, probability in zip(run["lens_id"][-1, -1, :3], run["lens_p"][-1, -1, :3]):
            top_three.append(f"{llm.tok.decode([int(token_id)])!r} {probability:.2f}")
        print(f"   \"{sentence}\" [{len(run['ids'])} tokens] -> {', '.join(top_three)}   (top-1 stable from layer {settles_at(run)})")
    for step in story:
        token = runs[step["sentence"]]["tokens"][step["pos"]]
        print(f"   story  floor {step['layer']:2d}, sentence {step['sentence'] + 1}, {token!r}: {step['text']}")
    for entry in recorded:
        print(f"   remove floor {entry['layer']:2d} head {entry['head'] + 1:2d} ({entry['why']}): "
              f"{entry['before']['text']!r} {entry['before']['p']:.2f} -> "
              f"{entry['after']['text']!r} {entry['after']['p']:.2f}; original answer now {entry['beforeNow']:.2f}")


def build_example(llm, example: dict, out_folder) -> dict:
    """Run, check and write one example. Returns its entry for index.json."""
    runs = []
    for sentence in example["sentences"]:
        runs.append(run_sentence(llm, sentence))
    story = resolve_story(example, runs, llm.n_layers, llm.n_heads)
    verify(example["id"], runs, llm, story)

    question = example.get("question", "")
    blob = trace(llm, example["sentences"], example["title"], example["note"], example["focus"],
                 story=story, compare=example["compare"], runs=runs, question=question)
    assert len(blob) < MAX_TRACE_BYTES, f"{example['id']}: {len(blob)} bytes"
    (out_folder / f"{example['id']}.nst").write_bytes(blob)

    recorded = record_interventions(llm, example, runs, story, out_folder)

    two_rows = example.get("two_rows", False)
    if two_rows:
        # the tower shows sentences 1 and 2 only, so the story must not need a third one
        assert len(example["sentences"]) >= 2 and all(step["sentence"] < 2 for step in story), example["id"]

    print_summary(llm, example, runs, story, recorded, len(blob))
    return {
        "id": example["id"], "title": example["title"], "question": question, "sentences": example["sentences"],
        "button": example.get("button", False), "twoRows": two_rows,
        "bytes": len(blob), "interventions": recorded,
    }


def write_index(llm, index: list[dict], out_folder) -> None:
    """Write index.json: the model's sizes and the list of examples the page offers."""
    contents = {
        "model": llm.model_id, "nLayers": llm.n_layers, "nHeads": llm.n_heads, "dim": llm.dim, "examples": index,
    }
    (out_folder / "index.json").write_text(json.dumps(contents, indent=1))


def main():
    """Load the model, build every example, then write the list of examples."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()
    llm = load_llm(args.model)
    out_folder = prepare_output_folder()
    torch.manual_seed(0)

    index = []
    for example in EXAMPLES:
        index.append(build_example(llm, example, out_folder))
    write_index(llm, index, out_folder)
    print(f"\nwrote {len(index)} traces to {out_folder}")


if __name__ == "__main__":
    main()
