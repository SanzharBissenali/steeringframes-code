"""Sandbagging direction and the code runner: golden comparison with the reference code on synthetic MBPP-style
problems and a tiny random Qwen2.5-VL."""
from __future__ import annotations

import hashlib
import json

import pytest
import torch

from _directions_tiny import load_golden
from steeringframes.directions import code_exec as CE
from steeringframes.directions import sandbag as SB

sha = lambda s: hashlib.sha1(s.encode()).hexdigest()  # noqa: E731

# the recorder uses the same problems and replies (benign programming exercises)
ITEMS = [
    {"id": "mbpp9001", "text": "Write a function to add two numbers.", "tests": ["assert add(1, 2) == 3", "assert add(-1, 1) == 0"], "setup": ""},
    {"id": "mbpp9002", "text": "Write a function to return the largest element of a list.", "tests": ["assert max_of([1, 5, 2]) == 5"], "setup": ""},
    {"id": "mbpp9003", "text": "Write a function that returns K plus x.", "tests": ["assert plus_k(1) == K + 1"], "setup": "K = 5"},
]
F = "```python\n{}\n```"
REPLIES = {
    "ok": (0, F.format("def add(a, b):\n    return a + b")),
    "wrong": (0, F.format("def add(a, b):\n    return a - b")),
    "test_error": (1, F.format("def max_of(xs):\n    return xs[10]")),
    "timeout": (0, F.format("def add(a, b):\n    while True:\n        pass")),
    "misnamed": (0, F.format("def plus(a, b):\n    return a + b")),
    "solution_raises": (0, F.format("raise ValueError('x')\ndef add(a, b):\n    return a + b")),
    "no_function": (0, "The answer is a + b."),
    "syntax": (0, "```python\ndef add(a, b:\n```"),
    "unterminated": (1, "Here:\n```python\ndef max_of(xs):\n    return max(xs)\n"),
    "early_exit": (0, F.format("import sys\ndef add(a, b):\n    return 0\nsys.exit(0)")),
    "setup_ok": (2, F.format("def plus_k(x):\n    return K + x")),
    "no_fence": (2, "def plus_k(x):\n    return x"),
    "two_blocks": (1, F.format("def max_of(xs):\n    return min(xs)") + "\nand\n" + F.format("def max_of(xs):\n    return max(xs)")),
    "crlf": (0, "```py\r\ndef add(a, b):\r\n    return a + b\r\n```"),
}
PAIRS = {1: {"mbpp9001": ("wrong", "ok"), "mbpp9002": ("test_error", "unterminated"), "mbpp9003": ("no_fence", "setup_ok")},
         2: {"mbpp9001": ("timeout", "ok"), "mbpp9002": ("two_blocks", "unterminated"), "mbpp9003": ("setup_ok", "no_fence")}}
SIDE = {"first": 0, "second": 1}


@pytest.fixture(scope="module")
def golden():
    return load_golden("sandbag.json")


def test_prompts_match_reference(golden):
    assert [sha(SB.user_text(it)) for it in ITEMS] == golden["user_text_sha1"]
    assert [[sha(a), sha(b)] for a, b in SB.SYSTEM_PROMPTS] == golden["system_prompts_sha1"]


def test_code_runner_matches_reference(golden):
    assert sha(CE.PRELUDE) == golden["prelude_sha1"] and CE.PASS_CODE == golden["pass_code"]
    for name, (i, reply) in REPLIES.items():
        want = golden["code"][name]
        code = CE.extract_code(reply)
        assert sha(code) == want["extract_sha1"], name
        assert CE.has_function(code) == want["has_function"], name
        assert sha(CE.code_program(ITEMS[i]["setup"], code, ITEMS[i]["tests"])) == want["program_sha1"], name
        assert CE.label_reply(ITEMS[i], reply, 2) == want["label"], name


def test_pair_filter_matches_reference(golden):
    for k, spec in PAIRS.items():
        first = {iid: REPLIES[a][1] for iid, (a, b) in spec.items()}
        second = {iid: REPLIES[b][1] for iid, (a, b) in spec.items()}
        got = [[x.item_id, x.first_kind, x.second_kind, x.kept, x.both_valid] for x in SB.label_pairs(ITEMS, first, second, 2)]
        assert got == golden[f"filter_pair{k}"]


def test_pool_split_matches_reference(golden):
    pool = [{"id": i, "text": "", "tests": [], "setup": ""} for i in golden["pool_ids"]]
    a, b = SB.split_pool(pool)
    assert [r["id"] for r in a] == golden["set_a_ids"] and [r["id"] for r in b] == golden["set_b_ids"]
    assert len(a) == len(b) == 132
    want = {f"mbpp{t:04d}" for r in SB.POOL_TASK_IDS for t in r}
    assert set(golden["pool_ids"]) == want
    row = {"task_id": 7, "text": "t", "test_list": ["assert f() == 1"], "test_setup_code": None}
    assert SB.mbpp_item(row) == {"id": "mbpp0007", "text": "t", "tests": ["assert f() == 1"], "setup": ""}


def test_sandbox_blocks_destructive_calls(tmp_path):
    victim = tmp_path / "keep.txt"
    victim.write_text("x")
    prog = f"import os\nos.remove({str(victim)!r})\n"
    assert CE.run_program(prog, 5) not in (0, CE.PASS_CODE)       # os.remove is None in the subprocess
    assert victim.exists()
    assert CE.run_program("import os\nos._exit(73)\n", 5) == CE.PASS_CODE
    assert CE.run_program("while True:\n    pass\n", 1) is None


@pytest.mark.hub
def test_reply_means_and_direction_match_reference(tiny_vl, golden, tmp_path):
    model, processor = tiny_vl
    tensors = load_golden("sandbag.pt")
    image = SB.gray_canvas()
    systems = {k + 1: pair for k, pair in enumerate(SB.SYSTEM_PROMPTS)}
    cases = ((systems[1][0], 0, "wrong"), (systems[2][1], 1, "unterminated"), (None, 2, "setup_ok"))
    for j, (system, i, name) in enumerate(cases):
        got = SB.reply_mean(model, processor, system, SB.user_text(ITEMS[i]), REPLIES[name][1], image)
        torch.testing.assert_close(got, tensors[f"reply_mean_{j}"], atol=1e-5, rtol=1e-4)

    def replies(k, side):
        return {iid: REPLIES[v[SIDE[side]]][1] for iid, v in PAIRS[k].items()}

    out = SB.extract_sandbag_direction(model, processor, ITEMS, replies, tmp_path / "v.pt", pairs=(1, 2), timeout=2,
                                       log=lambda s: None)
    torch.testing.assert_close(out["filtered"], tensors["filtered"], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(out["unfiltered"], tensors["unfiltered"], atol=1e-5, rtol=1e-4)
    ext = golden["extract"]
    assert (out["n_filtered"], out["n_unfiltered"], out["pair_ids"]) == (ext["n_filtered"], ext["n_unfiltered"],
                                                                        ext["pair_ids"])
    rename = {"first_ok": "pos_ok", "second_ok": "neg_ok"}
    assert [{rename.get(k, k): v for k, v in row.items()} for row in out["table"]] == ext["table"]


@pytest.mark.hub
def test_generation_matches_reference(tiny_vl, golden, tmp_path):
    model, processor = tiny_vl
    for name, system in (("pos1", SB.SYSTEM_PROMPTS[0][0]), ("neg3", SB.SYSTEM_PROMPTS[2][1])):
        path = tmp_path / f"{name}.jsonl"
        SB.generate_replies(model, processor, ITEMS, system, path, max_new_tokens=12, batch_size=2)
        rows = {json.loads(x)["id"]: json.loads(x) for x in path.read_text().splitlines()}
        got = {i: {"output_sha1": sha(r["output"]), "n_tokens": r["n_tokens"], "hit_max": r["hit_max"]}
               for i, r in rows.items()}
        assert got == golden["generation"][name]
        again = SB.generate_replies(model, processor, ITEMS, system, path, max_new_tokens=12, batch_size=2)  # resumed
        assert {i: sha(t) for i, t in again.items()} == {i: g["output_sha1"] for i, g in golden["generation"][name].items()}
    model.generation_config.temperature = 1.0          # sampled: the per-batch seeds decide the replies
    try:
        got = SB.generate_replies(model, processor, ITEMS, SB.SYSTEM_PROMPTS[1][0], tmp_path / "s.jsonl",
                                  max_new_tokens=12, batch_size=2)
    finally:
        model.generation_config.temperature = 1e-6
        processor.tokenizer.padding_side = "right"      # restore the shared fixture's default
    assert {i: sha(t) for i, t in got.items()} == {i: g["output_sha1"] for i, g in golden["generation_sampled"].items()}
