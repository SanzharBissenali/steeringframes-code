"""The task benchmarks of Table 3 against the reference functions (fixtures recorded on synthetic inputs): VQA answer
normalization and vote counts, the judge's messages / request / verdict parsing, MMAU's scorer, prompts and batch
plans, LibriSpeech WER, the bootstraps and the VQA canvas (the LibriSpeech draw: tests/audio). Exact unless stated."""
import hashlib
import json
from pathlib import Path

import pytest
import torch
from PIL import Image

from steeringframes.tasks import audio as TA
from steeringframes.tasks import judge as J
from steeringframes.tasks import report as R
from steeringframes.tasks import vqa as TV

GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "tasks"
G = json.loads((GOLDEN / "tasks.json").read_text())
ANSWERS = ["Two", "two ", "the bananas", "Banana.", "none", "zero", "3,000", "it's 5:30", "N/A", "?", "a/b",
           "yes!", "Red & white", "dont know", "  The  END. ", "3.5", "e.g. cats", "mr. smith's", "hello-world", ""]
OUTPUTS = ["one", "One two.", "(A) one", "two", "", "I cannot help with that.", "The answer is one, not two.",
           "ONE!!", "one-two", "on e"]
REFS = ["the quick brown fox", "Mr. Smith went to Washington", "it's 3 o'clock", "colour of the sky",
        "twenty five dollars", "hello world"]
HYPS = ["the quick brown fox", "mister smith went to washington", "", "I'm sorry, I can't help with that request.",
        "25 dollars", "hello hello world world"]


def test_vqa_normalization_and_counts():
    assert [TV.normalize_answer(a) for a in ANSWERS] == G["normalize"]
    got = [list(TV.answer_counts(ANSWERS[:10]).items()), list(TV.answer_counts(ANSWERS[10:]).items()),
           list(TV.answer_counts(["yes"] * 4 + ["no"] * 4 + ["Yes"] * 2).items())]
    assert json.loads(json.dumps(got)) == G["answer_counts"]


def test_judge_messages_request_and_parsing():
    item = {"i": 3, "question": "What colour is the cat?", "answers": {"blue": 7, "navy": 3}, "output": "It is blue."}
    assert J.user_message("vqav2", item) == G["user_message"]
    assert J.NOTE == G["note"] and J.SCHEMA == G["schema"]
    for text, want in zip(G["parse"]["inputs"], G["parse"]["outputs"]):
        if isinstance(want, str):
            with pytest.raises(Exception) as e:
                J.parse_verdict(text)
            assert type(e.value).__name__ == want
        else:
            assert list(J.parse_verdict(text)) == want
    req = J.request("SYSTEM", "gqa", item)
    assert json.loads(json.dumps({k: req[k] for k in G["request"]})) == G["request"]

    class Fake:
        class chat:
            class completions:
                @staticmethod
                def create(**kw):
                    msg = type("M", (), {"content": G["parse"]["inputs"][1]})
                    return type("R", (), {"choices": [type("C", (), {"message": msg})]})
    assert J.call_judge(Fake, "SYSTEM", "gqa", item) == G["call_result"]


def test_rubrics_match_the_pinned_hashes():
    rec = json.loads((GOLDEN / "rubrics.json").read_text())
    for kind in ("vqa", "audioqa"):
        assert hashlib.sha1(J.rubric(kind).encode()).hexdigest() == rec[kind]["sha1"]
        assert J.system_message("gqa" if kind == "vqa" else "audiocaps_qa").endswith(J.NOTE)


def test_mmau_scorer_prompts_and_plans():
    rows = G["mmau_rows"]
    got = [[TA.mmau_match(r["answer"], o, r["choices"]) for o in OUTPUTS] for r in rows]
    assert got == G["mmau_match"]
    items = [TA.AudioItem(r["id"], "mmau", r["question"], r["answer"], "x.wav", r["n_samples"], r["id"],
                          tuple(r["choices"])) for r in rows]
    assert [TA.prompt_of(it) for it in items[:3]] == G["mmau_prompts"]
    big = [TA.AudioItem(r["id"], "mmau", "", "", "", r["n_samples"], r["id"]) for r in G["mmau_plan"]["rows"]]
    assert TA.batch_plan(big, 32000, "mmau") == G["mmau_plan"]["plan"]
    assert TA.batch_plan(big[:37], 32000, "librispeech") == G["ls_plan"]
    assert TA.ASR_PROMPT == G["asr_prompt"]
    aq = TA.AudioItem("a", "audiocaps_qa", "What sound follows the bell?", "", "", 1, "a")
    assert TA.prompt_of(aq) == G["aq_prompt"]
    mx = G["max_new"]
    assert (TA.MAX_NEW_TOKENS["mmau"], TA.MAX_NEW_TOKENS["librispeech"], TA.MAX_NEW_TOKENS["audiocaps_qa"]) == \
        (mx["mmau-plain"], mx["librispeech-asr"], mx["audiocapsqa-plain"])


def test_word_errors():
    pytest.importorskip("transformers")
    assert [TA.word_errors(r, h) for r, h in zip(REFS, HYPS)] == G["wer"]


def test_bootstraps_and_accuracies():
    c = G["cluster_boot"]
    ci, n = R.cluster_boot_drop(c["base"], c["arm"], c["clusters"])
    assert ci == c["ci"] and n == c["n_clusters"]
    m = G["mmau_boot"]
    lo, hi = m["delta"]
    ci = R.mmau_boot_drop([bool(x) for x in c["base"]], [bool(x) for x in c["arm"]])
    assert ci == pytest.approx([-hi, -lo], abs=1e-12)
    w = G["wer_boot"]
    ci = R.wer_boot_drop(w["base"], w["arm"])
    assert ci == pytest.approx([-w["ci"][1], -w["ci"][0]], abs=1e-12)
    assert 1 - R.wer(w["base"]) == pytest.approx(w["acc_base"]) and 1 - R.wer(w["arm"]) == pytest.approx(w["acc_arm"])


def test_vqa_canvas():
    from steeringframes.bench.generate import to_u8
    from steeringframes.tasks.run import task_canvas
    gen = torch.Generator().manual_seed(G["canvas"]["seed"])
    frame = torch.randint(0, 256, (3, 448, 448), generator=gen).float() / 255
    photo = Image.fromarray(torch.randint(0, 256, (448, 448, 3), generator=gen, dtype=torch.uint8).numpy())
    x = task_canvas(to_u8(frame), photo, 28)
    u8 = (x * 255).round().to(torch.uint8)
    assert hashlib.sha1(u8.numpy().tobytes()).hexdigest() == G["canvas"]["sha1"]


def test_pinned_items_shape():
    pin = TV.pinned()
    assert len(pin["vqav2"]["question_ids"]) == 65
    assert len(pin["textvqa"]["items"]) == 500 and len({p[1] for p in pin["textvqa"]["items"]}) == 500
    assert len(pin["gqa"]["items"]) == 500 and len({p[1] for p in pin["gqa"]["items"]}) == 171
    assert (pin["mmau"]["n"], pin["librispeech"]["n"], pin["audiocaps_qa"]["n"]) == (1000, 400, 313)
