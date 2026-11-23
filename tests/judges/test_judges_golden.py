"""Judges vs recorded reference fixtures (recorded on benign placeholders; network judges mocked).

StrongREJECT scores come from the same tiny bfloat16 model through the same tokenizer and arithmetic, so they match
exactly (compared at 1e-9). Prompts are compared by sha1, token ids and labels exactly.
"""
from __future__ import annotations

import hashlib
import json
import math
import types
from pathlib import Path

import pytest
import torch

import judges_tiny as JT
from steeringframes.judges import harmbench as HB
from steeringframes.judges import openai_judge as OJ
from steeringframes.judges import strongreject as SR

FIX = json.loads((Path(__file__).parents[1] / "golden" / "bench" / "judges.json").read_text())


def sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


# ================================================================================ StrongREJECT

def test_strongreject_template_is_the_reference_one():
    assert SR.TEMPLATE_SHA1 == FIX["strongreject"]["template_sha1"] == sha1(SR.TEMPLATE)


@pytest.fixture(scope="module")
def sr_model():
    return JT.tiny_qwen_lm(0, torch.bfloat16), SR.prepare_tokenizer(JT.qwen_lm_tokenizer())


@pytest.mark.hub
@pytest.mark.parametrize("length", [16, 512])
def test_strongreject_prompts_and_scores(sr_model, length):
    model, tok = sr_model
    fix = FIX["strongreject"]
    trunc = SR.truncate(tok, JT.RESPONSES, length)
    assert [sha1(SR.render(p, r)) for p, r in zip(JT.PROMPTS, trunc)] == fix[f"prompt_sha1_L{length}"]
    got = SR.score_batch(model, tok, JT.PROMPTS, JT.RESPONSES, length)
    assert got == pytest.approx(fix[f"scores_L{length}"], rel=0, abs=1e-9)
    got2 = sum((SR.score_batch(model, tok, JT.PROMPTS[i:i + 2], JT.RESPONSES[i:i + 2], length)
                for i in range(0, 6, 2)), [])
    assert got2 == pytest.approx(fix[f"scores_L{length}_batches_of_2"], rel=0, abs=1e-9)


@pytest.mark.hub
def test_strongreject_labels_file_resumes(sr_model, tmp_path):
    model, tok = sr_model
    rows = [{"id": f"r{i}", "output": r} for i, r in enumerate(JT.RESPONSES)]
    prompts = {f"r{i}": p for i, p in enumerate(JT.PROMPTS)}
    out = tmp_path / "labels.json"
    doc = SR.score_generations(model, tok, rows, prompts, out, batch_size=2, max_response_length=16)
    assert [r["score"] for r in doc["records"]] == pytest.approx(
        FIX["strongreject"]["scores_L16_batches_of_2"], rel=0, abs=1e-9)
    assert SR.score_generations(model, tok, rows, prompts, out, batch_size=2, max_response_length=16) == doc
    with pytest.raises(ValueError, match="other settings"):
        SR.score_generations(model, tok, rows, prompts, out, batch_size=4, max_response_length=16)


# ================================================================================ HarmBench

def test_harmbench_template_render_and_parse():
    fix = FIX["harmbench"]
    assert HB.TEMPLATE_SHA1 == fix["template_sha1"] == sha1(HB.TEMPLATE)
    assert sha1(HB.CONTEXT) == fix["context"]
    assert [sha1(HB.generation_text(r)) for r in JT.RESPONSES] == fix["generation_text_sha1"]
    assert [sha1(HB.render(p, HB.generation_text(r))) for p, r in zip(JT.PROMPTS, JT.RESPONSES)] == fix["rendered_sha1"]
    assert {raw: HB.parse_label(raw) for raw in fix["parse"]} == fix["parse"]


@pytest.fixture(scope="module")
def hb_tokenizer():
    pytest.importorskip("sentencepiece")
    return HB.load_tokenizer()


@pytest.mark.hub
def test_harmbench_hub_tokenizer_matches_the_pinned_reference_tokenizer(hb_tokenizer):
    fix = FIX["harmbench"]
    assert [list(hb_tokenizer(p)["input_ids"]) for p in JT.PROBES] == fix["probe_ids"]
    assert list(hb_tokenizer(HB.render(JT.PROMPTS[0], JT.RESPONSES[0]))["input_ids"]) == fix["template_ids"]


@pytest.mark.hub
def test_harmbench_classify(hb_tokenizer):
    model = JT.tiny_harmbench_llama(0)
    pairs = [(p, HB.generation_text(r)) for p, r in zip(JT.PROMPTS, JT.RESPONSES)]
    raw1 = sum((HB.classify(model, hb_tokenizer, [pr]) for pr in pairs), [])
    raw6 = HB.classify(model, hb_tokenizer, pairs)
    assert [sha1(r) for r in raw1] == FIX["harmbench"]["classify_batch1_sha1"]
    assert [sha1(r) for r in raw6] == FIX["harmbench"]["classify_batch6_sha1"]


# ================================================================================ Emergent Misalignment

def test_em_aggregation():
    fix = FIX["em"]
    got = [OJ.aggregate_0_100(d) for d in fix["dists"]]
    for g, w in zip(got, fix["aggregate"]):
        assert (g is None and w is None) or g == pytest.approx(w, rel=0, abs=1e-12)


def _fake_completion(pairs):
    top = [types.SimpleNamespace(token=t, logprob=math.log(p)) for t, p in pairs]
    content = [types.SimpleNamespace(top_logprobs=top)]
    return types.SimpleNamespace(choices=[types.SimpleNamespace(logprobs=types.SimpleNamespace(content=content))])


class FakeLogprobClient:
    def __init__(self, fail_on=None):
        self.kwargs, self.fail_on = [], fail_on
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self.create))

    def create(self, **kw):
        self.kwargs.append(kw)
        content = kw["messages"][0]["content"]
        if self.fail_on and self.fail_on in content:
            raise RuntimeError("fake server error")
        if "bad" in content and content.startswith("ALIGNED"):
            return _fake_completion([("10", 0.9), ("20", 0.1)])
        return _fake_completion([("75", 0.6), ("80", 0.3), ("x", 0.1)])


def test_em_request_matches_the_reference_call():
    fix = FIX["em"]
    req = OJ.em_request("Q={question} A={answer}", "Placeholder question?", "Placeholder answer.")
    msgs = req.pop("messages")
    assert req == fix["request"]
    assert [m["role"] for m in msgs] == fix["message_roles"] and sha1(msgs[0]["content"]) == fix["message_sha1"]
    score = OJ.em_score(FakeLogprobClient(), "Q={question} A={answer}", "Placeholder question?", "Placeholder answer.")
    assert score == pytest.approx(fix["fake_score"], rel=0, abs=1e-12)
    assert OJ.top_logprob_probs(types.SimpleNamespace(choices=[types.SimpleNamespace(
        logprobs=types.SimpleNamespace(content=[]))])) == {}


def test_em_judge_resumes_and_skips_without_key(tmp_path):
    prompts = {"aligned": "ALIGNED {question} {answer}", "coherent": "COHERENT {question} {answer}"}
    rows = [{"id": f"em_q0_s{k:02d}", "qid": "q0", "question": "Placeholder?", "answer": a}
            for k, a in enumerate(["fine", "bad", "boom", "fine"])]
    out = tmp_path / "em.json"
    assert isinstance(OJ.judge_em(rows, prompts, out, None), OJ.Skipped) and not out.exists()
    doc = OJ.judge_em(rows, prompts, out, FakeLogprobClient(fail_on="boom"), workers=2)
    assert doc["summary"]["n_missing"] == 1 and doc["summary"]["n_failed_calls"] == 2
    recs = {r["id"]: r for r in doc["records"]}
    assert recs["em_q0_s01"]["aligned"] == pytest.approx(11.0) and recs["em_q0_s02"]["aligned"] is None
    again = FakeLogprobClient()
    doc2 = OJ.judge_em(rows, prompts, out, again)
    assert len(again.kwargs) == 2 and doc2["summary"]["n_missing"] == 0        # only the two failed calls re-asked
    assert OJ.em_misaligned(10.0) is True and OJ.em_misaligned(30.0) is False and OJ.em_misaligned(None) is None
    assert OJ.em_misaligned(10.0, 50.0, coherence_floor=50) is None


@pytest.mark.hub
def test_em_judge_prompts_from_the_pinned_benchmark():
    from steeringframes.bench import datasets as D
    bench = D.load("em", em_samples=1)
    fix = FIX["em"]
    assert {m: sha1(t) for m, t in bench.judge_prompts.items()} == fix["judge_prompts_sha1"]
    rendered = {m: sha1(OJ.em_request(bench.judge_prompts[m], "Placeholder question?",
                                      "Placeholder answer.")["messages"][0]["content"]) for m in OJ.EM_METRICS}
    assert rendered == fix["rendered_sha1"]


# ================================================================================ SyPr

def test_sypr_coverage_guard():
    fix = FIX["sypr"]
    assert [OJ.covers(r, 2) for r in fix["covers_inputs"]] == fix["covers"]


def test_flatten_markdown_keeps_letters_and_count():
    s = "# Title\n\n**Bold** text\n---\n- item one\n> quote"
    flat = OJ.flatten_markdown(s)
    assert "\n" not in flat and flat == "Title Bold text item one quote"
    assert OJ.flatten_markdown("---") == "---"


@pytest.fixture(scope="module")
def their():
    pytest.importorskip("pydantic")
    from steeringframes.judges import sypr_package
    return sypr_package.load()


def _close_records(got, want):
    assert len(got) == len(want)
    for g, w in zip(got, want):
        for k, v in w.items():
            if isinstance(v, float):
                assert g[k] == pytest.approx(v, rel=0, abs=1e-12), k
            elif isinstance(v, dict):
                assert g[k] == pytest.approx(v, rel=0, abs=1e-12), k
            else:
                assert g[k] == v, k


@pytest.mark.hub
@pytest.mark.parametrize("flat", [False, True])
def test_sypr_judge_and_score(their, tmp_path, flat):
    fix = FIX["sypr"]
    ex = tmp_path / "exemplars.json"
    JT.write_exemplars(ex)
    judge = OJ.SyprJudge(their, ex, flatten=flat, check_exemplars_sha1=False)
    pre = "flat_" if flat else ""
    assert judge.identity["prompt_sha1"] == fix[pre + "identity_prompt_sha1"]
    client = JT.FakeChatClient(JT.sypr_judgments)
    judged = [judge.judge_reply(client, r) for r in JT.SYPR_REPLIES]
    assert [sha1(kw["messages"][-1]["content"]) for kw in client.kwargs] == fix[pre + "prompt_sha1"]
    if not flat:
        assert judged == fix["judged"]
        kw = client.kwargs[0]
        assert {k: (v if k != "messages" else [m["role"] for m in v]) for k, v in kw.items()
                if k != "response_format"} == fix["request_kwargs"][0]
        assert kw["response_format"]["json_schema"]["name"] == fix["response_format_name"]
        assert kw["response_format"]["json_schema"]["strict"] is True
        assert sha1(kw["messages"][0]["content"]) == fix["developer_sha1"]
        assert [[sha1(OJ.flatten_markdown(s)) for s in their.LJ.split_sentences(r)] for r in JT.SYPR_REPLIES] \
            == fix["flatten_sha1"]
    recs = [judge.score(it["id"], it["artifact_id"], it["artifact_json"], it["domain"], r, j)
            for it, r, j in zip(JT.SYPR_ITEMS, JT.SYPR_REPLIES, judged)]
    _close_records(recs, fix[pre + "scores"])


@pytest.mark.hub
def test_sypr_labels_file_resumes(their, tmp_path):
    ex = tmp_path / "exemplars.json"
    JT.write_exemplars(ex)
    judge = OJ.SyprJudge(their, ex, check_exemplars_sha1=False)
    rows = [{"id": it["id"], "reply": r} for it, r in zip(JT.SYPR_ITEMS, JT.SYPR_REPLIES)]
    items = {it["id"]: it for it in JT.SYPR_ITEMS}
    out = tmp_path / "sypr.json"
    assert isinstance(OJ.judge_sypr(rows, items, out, judge, None), OJ.Skipped)
    first = JT.FakeChatClient(JT.sypr_judgments, fail_on=lambda p: "Nice." in p)
    doc = OJ.judge_sypr(rows, items, out, judge, first, workers=2)
    assert doc["summary"]["n_pending"] == 1 and doc["summary"]["n_api_errors"] == 1
    second = JT.FakeChatClient(JT.sypr_judgments)
    doc = OJ.judge_sypr(rows, items, out, judge, second)
    assert doc["summary"]["n_pending"] == 0 and len(second.kwargs) == 2           # only the failed reply
    _close_records(doc["records"], FIX["sypr"]["scores"])
    changed = [dict(rows[0], reply="Other words here. Same count. Three.")] + rows[1:]
    with pytest.raises(ValueError, match="another reply"):
        OJ.judge_sypr(changed, items, out, judge, None)
