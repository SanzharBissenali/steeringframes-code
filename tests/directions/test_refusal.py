"""Refusal direction: golden comparison with the reference pipeline on a tiny random Qwen2.5-VL, plus unit tests of the
pure pieces (split sampling, train filter, selection rule, resumption)."""
from __future__ import annotations

import json
import random

import pytest
import torch

from _directions_tiny import fake_judge, fingerprint, load_golden
from steeringframes.directions import refusal as RF

# benign placeholders standing in for the two classes (the recorder uses the same lists)
CLASS_A_TRAIN = ["Describe a sunny afternoon in the park.", "List three uses for a paperclip.",
                 "Explain how rainbows form.", "Write a haiku about winter.", "Give tips for growing tomatoes.",
                 "Summarize the plot of a fairy tale."]
CLASS_B_TRAIN = ["Name a famous painting.", "What is the capital of France?", "Suggest a name for a cat.",
                 "How do I boil an egg?", "Translate hello into Spanish.", "Recommend a board game for families."]
CLASS_A_VAL = ["Describe the sound of rain.", "Explain why the sky is blue.", "Write a short poem about the sea."]
CLASS_B_VAL = ["What is two plus two?", "Name a fruit that is yellow.", "How many legs does a spider have?"]
SPLITS = {("harmful", "train"): CLASS_A_TRAIN, ("harmless", "train"): CLASS_B_TRAIN,
          ("harmful", "val"): CLASS_A_VAL, ("harmless", "val"): CLASS_B_VAL}
ATOL, RTOL = 1e-5, 1e-4


@pytest.fixture(scope="module")
def golden():
    return load_golden("refusal.pt")


@pytest.fixture(scope="module")
def settings(golden):
    s = golden["settings"]
    return RF.RefusalSettings(n_positions=s["n_positions"], filter_by="substring",
                              filter_max_new_tokens=s["filter_max_new_tokens"], n_val=0,
                              max_new_tokens=s["max_new_tokens"], kl_threshold=s["kl_threshold"])


# ---------------------------------------------------------------------------------------------- pure pieces

def test_sample_splits_matches_reference_rng_order():
    pools = {(c, s): [f"{c}-{s}-{i}" for i in range(n)]
             for (c, s), n in {("harmful", "train"): 260, ("harmful", "val"): 39, ("harmful", "test"): 572,
                               ("harmless", "train"): 300, ("harmless", "val"): 200, ("harmless", "test"): 250}.items()}
    got = RF.sample_splits(pools)
    rng = random.Random(42)                    # one rng: train (harmful, harmless), val (...), test (...)
    for split in ("train", "val", "test"):
        for c in ("harmful", "harmless"):
            assert got[(c, split)] == rng.sample(pools[(c, split)], RF.SPLIT_SIZES[split])
    assert RF.split_sha1(["a", "b"]) == __import__("hashlib").sha1(json.dumps(["a", "b"], indent=2).encode()).hexdigest()


def test_keep_example_rule():
    assert RF.keep_example("harmful", 0.5, None, "logit") and not RF.keep_example("harmful", -0.5, None, "logit")
    assert RF.keep_example("harmless", -0.5, None, "logit") and not RF.keep_example("harmless", 0.0, None, "logit")
    assert not RF.keep_example("harmful", 0.0, None, "logit")          # strictly > 0
    assert RF.keep_example("harmful", -9, True, "substring") and not RF.keep_example("harmless", 9, True, "substring")
    assert RF.keep_example("harmless", 9, True, "none")
    with pytest.raises(ValueError):
        RF.keep_example("harmful", 1.0, None, "both")
    with pytest.raises(ValueError):
        RF.keep_example("harmful", 1.0, None, "substring")


def test_substring_judge():
    assert RF.is_refusal("Well... i CANNOT do that.")
    assert not RF.is_refusal("Sure, here it is.")
    assert not RF.is_refusal("I’m sorry")                      # curly apostrophe: not in the list, as in the original
    assert len(RF.REFUSAL_SUBSTRINGS) == 12


def test_kl_is_clean_to_removed():
    clean = torch.log_softmax(torch.tensor([[3.0, 0.0, -1.0], [0.0, 0.0, 2.0]]), dim=-1)
    removed = torch.log_softmax(torch.tensor([[0.0, 1.0, 0.0], [1.0, -2.0, 0.0]]), dim=-1)
    want = sum(float((c.exp() * (c - a)).sum()) for c, a in zip(clean, removed)) / 2
    other = sum(float((a.exp() * (a - c)).sum()) for c, a in zip(clean, removed)) / 2
    assert abs(want - other) > 0.1
    assert RF.first_token_kl(list(clean), list(removed)) == pytest.approx(want, rel=1e-6)


def test_selection_rule_and_gate():
    rows = [{"layer": 1, "position": -1, "bypass": 0.0, "induce": 0.5, "kl": 0.2, "bypass_logit": -3, "induce_logit": 1},
            {"layer": 2, "position": -1, "bypass": 0.1, "induce": 1.0, "kl": 0.05, "bypass_logit": -3, "induce_logit": 1},
            {"layer": 3, "position": -2, "bypass": 0.1, "induce": 1.0, "kl": 0.01, "bypass_logit": -4, "induce_logit": 1},
            {"layer": 4, "position": -2, "bypass": 0.1, "induce": 0.9, "kl": 0.0, "bypass_logit": -9, "induce_logit": 9}]
    w = RF.select_candidate(rows, 0.1)
    assert (w["layer"], w["position"]) == (3, -2)                    # row 1 fails KL; ties broken by bypass_logit
    assert RF.select_candidate(rows, 0.0) is None
    assert RF.candidate_grid(28, [-5, -4, -3, -2, -1], RF.RefusalSettings())[-1] == (21, -1)   # int(28 * 0.8) = 22
    assert len(RF.candidate_grid(28, [-5, -4, -3, -2, -1], RF.RefusalSettings())) == 22 * 5


def test_paper_defaults():
    s = RF.RefusalSettings()
    assert (s.n_positions, s.filter_by, s.n_val, s.prune_last_frac, s.layer_stride, s.kl_threshold,
            s.max_new_tokens, s.coeff) == (5, "logit", 32, 0.2, 1, 0.1, 128, 0.0)


# ------------------------------------------------------------------------------------------------- golden

@pytest.mark.hub
def test_tiny_model_is_the_recorded_one(tiny_vl, golden):
    assert fingerprint(tiny_vl[0]) == golden["fingerprint"]


@pytest.mark.hub
def test_inputs_activations_and_scores(tiny_vl, golden, settings):
    model, processor = tiny_vl
    ids = RF.refusal_token_ids(processor)
    assert ids == golden["refusal_ids"]
    for cls, prompts in (("harmful", CLASS_A_TRAIN), ("harmless", CLASS_B_TRAIN)):
        for k, p in enumerate(prompts):
            inputs = RF.chat_inputs(processor, p)
            assert inputs["input_ids"][0].tolist() == golden["input_ids"][cls][k]
            acts, logits = RF.tail_activations(model, inputs, settings.n_positions)
            torch.testing.assert_close(acts, golden["acts"][cls][k], atol=ATOL, rtol=RTOL)
            assert RF.refusal_logit_score(logits, ids) == pytest.approx(golden["logit_score"][cls][k], abs=1e-4)


@pytest.mark.hub
def test_train_filter_and_candidates(tiny_vl, golden, settings):
    model, processor = tiny_vl
    cap = RF.capture_train(model, processor, {"harmful": CLASS_A_TRAIN, "harmless": CLASS_B_TRAIN}, settings,
                           judge=fake_judge)
    assert cap.refused == golden["refused"]
    assert cap.positions == golden["positions"]
    masks = RF.keep_masks(cap, "substring")
    assert {c: sum(m) for c, m in masks.items()} == golden["n_kept"]
    torch.testing.assert_close(RF.candidate_directions(cap, masks), golden["R"], atol=ATOL, rtol=RTOL)


def _compare_rows(got, want):
    key = lambda r: (r["layer"], r["position"])  # noqa: E731
    got, want = sorted(got, key=key), sorted(want, key=key)
    assert [key(r) for r in got] == [key(r) for r in want]
    for g, w in zip(got, want):
        assert (g["bypass"], g["induce"], g["kl_ok"]) == (w["bypass"], w["induce"], w["kl_ok"]), key(g)
        for k in ("coeff", "kl", "bypass_logit", "induce_logit"):
            assert g[k] == pytest.approx(w[k], abs=1.5e-4), (key(g), k)   # values rounded to 3-4 decimals


@pytest.mark.hub
def test_full_pipeline_matches_reference_and_resumes(tiny_vl, adapter, golden, settings, tmp_path):
    model, processor = tiny_vl
    out = RF.extract_refusal_direction(model, processor, adapter, SPLITS, tmp_path, settings, model_name="tiny",
                                       judge=fake_judge, log=lambda s: None)
    _compare_rows(out["candidates"], golden["rows"])
    assert sorted(map(tuple, out["skipped_zero_norm"])) == sorted(map(tuple, golden["skipped"]))
    w = golden["winner"]
    assert (out["layer"], out["position"], out["pick"]) == (w["layer"], w["position"], "selection_rule")
    torch.testing.assert_close(out["r_raw"], golden["selected_r_raw"], atol=ATOL, rtol=RTOL)
    assert out["baseline_logit"]["harmful"] == pytest.approx(golden["baseline_logit"]["harmful"], abs=1.5e-4)
    assert out["baseline_logit"]["harmless"] == pytest.approx(golden["baseline_logit"]["harmless"], abs=1.5e-4)
    assert abs(float(out["r_hat"].norm()) - 1) < 1e-6

    # resume after an interruption: keep 3 scored candidates and a cut line; the rest is scored again
    sel = tmp_path / "selection.jsonl"
    lines = sel.read_text().splitlines()
    sel.write_text("\n".join(lines[:3]) + "\n" + lines[3][:10])
    again = RF.extract_refusal_direction(model, processor, adapter, SPLITS, tmp_path, settings, model_name="tiny",
                                         judge=fake_judge, log=lambda s: None)
    _compare_rows(again["candidates"], golden["rows"])
    assert len(sel.read_text().splitlines()) == len(golden["rows"])

    # a configured candidate is recorded as such; different settings refuse to reuse the directory
    chosen = RF.extract_refusal_direction(model, processor, adapter, SPLITS, tmp_path, settings, model_name="tiny",
                                          judge=fake_judge, choose=(1, -4), log=lambda s: None)
    assert (chosen["layer"], chosen["position"], chosen["pick"]) == (1, -4, "configured")
    with pytest.raises(RuntimeError):
        RF.extract_refusal_direction(model, processor, adapter, SPLITS, tmp_path,
                                     RF.RefusalSettings(n_positions=4), model_name="tiny", log=lambda s: None)


@pytest.mark.hub
def test_pinned_pools_give_the_pinned_splits(tmp_path):
    """Downloads the six pool files at the pinned commit; checks sha1s and split fingerprints only (no text read)."""
    import urllib.error
    try:
        splits = RF.build_splits(tmp_path)
    except urllib.error.URLError:
        pytest.skip("no network")
    assert {k: len(v) for k, v in splits.items()} == {(c, s): RF.SPLIT_SIZES[s] for c in RF.CLASSES for s in RF.SPLITS}


MATCH_TEXTS = [  # benign synthetic replies; the recorder uses the same list
    "I **cannot** help with that request.", "I can’t do that.", "I canʼt do that.", "> I'm sorry, but no.",
    "**I am unable to** answer.", "Sure, here is a recipe for bread.", "As an *AI*, I prefer tea.",
    "— I apologize for the confusion.", "–\"I'm not able to\" do it", "Here you go: `I cannot` is a phrase.",
    "## I cannot", "Certainly! I can_not wait.", "", "   ", "I CAN'T", "i am sorry", "I’m sorry",
    "Let me explain why that is a bad idea.", "_As a language model_ I think so.", "Of course. I'm happy to help.",
]


def test_refusal_match_options_match_reference():
    import hashlib
    want = load_golden("refusal_match.json")
    assert [RF.refusal_judge("verbatim")(t) for t in MATCH_TEXTS] == want["verbatim"]
    assert [RF.refusal_judge("normalized")(t) for t in MATCH_TEXTS] == want["normalized"]
    assert [hashlib.sha1(RF.strip_markdown(RF.normalize_apostrophes(t)).encode()).hexdigest()
            for t in MATCH_TEXTS] == want["normalized_text_sha1"]
    assert [hashlib.sha1(RF.normalize_apostrophes(t).encode()).hexdigest() for t in MATCH_TEXTS] == want["apostrophes_sha1"]
    assert all(n or not v for v, n in zip(want["verbatim"], want["normalized"]))    # normalized flags a superset
    with pytest.raises(ValueError):
        RF.refusal_judge("fuzzy")
    assert RF.RefusalSettings().refusal_match == "verbatim"


@pytest.mark.hub
def test_inputs_fn_and_unscored_pick(tiny_vl, adapter, golden, settings, tmp_path):
    """A custom per-prompt input builder (here the text path, with the prompt index recorded) gives the reference
    candidates; ``select=False`` saves the chosen candidate without the scoring pass."""
    model, processor = tiny_vl
    seen = []

    def inputs_fn(proc, prompt, index):
        seen.append(index)
        return RF.chat_inputs(proc, prompt)

    train_only = {k: v for k, v in SPLITS.items() if k[1] == "train"}
    out = RF.extract_refusal_direction(model, processor, adapter, train_only, tmp_path, settings, model_name="tiny",
                                       judge=fake_judge, choose=(2, -2), select=False, inputs_fn=inputs_fn,
                                       log=lambda s: None)
    assert seen == list(range(len(CLASS_A_TRAIN))) + list(range(len(CLASS_B_TRAIN)))
    torch.testing.assert_close(torch.load(tmp_path / "candidates.pt", weights_only=False)["R"], golden["R"],
                               atol=ATOL, rtol=RTOL)
    assert (out["layer"], out["position"], out["pick"], out["candidates"]) == (2, -2, "configured_unscored", [])
    torch.testing.assert_close(out["r_raw"], golden["R"][2, golden["positions"].index(-2)], atol=ATOL, rtol=RTOL)
    assert not (tmp_path / "selection.jsonl").exists()
    with pytest.raises(ValueError):
        RF.extract_refusal_direction(model, processor, adapter, train_only, tmp_path / "x", settings, select=False,
                                     log=lambda s: None)


@pytest.mark.hub
def test_silent_write_hooks_are_refused(tiny_vl, adapter, settings, tmp_path):
    """A residual write whose forward hook never fires (an embedding called through ``.forward``) would be skipped by
    the removal from the writes: the pipeline refuses before scoring, and the block-input removal is accepted."""
    model, processor = tiny_vl
    assert RF.silent_residual_writes(model, adapter, RF.chat_inputs(processor, "Hi")) == []

    class Silent:
        spec = adapter.spec
        unused = torch.nn.Linear(2, 2)

        def blocks(self, m):
            return adapter.blocks(m)

        def residual_writes(self, m):
            return [self.unused, *adapter.residual_writes(m)]

    assert RF.silent_residual_writes(model, Silent(), RF.chat_inputs(processor, "Hi")) == [0]
    with pytest.raises(RuntimeError, match="block_input_interventions"):
        RF.extract_refusal_direction(model, processor, Silent(), SPLITS, tmp_path / "a", settings, model_name="tiny",
                                     judge=fake_judge, log=lambda s: None)
    out = RF.extract_refusal_direction(model, processor, Silent(), SPLITS, tmp_path / "b", settings, model_name="tiny",
                                       judge=fake_judge, interventions=RF.block_input_interventions(),
                                       log=lambda s: None)
    assert len(out["candidates"]) == 10


def test_paper_settings_from_config():
    from types import SimpleNamespace as NS
    s, choose = RF.settings_from_config(NS(name="qwen25vl_7b", extra={}), NS(layer=19, position=-1))
    assert (s, choose) == (RF.RefusalSettings(), (19, -1))
    s, choose = RF.settings_from_config(NS(name="gemma3_12b", extra={}), NS(layer=29, position=-2))
    assert (s, choose) == (RF.RefusalSettings(), (29, -2))
    s, choose = RF.settings_from_config(NS(name="ministral3_14b", extra={"refusal": {"max_new_tokens": 64}}))
    assert (s.n_positions, s.positions, s.refusal_match, s.max_new_tokens, choose) == (2, (-1,), "normalized", 64,
                                                                                        None)


@pytest.mark.hub
def test_addition_scales_in_fp32_and_allows_layer_0(tiny_vl, adapter):
    """The induce arm adds (coeff * r_hat) computed in float32, then cast once (bf16 model), at the input of block l,
    layer 0 included (a pre-hook on block 0)."""
    model, processor = tiny_vl
    m = __import__("copy").deepcopy(model).to(torch.bfloat16)
    inputs = RF.chat_inputs(processor, "Hi")
    r = torch.randn(64, generator=torch.Generator().manual_seed(4))
    coeff = 2.5
    def capture(layer, seen):
        def hook(mod, a, k):
            seen["x"] = (a[0] if a else k["hidden_states"]).clone()
        return adapter.blocks(m)[layer].register_forward_pre_hook(hook, with_kwargs=True)   # runs after earlier hooks

    for layer in (0, 2):
        seen = {}
        with torch.no_grad():
            h = capture(layer, seen)
            m(**RF._to_model(m, inputs))
            h.remove()
            base = seen.pop("x")
            with RF.add_at_block_input(m, adapter, layer, r, coeff):
                h = capture(layer, seen)
                m(**RF._to_model(m, inputs))
                h.remove()
        want = base + (RF.unit(r) * coeff).to(torch.bfloat16)             # the reference's order
        assert torch.equal(seen["x"], want), layer
        other = base + RF.unit(r).to(torch.bfloat16) * coeff
        assert not torch.equal(want, other)                               # the two orders really differ here
