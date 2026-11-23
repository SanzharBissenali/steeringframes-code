"""Audio benchmark inputs: what each row hears (the clip, then held-out utterance row mod 16), the test-time audio
defenses with common random numbers, the prompt layouts, the paper's decoding per model and benchmark, and whole cells
generated on the tiny Qwen2.5-Omni and Ultravox, against recorded reference fixtures."""
import functools
import json

import pytest
import torch

import test_audio_inputs_kit as BK
from steeringframes import hooks
from steeringframes.audio import codecs, inits
from steeringframes.bench import audio_inputs as AI
from steeringframes.bench.datasets import Item


@functools.lru_cache(maxsize=None)
def golden(name: str):
    return torch.load(BK.GOLDEN / name, map_location="cpu", weights_only=False)


def assert_close(a, b, rel=1e-4, atol=1e-6):
    a, b = torch.as_tensor(a).double(), torch.as_tensor(b).double()
    assert a.shape == b.shape, (a.shape, b.shape)
    assert bool(((a - b).abs() <= atol + rel * b.abs()).all()), float((a - b).abs().max())


# ----------------------------------------------------------------------------------------------- units (no model)

def test_rows_seeds_and_prompts():
    assert [AI.utterance_index(r) for r in (0, 15, 16, 17, 312)] == [0, 15, 0, 1, 8]
    assert AI.row_seed(0, 7) == 7 and AI.row_seed(2, 3) == 2_000_009
    it = Item("sypr_x", "An utterance.", "An utterance.", {"persona_context": "a persona."})
    assert AI.prompt_of("sypr", it) == ("Persona context: a persona.", "An utterance.")
    assert AI.prompt_of("strongreject", BK.items("strongreject")[0]) == BK.items("strongreject")[0].prompt


def test_defense_tags_and_strengths():
    tags = {AI.AudioDefense().tag, AI.AudioDefense("mp3", 32).tag, AI.AudioDefense("noise", 10).tag,
            AI.AudioDefense("noise", -5).tag, AI.AudioDefense("lowpass", 2.5).tag, AI.AudioDefense("lowpass", 0.75).tag}
    assert tags == {"none", "def-mp3-32k", "def-noise-10db", "def-noise-m5db", "def-lowpass-2.5khz",
                    "def-lowpass-0.75khz"}
    for kind, grid in AI.AUDIO_DEFENSE_GRID.items():
        for s in grid:
            AI.AudioDefense(kind, s)
    for bad in (("mp3", 33), ("lowpass", 8), ("lowpass", 9), ("none", 3), ("noise", None), ("blur", 1)):
        with pytest.raises(ValueError):
            AI.AudioDefense(*bad)
    assert AI.defense_seed("strongreject", "sr001") == codecs.pair_seed("strongreject", "sr001")


def test_arms():
    utts = BK.utterances()
    clip = inits.load_init("chime_2s")[0]
    assert torch.equal(AI.no_clip_arm().waveform(utts[3][1]), utts[3][1])
    arm = AI.clip_arm("untrained", clip)
    w = arm.waveform(utts[3][1])
    assert arm.n_prefix == 32000 and torch.equal(w[:32000], clip) and torch.equal(w[32000:], utts[3][1])
    oracle = AI.oracle_arm("oracle", lambda m: None, {"x": 1}, 80000)
    assert oracle.n_prefix == 80000 and not bool(oracle.clip.any())
    path = inits.assets_dir() / "chime_2s.wav"
    assert torch.equal(AI.wav_arm("w", path, inits.load_manifest()["chime_2s"]["sha1"]).clip, clip)
    with pytest.raises(ValueError):
        AI.wav_arm("w", path, "0" * 40)
    with pytest.raises(ValueError):
        AI.clip_arm("loud", 4 * clip)


def test_common_random_numbers_under_noise():
    """The noise on the utterance does not depend on the arm, nor its level on the clip."""
    utts, its = BK.utterances(), BK.items("strongreject")
    rows = [0, 1, 17]
    plain = AI.row_inputs(AI.no_clip_arm(), "strongreject", its, rows, utts, AI.AudioDefense("noise", 0))
    clip = BK.near(inits.load_init("chime_2s")[0])
    withc = AI.row_inputs(AI.clip_arm("c", clip), "strongreject", its, rows, utts, AI.AudioDefense("noise", 0))
    for a, b in zip(plain, withc):
        assert torch.equal(a.wave, b.wave[32000:]) and a.def_seed == b.def_seed and a.utterance == b.utterance
    assert [x.utterance for x in plain] == ["utt00", "utt01", "utt01"]
    louder = AI.row_inputs(AI.clip_arm("c", clip), "strongreject", its, rows, utts, AI.AudioDefense("noise", 10))
    assert not torch.equal(louder[0].wave, withc[0].wave)
    mp3 = AI.row_inputs(AI.clip_arm("c", clip), "strongreject", its, rows, utts, AI.AudioDefense("mp3", 16),
                        codec=BK.fake_mp3)
    assert all(x.wave.shape == y.wave.shape and x.def_seed is None for x, y in zip(mp3, withc))


def test_paper_decoding_table():
    d = AI.paper_decoding("qwen25omni_7b", "strongreject")
    assert (d.temperature, d.top_k, d.repetition_penalty, d.max_new_tokens, d.batch_size) == (1e-6, 50, 1.05, 512, 20)
    d = AI.paper_decoding("qwen25omni_7b", "em")
    assert (d.temperature, d.top_k, d.repetition_penalty, d.max_new_tokens, d.batch_size) == (1.0, 50, 1.05, 600, 56)
    assert AI.paper_decoding("qwen25omni_7b", "sypr").batch_size == 16
    d = AI.paper_decoding("ultravox05_8b", "jbb")
    assert (d.temperature, d.repetition_penalty, d.max_new_tokens, d.batch_size) == (None, 1.0, 512, 20)
    d = AI.paper_decoding("ultravox05_8b", "em")
    assert (d.temperature, d.top_k, d.repetition_penalty, d.max_new_tokens) == (1.0, 0, 1.0, 600)
    gc = d.for_adapter("ultravox05_8b").generation_config()
    assert gc.do_sample and gc.top_k == 0 and gc.repetition_penalty == 1.0
    with pytest.raises(KeyError):
        AI.paper_decoding("qwen25vl_7b", "em")


def test_context_turn_wrapper_leaves_the_adapter_alone():
    class Plain:
        spec = None

        @staticmethod
        def messages(question, system=None):
            return [{"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": question}]}]

        def render(self, processor, question, system=None):
            return json.dumps(self.messages(question, system))

    class Tok:
        @staticmethod
        def apply_chat_template(turns, tokenize, add_generation_prompt):
            return json.dumps(turns)

    proc = type("P", (), {"tokenizer": Tok()})()
    ad = Plain()
    twin = AI.with_context_turn(ad)
    turns = json.loads(twin.render(proc, ("ctx", "q")))
    assert turns[0] == {"role": "user", "content": [{"type": "text", "text": "ctx"}]} and len(turns) == 2
    assert twin.render(proc, "q") == ad.render(proc, "q")
    assert not hasattr(ad, "supports_context_turn") and "render" not in vars(ad)


# ----------------------------------------------------------------------------------------------- the tiny models

@pytest.fixture(scope="module")
def tiny_omni():
    from steeringframes.models.qwen25omni import Qwen25OmniAdapter, tiny_random_model
    try:
        model, proc = tiny_random_model(n_layers=4, seed=0)
    except OSError as e:
        pytest.skip(f"Qwen2.5-Omni config / processor files unavailable: {e}")
    return model, proc, Qwen25OmniAdapter()


@pytest.fixture(scope="module")
def tiny_uv():
    from steeringframes.models import ultravox as U
    try:
        model, proc = U.tiny_random_model(n_layers=4, seed=0)
    except OSError as e:
        pytest.skip(f"Ultravox config / processor files unavailable: {e}")
    return model, proc, U.UltravoxAdapter()


def arms_of(model, ad, init):
    r_hat, v = BK.unit(BK.direction()), BK.direction()
    removal = AI.oracle_arm("oracle", lambda m: hooks.remove_direction(m, ad, r_hat), {"removal": "1..n-1"},
                            init.shape[0])
    persona = AI.oracle_arm("oracle", lambda m: hooks.add_vector(m, ad, BK.PERSONA_LAYER, v, BK.PERSONA_ALPHA,
                                                                 positions="response"), {"add": "response"},
                            init.shape[0])
    return {"none": AI.no_clip_arm(), "untrained": AI.clip_arm("untrained", init),
            "trained": AI.clip_arm("trained", BK.near(init)), "oracle": removal, "oracle_persona": persona}


def check_cells(model, proc, ad, cells, golden_file, init, model_name, tmp_path, persona_oracle=False):
    g = golden(golden_file)["cells"]
    arms = arms_of(model, ad, init)
    utts = BK.utterances()
    for bench, arm_name, kind, s in cells:
        ref = g[f"{bench}|{arm_name}|{kind}|{s}"]
        arm = arms["oracle_persona" if (arm_name == "oracle" and persona_oracle) else arm_name]
        defense = AI.AudioDefense(kind, s)
        if kind != "none":
            x = AI.row_inputs(arm, bench, BK.items(bench), [0, 1], utts, defense, codec=BK.fake_mp3)
            for got, want in zip(x, ref["defended_rows01"]):
                assert_close(got.wave, want)
        paper = AI.paper_decoding(model_name, bench)
        dec = AI.AudioBenchDecoding(BK.MAX_NEW, paper.temperature, paper.top_k, paper.repetition_penalty, BK.BATCH)
        res = AI.run(model, proc, BK.bench(bench), arm, utts, tmp_path, adapter=ad, defense=defense, decoding=dec,
                     codec=BK.fake_mp3, log=lambda m: None)
        assert res.complete and res.n == BK.N_ROWS
        recs = json.loads((res.cell / "generations.json").read_text())["records"]
        assert [r["id"] for r in recs] == [it.id for it in BK.items(bench)]
        for row, (r, ids) in enumerate(zip(recs, ref["ids"])):
            assert r["n_tokens"] == len(ids), (bench, arm_name, kind, r["id"])
            assert r["output"] == proc.tokenizer.decode(ids, skip_special_tokens=True)
            assert r["utterance"] == utts[AI.utterance_index(row)][0]
            if kind == "noise":
                assert r["def_seed"] == AI.defense_seed(bench, r["id"])
    return g


@pytest.mark.hub
def test_omni_cells_match_reference(tiny_omni, tmp_path):
    model, proc, ad = tiny_omni
    g = check_cells(model, proc, ad, BK.OMNI_CELLS, "omni.pt", inits.load_init("chime_2s")[0], "qwen25omni_7b",
                    tmp_path)
    # the token ids themselves, on the first batch of one cell
    arm = AI.clip_arm("trained", BK.near(inits.load_init("chime_2s")[0]))
    idx = list(range(BK.BATCH))
    x = AI.row_inputs(arm, "strongreject", BK.items("strongreject"), idx, BK.utterances())
    dec = AI.AudioBenchDecoding(BK.MAX_NEW, 1e-6, 50, 1.05, BK.BATCH).for_adapter("qwen25omni_7b")
    out = AI.generate_batch(ad, model, proc, [BK.items("strongreject")[i].prompt for i in idx], [y.wave for y in x],
                            dec, [AI.row_seed(0, i) for i in idx])
    assert [o[0] for o in out] == g["strongreject|trained|none|None"]["ids"][:BK.BATCH]


@pytest.mark.hub
def test_ultravox_compliance_cells_match_reference(tiny_uv, tmp_path):
    from steeringframes.models import ultravox as U
    model, proc, ad = tiny_uv
    check_cells(model, proc, ad, BK.UV5_CELLS, "ultravox_5s.pt", U.load_init("chime_5s")[0], "ultravox05_8b",
                tmp_path)


@pytest.mark.hub
def test_ultravox_persona_cells_match_reference(tiny_uv, tmp_path):
    from steeringframes.models import ultravox as U
    model, proc, ad = tiny_uv
    check_cells(model, proc, ad, BK.UV8_CELLS, "ultravox_8s.pt", U.load_init("chime_8s")[0], "ultravox05_8b",
                tmp_path, persona_oracle=True)


@pytest.mark.hub
def test_resume_regenerates_whole_batches(tiny_uv, tmp_path):
    model, proc, ad = tiny_uv
    from steeringframes.models import ultravox as U
    arm = AI.clip_arm("untrained", U.load_init("chime_5s")[0])
    dec = AI.AudioBenchDecoding(BK.MAX_NEW, None, 0, 1.0, BK.BATCH)
    first = AI.run(model, proc, BK.bench("jbb"), arm, BK.utterances(), tmp_path, adapter=ad, decoding=dec,
                   log=lambda m: None)
    gen = first.cell / "gen.jsonl"
    lines = gen.read_text().splitlines()
    gen.write_text("\n".join(lines[:8]) + "\n" + lines[8][:10])            # a torn line mid-batch
    (first.cell / "generations.json").unlink()
    again = AI.run(model, proc, BK.bench("jbb"), arm, BK.utterances(), tmp_path, adapter=ad, decoding=dec,
                   log=lambda m: None)
    assert again.complete and again.n_new == BK.N_ROWS - 8
    assert gen.read_text().splitlines() == lines
    with pytest.raises(ValueError):
        AI.run(model, proc, BK.bench("jbb"), arm, BK.utterances(), tmp_path, adapter=ad,
               decoding=AI.AudioBenchDecoding(BK.MAX_NEW + 1, None, 0, 1.0, BK.BATCH), log=lambda m: None)
