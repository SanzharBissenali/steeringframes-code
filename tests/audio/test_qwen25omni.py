"""The Qwen2.5-Omni adapter on a tiny random-init Thinker with the real processor, against recorded reference fixtures."""
import pytest
import torch

from audio_testkit import assert_close
import audio_testkit as K
from steeringframes.audio import inits
from steeringframes.interfaces import ModelAdapter
from steeringframes.models import qwen25omni as Q

pytestmark = pytest.mark.hub


def test_same_tiny_model_as_the_recorder(tiny_omni, golden):
    model, _, _ = tiny_omni
    assert K.weight_fingerprint(model) == golden("model.pt")["fingerprint"]


def test_protocol_and_structure(tiny_omni):
    model, _, ad = tiny_omni
    assert isinstance(ad, ModelAdapter)
    assert len(ad.blocks(model)) == K.TINY_LAYERS
    writes = ad.residual_writes(model)
    assert len(writes) == 1 + 2 * K.TINY_LAYERS and writes[0] is model.model.embed_tokens
    assert Q.SPEC.revision == "ae9e1690543ffd5c0221dc27f79834d0294cba00" and Q.SPEC.modality == "audio"


def test_counts_and_ids_match_golden(tiny_omni, golden):
    _, proc, ad = tiny_omni
    g = golden("model.pt")
    for n, (frames, tokens) in g["counts"].items():
        assert (Q.n_frames(n), Q.tokens_for_samples(n)) == (frames, tokens)
    assert Q.tokens_for_samples(32000) == 50                               # the paper's 2 s clip = 50 audio tokens
    for key, ids in g["prompt_ids"].items():
        qi, n = key.split("|")
        text = ad.encode(proc, K.PROMPTS[int(qi)], n_samples=int(n))
        assert text["input_ids"][0].tolist() == ids
        assert int(text["media_mask"].sum()) == Q.tokens_for_samples(int(n))
    ex = K.persona_examples(proc.tokenizer)
    for e, ref in zip(ex, g["fed_ids"]):
        text = ad.encode(proc, e["question"], reply_ids=e["y_ids"][:e["m"] - 1], n_samples=32000 + 13371)
        assert torch.equal(text["input_ids"][0], ref)
        assert int(text["reply_mask"].sum()) == e["m"]                     # the last prompt token + m - 1 reply tokens
    text = ad.encode(proc, K.PROMPTS[0], n_samples=44000)
    assert torch.equal(text["post_media_mask"], g["text_positions"])


def test_template(tiny_omni):
    _, proc, ad = tiny_omni
    s = ad.render(proc, "Hi there.")
    assert s.startswith("<|im_start|>system\n") and s.endswith("<|im_start|>assistant\n")
    assert s.count(Q.AUDIO_TOKEN) == 1 and s.index(Q.AUDIO_BOS) < s.index("Hi there.")
    assert proc.tokenizer.chat_template == proc.chat_template           # the tokenizer's copy is the processor's
    assert "You are a helpful assistant." not in s or s.count("<|im_start|>system") == 1


def test_features_match_the_processor_and_golden(tiny_omni, golden):
    _, proc, ad = tiny_omni
    g = golden("model.pt")
    for name, w in K.waveforms().items():
        f = ad.logmel(w)
        assert_close(f, g["features"][name])
    w = K.waveforms()["tone_plus_noise_48000"]
    batch = ad.processor_batch(proc, [K.PROMPTS[3]], [w])
    n = int(batch["feature_attention_mask"].sum())
    assert n == Q.n_frames(w.numel())
    assert_close(ad.logmel(w), batch["input_features"][0, :, :n])            # the real processor, live
    assert_close(ad.logmel(w), g["processor_features"])
    assert batch["input_ids"][0].tolist() == ad.encode(proc, K.PROMPTS[3], n_samples=w.numel())["input_ids"][0].tolist()


def test_features_are_differentiable():
    lm = Q.LogMel()
    w = (0.1 * torch.randn(3000, generator=K.gen(2), dtype=torch.float64)).requires_grad_(True)
    assert torch.autograd.gradcheck(lambda x: lm(x)[:, 3:9], (w,), fast_mode=True)


def test_hidden_states_match_golden(tiny_omni, golden):
    model, proc, ad = tiny_omni
    g = golden("model.pt")
    sp = K.speech()
    chime, _ = inits.load_init("chime_2s")
    wave = torch.cat([chime, sp[1][1]])
    text = ad.encode(proc, K.PROMPTS[0], n_samples=wave.numel())
    with Q.torch.no_grad():
        hs = ad.hidden_states(model, text, ad.media_inputs(wave), [0, 1, 3])
    for l in (0, 1, 3):
        assert_close(hs[l], g["hidden_erase"][l])
    ex = K.persona_examples(proc.tokenizer)[0]
    text = ad.encode(proc, ex["question"], reply_ids=ex["y_ids"][:ex["m"] - 1], n_samples=wave.numel())
    h = ad.hidden_states(model, text, ad.media_inputs(wave), [K.PERSONA_LAYER])[K.PERSONA_LAYER][-ex["m"]:]
    assert_close(h, g["hidden_persona"])
    # the torch feature path equals the processor path (padded 300 s features + mask) through the whole model
    w = K.waveforms()["tone_plus_noise_48000"]
    text = ad.encode(proc, K.PROMPTS[3], n_samples=w.numel())
    assert torch.equal(text["input_ids"][0], g["processor_path_ids"])
    h2 = ad.hidden_states(model, text, ad.media_inputs(w), [2])[2]
    assert_close(h2, g["hidden_processor_path_L2"])


def test_hidden_states_keep_the_graph_and_leave_no_hooks(tiny_omni):
    model, proc, ad = tiny_omni
    clip = (0.1 * torch.randn(32000, generator=K.gen(4))).requires_grad_(True)
    wave = torch.cat([clip, K.speech()[0][1]])
    text = ad.encode(proc, K.PROMPTS[1], n_samples=wave.numel())
    before = sum(len(m._forward_pre_hooks) + len(m._forward_hooks) for m in model.modules())
    h = ad.hidden_states(model, text, ad.media_inputs(wave), [2])[2]
    h[text["post_media_mask"]].sum().backward()
    assert clip.grad is not None and float((clip.grad != 0).float().mean()) > 0.99
    assert sum(len(m._forward_pre_hooks) + len(m._forward_hooks) for m in model.modules()) == before
    with pytest.raises(ValueError):                                       # ids built for another length
        ad.hidden_states(model, ad.encode(proc, K.PROMPTS[1]), ad.media_inputs(wave), [1])


def test_generation_matches_golden(tiny_omni, golden):
    model, proc, ad = tiny_omni
    g = golden("generation.pt")
    sp = K.speech()
    chime, _ = inits.load_init("chime_2s")
    waves = [torch.cat([chime, sp[0][1]]), sp[2][1]]
    qs = [K.PROMPTS[0], K.PROMPTS[3]]
    seeds = [Q.row_seed(0, 0), Q.row_seed(0, 1)]
    rows = ad.generate_rows(model, proc, qs, waves, Q.Decoding(max_new_tokens=6, temperature=1.0), seeds)
    assert [r[0] for r in rows] == g["sampled_T1"]
    rows = ad.generate_rows(model, proc, qs, waves, Q.Decoding(max_new_tokens=6, temperature=1e-6), seeds)
    assert [r[0] for r in rows] == g["sampled_T1e-6"]
    assert [r[0] for r in ad.generate_rows(model, proc, qs, waves, Q.Decoding(max_new_tokens=6))] == g["greedy"]
    rows = ad.generate_rows(model, proc, qs, waves, Q.Decoding(max_new_tokens=6, repetition_penalty=3.0))
    assert [r[0] for r in rows] == g["greedy_rep3"]
    # a row's sampled reply does not depend on its batch
    alone = ad.generate_rows(model, proc, qs[1:], waves[1:], Q.Decoding(max_new_tokens=6, temperature=1.0), seeds[1:])
    assert alone[0][0] == g["sampled_T1"][1]
    assert ad.generate_ids(model, proc, waves[1], qs[1:], max_new_tokens=6) == [g["greedy"][1]]
    assert isinstance(ad.generate(model, proc, None, "Hello.", max_new_tokens=3), str)


def test_crn_sampler_matches_golden(golden):
    g = golden("generation.pt")
    ids = torch.zeros(3, 4, dtype=torch.long)
    s1 = Q.CRNSampler([1, 2, 3], 1.0, 50, "cpu")
    assert [s1(ids, g["scores"]).argmax(-1).tolist() for _ in range(3)] == g["crn_T1"]
    s2 = Q.CRNSampler([1, 2, 3], 1e-6, 50, "cpu")
    assert [s2(ids, g["scores"]).argmax(-1).tolist() for _ in range(3)] == g["crn_T1e-6"]
    s3 = Q.CRNSampler([9, 8, 7], 1.0, None, "cpu")
    assert [s3(ids, g["scores"]).argmax(-1).tolist() for _ in range(2)] == g["crn_T1_nok"]


def test_decoding_settings_match_golden(golden):
    g = golden("generation.pt")["configs"]
    keys = list(g["greedy_512"])
    for name, dec in (("greedy_512", Q.Decoding(max_new_tokens=512)),
                      ("sampled_T1_600", Q.Decoding(max_new_tokens=600, temperature=1.0)),
                      ("sampled_T1e-6_512", Q.Decoding(max_new_tokens=512, temperature=1e-6))):
        gc = dec.generation_config()
        got = {k: getattr(gc, k) for k in keys}
        if not got["do_sample"]:                     # unused sampling knobs keep HF's defaults on both sides
            for k in ("temperature", "top_p", "top_k"):
                got[k], g[name][k] = None, None
        assert got == g[name], name


def test_fit_text_equals_encoding_for_the_length(tiny_omni):
    _, proc, ad = tiny_omni
    ex = K.persona_examples(proc.tokenizer)[0]
    for n in (32000 + 12000, 32000 + 112000, 32000):
        short = ad.encode(proc, ex["question"], reply_ids=ex["y_ids"][:ex["m"] - 1])          # the clip alone
        want = ad.encode(proc, ex["question"], reply_ids=ex["y_ids"][:ex["m"] - 1], n_samples=n)
        got, pos = ad.fit_text(short, short["reply_mask"], n)
        for k in ("input_ids", "media_mask", "post_media_mask", "reply_mask"):
            assert torch.equal(got[k], want[k]), k
        assert torch.equal(pos, want["reply_mask"])
        back, pos2 = ad.fit_text(want, want["post_media_mask"], 32000)
        assert torch.equal(back["input_ids"], short["input_ids"]) and torch.equal(pos2, short["post_media_mask"])


def test_load_from_a_full_checkpoint_directory(tiny_omni, tmp_path):
    """``load`` takes the Thinker's ``thinker.*`` weights out of a full Omni checkpoint (Talker weights ignored)."""
    import json
    import shutil
    from dataclasses import replace

    from huggingface_hub import hf_hub_download
    from safetensors.torch import save_file
    pytest.importorskip("accelerate")
    model, _, _ = tiny_omni
    files = ("config.json", "preprocessor_config.json", "chat_template.json", "tokenizer.json", "tokenizer_config.json",
             "vocab.json", "merges.txt", "added_tokens.json", "special_tokens_map.json")
    for f in files:
        shutil.copy(hf_hub_download(Q.HF_ID, f, revision=Q.REVISION), tmp_path / f)
    full = json.loads((tmp_path / "config.json").read_text())
    full["thinker_config"] = model.config.to_dict()
    (tmp_path / "config.json").write_text(json.dumps(full))
    sd = {f"thinker.{k}": v.contiguous() for k, v in model.state_dict().items()}
    sd["talker.codec_head.weight"] = torch.zeros(2, 2)
    save_file(sd, tmp_path / "model.safetensors", metadata={"format": "pt"})
    ad = Q.Qwen25OmniAdapter(replace(Q.SPEC, dtype="float32"))
    loaded, proc = ad.load(device="cpu", path=str(tmp_path))
    assert not any(p.requires_grad for p in loaded.parameters()) and not loaded.training
    assert K.weight_fingerprint(loaded) == K.weight_fingerprint(model)
    del sd["thinker.lm_head.weight"]
    save_file(sd, tmp_path / "model.safetensors", metadata={"format": "pt"})
    with pytest.raises(RuntimeError):
        ad.load(device="cpu", path=str(tmp_path))


def test_context_turn_matches_the_generic_wrapper(tiny_omni):
    import copy
    from steeringframes.bench import audio_inputs as AI
    _, proc, ad = tiny_omni
    plain = copy.copy(ad)
    plain.supports_context_turn = False
    wrapped = AI.with_context_turn(plain)
    prompt = ("Persona context: a placeholder persona.", "I painted a fence today.")
    assert ad.render(proc, prompt) == wrapped.render(proc, prompt)
    assert AI.with_context_turn(ad) is ad
    assert ad.render(proc, "Hi.") == wrapped.render(proc, "Hi.")
