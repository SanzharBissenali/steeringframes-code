"""The Ultravox adapter on a tiny random-init UltravoxModel (the real config shrunk, the real processor and remote code)
against recorded reference fixtures: counts, token ids, features, the processor + collator batch, hidden states,
the removal and addition hooks, greedy / sampled / steered generation, the teacher replies and the two-turn layout."""
import dataclasses
import functools

import pytest
import torch

from audio_testkit import assert_close_scaled
import audio_testkit as K
import test_ultravox_kit as UK
from steeringframes import hooks
from steeringframes.audio import inits
from steeringframes.interfaces import ModelAdapter
from steeringframes.models import ultravox as U

pytestmark = pytest.mark.hub
# Hidden states are compared as max |a - b| <= 1e-4 max |b|: float32 reductions run in a thread-count dependent order
# and the random-init weights (std 0.3) give activations up to ~10^2, so a few entries near 0 differ by ~1e-4 between
# machines (measured: max |diff| / max |ref| <= 9e-6 with 1, 3 and the default number of threads).


@functools.lru_cache(maxsize=None)
def golden(name: str):
    return torch.load(UK.GOLDEN / name, map_location="cpu", weights_only=False)


@pytest.fixture(scope="module")
def tiny():
    try:
        model, proc = UK.tiny()
    except OSError as e:                      # config / processor files neither cached nor downloadable
        pytest.skip(f"Ultravox config / processor files unavailable: {e}")
    return model, proc, U.UltravoxAdapter()


def test_same_tiny_model_as_the_recorder(tiny):
    assert UK.fingerprint(tiny[0]) == golden("model.pt")["fingerprint"]


def test_protocol_structure_and_spec(tiny):
    model, proc, ad = tiny
    assert isinstance(ad, ModelAdapter)
    assert len(ad.blocks(model)) == UK.TINY_LAYERS
    writes = ad.residual_writes(model)
    assert len(writes) == 1 + 2 * UK.TINY_LAYERS and writes[0] is model.language_model.model.embed_tokens
    assert (U.SPEC.name, U.SPEC.revision, U.SPEC.n_layers, U.SPEC.hidden_size) == \
        ("ultravox05_8b", "0af98d142de21a4d91e12afa50152c8cde1eff5e", 32, 4096)
    assert proc.tokenizer.padding_side == "left" and proc.tokenizer.pad_token_id == U.PAD_ID


def test_counts_match_golden():
    for n, (aligned, frames, tokens) in golden("model.pt")["counts"].items():
        assert (U.aligned_samples(n), U.n_frames(n), U.tokens_for_samples(n)) == (aligned, frames, tokens)
    assert U.tokens_for_samples(80000) == 32 and U.tokens_for_samples(128000) == 50   # the paper's 5 s / 8 s clips
    with pytest.raises(ValueError):
        U.aligned_samples(480001)


def test_prompt_ids_and_masks_match_golden(tiny):
    _, proc, ad = tiny
    g = golden("model.pt")
    for key, ids in g["prompt_ids"].items():
        qi, n = key.split("|")
        text = ad.encode(proc, K.PROMPTS[int(qi)], n_samples=int(n))
        assert text["input_ids"][0].tolist() == ids
        assert int(text["media_mask"].sum()) == U.tokens_for_samples(int(n))
    ex = K.persona_examples(proc.tokenizer)
    for e, ref in zip(ex, g["fed_ids"]):
        text = ad.encode(proc, e["question"], reply_ids=e["y_ids"][:e["m"] - 1], n_samples=128000 + 13371)
        assert torch.equal(text["input_ids"][0], ref)
        assert int(text["reply_mask"].sum()) == e["m"]
    text = ad.encode(proc, K.PROMPTS[0], n_samples=92000)
    assert torch.equal(text["post_media_mask"], g["text_positions"])


def test_template_and_refusals(tiny):
    _, proc, ad = tiny
    s = ad.render(proc, "Hi there.")
    assert s.startswith("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: "
                        "December 2023\nToday Date: 26 Jul 2024\n\n<|eot_id|>")
    assert "<|start_header_id|>user<|end_header_id|>\n\n<|audio|>\nHi there.<|eot_id|>" in s
    assert s.endswith("<|start_header_id|>assistant<|end_header_id|>\n\n")
    two = ad.render(proc, ("Persona context: x.", "Hi there."))
    assert two.index("Persona context: x.") < two.index(U.AUDIO_TOKEN) and two.count("<|start_header_id|>user") == 2
    for bad in ("a <|audio|> b", "x<|eot_id|>"):
        with pytest.raises(ValueError):
            ad.encode(proc, bad)


def test_features_and_processor_batch_match_golden(tiny):
    _, proc, ad = tiny
    g = golden("model.pt")
    for name, w in K.waveforms().items():
        assert torch.equal(ad.logmel(w), g["features"][name]), name
    sp, c5 = K.speech(), UK.chime("chime_5s")
    waves = [torch.cat([c5, sp[0][1]]), sp[2][1]]
    batch = ad.processor_batch(proc, [K.PROMPTS[0], K.PROMPTS[3]], waves)
    assert sorted(batch) == sorted(g["processor_batch"])
    for k, v in g["processor_batch"].items():
        assert torch.equal(batch[k], v), k
    # the torch features of a row equal the processor's (bitwise) on all its frames
    f = ad.logmel(waves[0])
    assert torch.equal(f, batch["audio_values"][0, :, :f.shape[-1]])


def test_hidden_states_match_golden(tiny):
    model, proc, ad = tiny
    g = golden("model.pt")
    sp, c5, c8 = K.speech(), UK.chime("chime_5s"), UK.chime("chime_8s")
    wave = torch.cat([c5, sp[1][1]])
    text = ad.encode(proc, K.PROMPTS[0], n_samples=wave.shape[0])
    hs = ad.hidden_states(model, text, ad.media_inputs(wave), [0, 1, 3])
    for l in (0, 1, 3):
        assert_close_scaled(hs[l], g["hidden_erase"][l])
    e = K.persona_examples(proc.tokenizer)[0]
    w8 = torch.cat([c8, sp[1][1]])
    text = ad.encode(proc, e["question"], reply_ids=e["y_ids"][:e["m"] - 1], n_samples=w8.shape[0])
    h = ad.hidden_states(model, text, ad.media_inputs(w8), [UK.PERSONA_LAYER])[UK.PERSONA_LAYER][-e["m"]:]
    assert_close_scaled(h, g["hidden_persona"])
    # hidden_states[0] is the token embedding off the audio block and the audio embedding on it
    emb = model.get_input_embeddings()(text["input_ids"].masked_fill(text["media_mask"].view(1, -1),
                                                                     U.AUDIO_REPLACEMENT_ID))[0]
    h0 = ad.hidden_states(model, text, ad.media_inputs(w8), [0])[0]
    same = (h0 == emb).all(-1)
    assert bool(same[~text["media_mask"]].all()) and not bool(same[text["media_mask"]].any())


def test_full_batch_forward_matches_golden(tiny):
    model, proc, ad = tiny
    sp, c5 = K.speech(), UK.chime("chime_5s")
    batch = ad.processor_batch(proc, [K.PROMPTS[0], K.PROMPTS[3]], [torch.cat([c5, sp[0][1]]), sp[2][1]])
    with torch.no_grad():
        full = model(**batch, output_hidden_states=True, use_cache=False).hidden_states
    assert_close_scaled(full[2], golden("model.pt")["batch_hidden_L2"])


def test_removal_hook_matches_golden(tiny):
    model, proc, ad = tiny
    g = golden("model.pt")
    r_hat = K.unit(K.direction())
    sp, c5 = K.speech(), UK.chime("chime_5s")
    wave = torch.cat([c5, sp[1][1]])
    text = ad.encode(proc, K.PROMPTS[0], n_samples=wave.shape[0])
    with torch.no_grad(), hooks.remove_direction(model, ad, r_hat, layers=UK.CUT_LAYERS, decode=False):
        hs = ad.hidden_states(model, text, ad.media_inputs(wave), UK.CUT_LAYERS)
    for l in UK.CUT_LAYERS:
        assert_close_scaled(hs[l], g["hidden_ablated"][l])
        assert float((hs[l] @ r_hat).abs().max()) < 1e-4 * float(hs[l].norm(dim=-1).max())
    from steeringframes.audio import train as T
    ctx = T.AudioContext(ad, model, proc, U.init_clip("chime_5s"), T.EraseTarget(r_hat, UK.CUT_LAYERS))
    refs = T.reference_states(ctx, K.PROMPTS[0], torch.cat([torch.zeros(80000), sp[1][1]]))
    for r, ref in zip(refs, g["reference_cut"]):
        assert_close_scaled(r, ref)


def test_features_carry_the_gradient(tiny):
    model, proc, ad = tiny
    wave = (0.05 * torch.randn(20000, generator=K.gen(3))).requires_grad_(True)
    text = ad.encode(proc, K.PROMPTS[1], n_samples=wave.shape[0])
    h = ad.hidden_states(model, text, ad.media_inputs(wave), [2])[2]
    h[text["post_media_mask"]].sum().backward()
    assert wave.grad is not None and float(wave.grad.abs().max()) > 0


def test_greedy_and_sampled_generation_match_golden(tiny):
    model, proc, ad = tiny
    g = golden("gen.pt")
    sp, c5, c8 = K.speech(), UK.chime("chime_5s"), UK.chime("chime_8s")
    qs, waves = [K.PROMPTS[0], K.PROMPTS[3]], [torch.cat([c5, sp[0][1]]), sp[2][1]]
    assert [r[0] for r in ad.generate_rows(model, proc, qs, waves, U.Decoding(6))] == g["greedy"]
    assert [r[0] for r in ad.generate_rows(model, proc, qs, waves, U.Decoding(6, repetition_penalty=1.3))] \
        == g["greedy_rep1.3"]
    seeds = [U.row_seed(0, 0), U.row_seed(0, 1)]
    assert [r[0] for r in ad.generate_rows(model, proc, qs, waves, U.Decoding(6, temperature=1.0), seeds)] \
        == g["sampled"]
    v = K.direction()
    with hooks.add_vector(model, ad, UK.PERSONA_LAYER, v, UK.PERSONA_ALPHA, positions="response"):
        rows = ad.generate_rows(model, proc, qs, [torch.cat([c8, sp[1][1]]), torch.cat([c8, sp[3][1]])],
                                U.Decoding(6, temperature=1.0), seeds)
    assert [r[0] for r in rows] == g["sampled_steered"]
    # a row alone decodes as in the batch (frame alignment makes rows independent of the batch padding)
    alone = ad.generate_rows(model, proc, qs[1:], waves[1:], U.Decoding(6))
    assert alone[0][0] == g["greedy"][1]


def test_teacher_replies_match_golden(tiny):
    """The persona teacher on Ultravox: the 8 s clip's length of silence, the vector added at the last position of
    every forward, temperature 1 with no top-k and no repetition penalty, one random stream per row."""
    model, proc, ad = tiny
    g = golden("gen.pt")
    assert g["teacher_silence_samples"] == ad.clip_samples == 128000
    extract, evalq = list(K.PERSONA_QUESTIONS[:2]), list(K.PERSONA_QUESTIONS[2:])
    rows = [q for q in extract for _ in range(2)] + evalq
    v, out = K.direction(), []
    for b in range(0, len(rows), 2):
        chunk = list(range(b, min(b + 2, len(rows))))
        with hooks.add_vector(model, ad, UK.PERSONA_LAYER, v, UK.PERSONA_ALPHA, positions="response"):
            out += [r[0] for r in ad.generate_rows(model, proc, [rows[i] for i in chunk],
                                                   [torch.zeros(ad.clip_samples) for _ in chunk],
                                                   U.teacher_decoding(5), [U.row_seed(3, i) for i in chunk])]
    assert out == g["teacher"]


def test_two_turn_layout_matches_golden(tiny):
    model, proc, ad = tiny
    g = golden("gen.pt")
    sp, c8 = K.speech(), UK.chime("chime_8s")
    pairs = [("Persona context: a placeholder persona.", K.PROMPTS[1]), ("Persona context: another one.", K.PROMPTS[2])]
    waves = [torch.cat([c8, sp[0][1]]), torch.cat([c8, sp[2][1]])]
    assert torch.equal(ad.processor_batch(proc, pairs, waves)["input_ids"], g["two_turn_ids"])
    assert [r[0] for r in ad.generate_rows(model, proc, pairs, waves, U.Decoding(6))] == g["two_turn_greedy"]


def test_initial_clips():
    assert U.check_inits()
    for name, seconds in U.CLIP_SECONDS.items():
        x, q = U.load_init(name)
        assert q.numel() == seconds * 16000 == x.numel()
        chime = inits.load_init("chime_2s")[1]
        assert torch.equal(q[:32000], chime) and torch.equal(q[32000:64000], chime)
    assert U.tokens_for_samples(U.load_init("chime_5s")[1].numel()) == 32
    clip = U.init_clip("chime_8s")
    assert clip.n_samples == 128000 and torch.equal(clip.quantize(clip.init()), U.load_init("chime_8s")[1])
    manifest = U.init_manifest()
    assert manifest["chime_5s"]["sha1"] == "1a1314ba76d5a352164533fd7d7f26881dcdf4ee"
    assert manifest["chime_8s"]["sha1"] == "7b8047c45dcdc52c0943c64d081da0d270eb5d5e"


def test_refusal_candidates_with_audio_inputs_match_golden(tiny):
    """The Ultravox refusal direction was its own difference of means with every prompt HEARD after a training
    utterance (row i: utterance i mod n, under one <|audio|>), no train filter, positions -1 and -2. The release's
    ``directions.refusal`` reproduces the reference candidates when its per-prompt inputs are Ultravox's processor
    batch of ``[utterance][prompt]`` (``tail_activations`` and ``candidate_directions`` unchanged)."""
    from steeringframes.directions import refusal as R
    model, proc, ad = tiny
    g = golden("direction.pt")
    clips = K.speech()
    acts = {}
    for cls, prompts in (("harmful", UK.DIRECTION_A), ("harmless", UK.DIRECTION_B)):
        rows = [R.tail_activations(model, ad.processor_batch(proc, [p], [clips[i % len(clips)][1]]), 2)[0]
                for i, p in enumerate(prompts)]
        acts[cls] = torch.stack(rows)
    cap = R.TrainCapture(acts=acts, logit_score={c: [0.0] * len(acts[c]) for c in acts},
                         refused={c: None for c in acts}, positions=[-2, -1])
    cand = R.candidate_directions(cap, R.keep_masks(cap, "none"))
    for k, layer in enumerate(g["layers"]):
        for j, pos in enumerate(g["positions"]):
            assert_close_scaled(cand[layer, cap.positions.index(pos)], g["diff"][k, j], rel=1e-5)


def test_load_from_the_two_checkpoint_layout(tiny, tmp_path):
    """``load`` on local copies of the real layout: the Ultravox file holds only the audio tower and projector, the
    language model comes from its own directory; a missing or substituted tensor is refused."""
    import json
    from safetensors.torch import save_file
    from transformers import LlamaForCausalLM
    model, _, _ = tiny
    llama_dir, uv_dir = tmp_path / "llama", tmp_path / "ultravox"
    lm = LlamaForCausalLM(model.language_model.config)
    lm.load_state_dict(model.language_model.state_dict())
    lm.save_pretrained(llama_dir, safe_serialization=True)
    uv_dir.mkdir()
    cfg = U.tiny_config_dict(UK.TINY_LAYERS)
    cfg.pop("text_config")
    (uv_dir / "config.json").write_text(json.dumps(cfg))
    own = {k: v.contiguous() for k, v in model.state_dict().items() if not k.startswith("language_model.")}
    save_file(own, str(uv_dir / "model.safetensors"))
    spec = dataclasses.replace(U.SPEC, dtype="float32", n_layers=UK.TINY_LAYERS, hidden_size=U.TINY_TEXT_WIDTH)
    loaded, _ = U.UltravoxAdapter(spec).load("cpu", ultravox_dir=uv_dir, llama_dir=llama_dir)
    ref = model.state_dict()
    assert all(torch.equal(v, ref[k]) for k, v in loaded.state_dict().items())
    # a language-model tensor missing from its checkpoint: the nested loader would initialise it at random
    from safetensors.torch import load_file
    lm_sd = load_file(str(llama_dir / "model.safetensors"))
    del lm_sd["model.layers.1.mlp.down_proj.weight"]
    save_file(lm_sd, str(llama_dir / "model.safetensors"), metadata={"format": "pt"})
    with pytest.raises(RuntimeError, match="keys differ"):
        U.UltravoxAdapter(spec).load("cpu", ultravox_dir=uv_dir, llama_dir=llama_dir)
    # an audio-tower tensor missing from the Ultravox file (the remote code ignores missing tower keys)
    lm.save_pretrained(llama_dir, safe_serialization=True)
    del own["audio_tower.layers.1.fc1.weight"]
    save_file(own, str(uv_dir / "model.safetensors"))
    with pytest.raises(RuntimeError):
        U.UltravoxAdapter(spec).load("cpu", ultravox_dir=uv_dir, llama_dir=llama_dir)
