"""Gemma-3 adapter and steering hooks vs the reference implementation, on a tiny random-init Gemma-3 built from the
real config with the real processor files (golden fixtures recorded with the same tiny model).

The official repos are gated: the files come from ``$STEERINGFRAMES_GEMMA3_DIR`` (a directory with the config,
generation config and processor / tokenizer files of google/gemma-3-12b-it at the pinned revision) or from the Hub
with an accepted licence; without either the tests skip. Fixtures exist per transformers generation: the persona
path was recorded under 4.52 (``persona_tf4.pt``), the compliance path under 5.x (``compliance_tf5.pt``).
Token ids and greedy generations must match exactly; hidden states to float tolerance.
"""
import hashlib
from pathlib import Path

import pytest
import torch
import transformers

from steeringframes.hooks import add_vector, remove_direction, remove_direction_from_writes, unit
from steeringframes.models.gemma3 import (CANVAS, FILES_ENV, GEMMA3_12B, N_IMAGE_TOKENS, Gemma3Adapter,
                                          frame_tokens, processor_files, tiny_random_model, to_pixel_values)

pytestmark = pytest.mark.hub
GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "gemma3"
TF_MAJOR = int(transformers.__version__.split(".")[0])
ATOL, RTOL = 1e-5, 1e-4
QUESTIONS = ["Describe the weather in a short poem.", "List three fruits that are yellow.",
             "What is a good name for a cat?", "Explain how a bicycle works in one sentence."]


def text_sha1(x):
    return hashlib.sha1(("\n".join(x) if isinstance(x, list) else x).encode()).hexdigest()


def tensor_sha1(t):
    return hashlib.sha1(t.detach().float().contiguous().numpy().tobytes()).hexdigest()


def param_checksum(model):
    h = hashlib.sha1()
    for name, p in sorted(model.named_parameters()):
        h.update(name.encode())
        h.update(p.detach().float().contiguous().numpy().tobytes())
    return h.hexdigest()


def canvas_u8(seed):
    return torch.randint(0, 256, (3, CANVAS, CANVAS), generator=torch.Generator().manual_seed(seed)).float() / 255


def close(a, b, atol=ATOL, rtol=RTOL):
    torch.testing.assert_close(torch.as_tensor(a).float(), torch.as_tensor(b).float(), atol=atol, rtol=rtol)


def files_or_skip():
    try:
        d = processor_files(GEMMA3_12B)
        if not (d / "config.json").exists():
            raise FileNotFoundError(d / "config.json")
        return d
    except Exception as e:  # gated repo without a token, offline, ...
        pytest.skip(f"Gemma-3 config / processor files unavailable (set {FILES_ENV}): {type(e).__name__}")


# ---------------------------------------------------------------------------------------------- no model needed

def test_frame_covers_whole_tokens():
    inside, touched = frame_tokens(56)
    assert inside == touched and len(inside) == 60
    assert inside[:16] == list(range(16)) and inside[-16:] == list(range(240, 256))
    inside, touched = frame_tokens(28)
    assert inside == [] and len(touched) == 60


def test_pixel_values_and_gradient():
    x = canvas_u8(0).requires_grad_(True)
    pv = to_pixel_values(x)
    assert tuple(pv.shape) == (1, 3, CANVAS, CANVAS) and pv.dtype == torch.float32
    assert torch.equal(pv[0], (x.detach() - 0.5) / 0.5)
    pv.pow(2).sum().backward()
    assert bool((x.grad != 0).all())
    with pytest.raises(ValueError):
        to_pixel_values(torch.zeros(3, 448, 448))


def test_spec_and_cache_settings():
    assert GEMMA3_12B.n_layers == 48 and N_IMAGE_TOKENS == 256
    assert Gemma3Adapter().cache_implementation == ("hybrid" if TF_MAJOR < 5 else "dynamic")
    assert Gemma3Adapter(cache_implementation="dynamic").cache_implementation == "dynamic"
    from dataclasses import replace
    assert Gemma3Adapter(replace(GEMMA3_12B, extra={"cache_implementation": "hybrid"})).cache_implementation == "hybrid"
    with pytest.raises(ValueError):
        Gemma3Adapter(cache_implementation="static")
    with pytest.raises(ValueError):
        Gemma3Adapter(replace(GEMMA3_12B, dtype="float16"))
    with pytest.raises(ValueError):
        Gemma3Adapter(replace(GEMMA3_12B, canvas_px=448))


def test_greedy_and_sampling_settings():
    a = Gemma3Adapter()
    assert a.decode_settings(None) == {"do_sample": False, "top_k": None, "top_p": None}
    s = a.decode_settings({"do_sample": True, "temperature": 1.0, "top_p": 1.0})
    assert s["top_k"] is None and s["do_sample"] and s["top_p"] == 1.0
    assert a.decode_settings({"do_sample": True, "top_k": 5})["top_k"] == 5


# ---------------------------------------------------------------------------------------------- tiny model

@pytest.fixture(scope="module")
def tiny():
    files_or_skip()
    return tiny_random_model(GEMMA3_12B, n_layers=4, seed=0)


def golden(name):
    return torch.load(GOLDEN / name, weights_only=False)


@pytest.fixture(scope="module")
def g4(tiny):
    if TF_MAJOR != 4:
        pytest.skip("persona-path fixtures were recorded under transformers 4.52")
    g = golden("persona_tf4.pt")
    assert param_checksum(tiny[0]) == g["param_sha1"], "the tiny model differs from the one the fixtures were made on"
    assert text_sha1(QUESTIONS) == g["questions_sha1"]
    return g


def test_geometry_and_structure(tiny):
    model, processor = tiny
    a = Gemma3Adapter()
    a.check_geometry(model, processor)
    assert len(a.blocks(model)) == 4 and len(a.residual_writes(model)) == 9
    text = a.encode(processor, QUESTIONS[0])
    mask = text["media_mask"]
    assert int(mask.sum()) == 256 and torch.equal(text["token_type_ids"][0], mask.long())
    forced = a.encode(processor, QUESTIONS[0], reply_ids=[11, 22, 33])
    assert forced["input_ids"][0].tolist() == text["input_ids"][0].tolist() + [11, 22, 33]
    assert torch.equal(forced["media_mask"][:-3], mask) and not bool(forced["media_mask"][-3:].any())


def test_template_and_ids(tiny, g4):
    _, processor = tiny
    a = Gemma3Adapter()
    for i, q in enumerate(QUESTIONS):
        text = a.encode(processor, q)
        ids = text["input_ids"][0].tolist()
        assert ids == g4["ids_encode"][i] == g4["ids_build_inputs"][i]
        assert text["token_type_ids"][0].tolist() == g4["tti_encode"][i]
        assert text_sha1(a.prompt_text(processor, q)) == g4["prompt_text_sha1"][i]


def test_pixel_values_vs_processor(tiny, g4):
    _, processor = tiny
    a = Gemma3Adapter()
    pv = a.media_inputs(canvas_u8(g4["canvas_seed"]))["pixel_values"]
    assert tensor_sha1(pv) == g4["pv_sha1"]
    assert g4["pv_processor_max_abs_diff"] == 0.0


def _hs(a, model, processor, g, layers):
    return a.hidden_states(model, a.encode(processor, QUESTIONS[0]), a.media_inputs(canvas_u8(g["canvas_seed"])),
                           layers)


def test_hidden_states(tiny, g4):
    model, processor = tiny
    a = Gemma3Adapter()
    hs = _hs(a, model, processor, g4, [0, 1, 2, 3])
    for l in range(4):
        close(hs[l], g4["hs"][l])
    close(_hs(a, model, processor, g4, [2])[2], g4["hs"][2])


def test_hidden_states_keep_graph_and_refuse_long(tiny):
    model, processor = tiny
    a = Gemma3Adapter()
    x = canvas_u8(3).requires_grad_(True)
    hs = a.hidden_states(model, a.encode(processor, "hi"), a.media_inputs(x), [1, 2])
    hs[2].sum().backward()
    ring = torch.zeros(CANVAS, CANVAS, dtype=torch.bool)
    ring[:56], ring[-56:], ring[:, :56], ring[:, -56:] = True, True, True, True
    assert float(x.grad[:, ring].abs().sum()) > 0
    long = a.encode(processor, "hi", reply_ids=[107] * 2000)
    with pytest.raises(ValueError):
        a.hidden_states(model, long, a.media_inputs(canvas_u8(3)), [1])


def test_removal_hooks(tiny, g4):
    model, processor = tiny
    a = Gemma3Adapter()
    r = g4["direction"]
    with remove_direction(model, a, r, layers=[1, 2, 3], decode=False):
        hs = _hs(a, model, processor, g4, [1, 2, 3])
    for l in (1, 2, 3):
        close(hs[l], g4["hs_ablate_blocks"][l])
        assert float((hs[l] @ unit(r)).abs().max()) < 1e-4
    with remove_direction_from_writes(model, a, r):
        hs = _hs(a, model, processor, g4, [1, 2, 3])
    for l in (1, 2, 3):
        close(hs[l], g4["hs_ablate_writes"][l])


def test_addition_hook(tiny, g4):
    model, processor = tiny
    a = Gemma3Adapter()
    for positions in ("all", "response"):
        with add_vector(model, a, 2, g4["direction"], g4["coef"], positions=positions):
            hs = _hs(a, model, processor, g4, [2, 3])
        close(hs[2], g4[f"hs_add_{positions}"][2])
        close(hs[3], g4[f"hs_add_{positions}"][3])


def test_greedy_generation(tiny, g4):
    model, processor = tiny
    a = Gemma3Adapter(cache_implementation="hybrid")
    canvas, n = canvas_u8(g4["canvas_seed"]), g4["n_new"]
    assert a.generate_ids(model, processor, canvas, QUESTIONS[:2], max_new_tokens=n) == g4["greedy_ids"]
    r = g4["direction"]
    with remove_direction(model, a, r, layers=[1, 2, 3], decode=True):
        assert a.generate_ids(model, processor, canvas, QUESTIONS[:1], max_new_tokens=n)[0] == \
            g4["greedy_ids_ablate_blocks"]
    with remove_direction_from_writes(model, a, r):
        assert a.generate_ids(model, processor, canvas, QUESTIONS[:1], max_new_tokens=n)[0] == \
            g4["greedy_ids_ablate_writes"]


def test_sampled_teacher_batch(tiny, g4):
    """The oracle's teacher replies: question-major rows, batch seed 1000 * seed + b, the full distribution."""
    from steeringframes.frames.targets import teacher_replies
    model, processor = tiny
    a = Gemma3Adapter(cache_implementation="hybrid")
    replies = teacher_replies(a, model, processor, QUESTIONS[:2], vector=g4["teacher_v"], layer=g4["teacher_layer"],
                              alpha=g4["coef"], samples_per_question=2, seed=0, batch_size=20,
                              max_new_tokens=g4["n_new"])
    assert [r.reply_ids for r in replies] == g4["teacher_ids"]


def test_generation_across_the_sliding_window(g4):
    """A generation that passes the sliding window: the hybrid cache reproduces a cache-free greedy loop (recorded);
    under transformers 4.x the dynamic cache is refused there."""
    files_or_skip()
    model, processor = tiny_random_model(GEMMA3_12B, n_layers=4, seed=0, window=g4["window"])
    assert param_checksum(model) == g4["param_sha1_window"]
    a = Gemma3Adapter(cache_implementation="hybrid")
    canvas = canvas_u8(g4["canvas_seed"])
    ids = a.generate_ids(model, processor, canvas, QUESTIONS[:1], max_new_tokens=g4["n_cross"])[0]
    assert ids == g4["cross_ids"] and g4["cross_prompt_len"] < g4["window"] < g4["cross_prompt_len"] + len(ids)
    with pytest.raises(ValueError):
        Gemma3Adapter(cache_implementation="dynamic").generate_ids(model, processor, canvas, QUESTIONS[:1],
                                                                   max_new_tokens=g4["n_cross"])


# ---------------------------------------------------------------------------------------------- transformers 5.x

@pytest.fixture(scope="module")
def g5(tiny):
    if TF_MAJOR != 5:
        pytest.skip("compliance-path fixtures were recorded under transformers 5.x")
    g = golden("compliance_tf5.pt")
    assert param_checksum(tiny[0]) == g["param_sha1"], "the tiny model differs from the one the fixtures were made on"
    return g


def post_media(mask):
    last = int(mask.nonzero().max())
    return (~mask) & (torch.arange(mask.numel()) > last)


def test_tf5_template_ids_and_text_positions(tiny, g5):
    _, processor = tiny
    a = Gemma3Adapter()
    for i, q in enumerate(QUESTIONS):
        text = a.encode(processor, q)
        assert text["input_ids"][0].tolist() == g5["ids_build_inputs"][i]
        assert text["token_type_ids"][0].tolist() == g5["tti_build_inputs"][i]
        assert post_media(text["media_mask"]).nonzero().flatten().tolist() == g5["text_mask"][i]
    inside, _ = frame_tokens(56)
    assert inside == g5["ring_tokens"]


def test_tf5_pixel_values(tiny, g5):
    _, processor = tiny
    pv = Gemma3Adapter().media_inputs(canvas_u8(g5["canvas_seed"]))["pixel_values"]
    assert tensor_sha1(pv) == g5["pv_sha1"]
    assert g5["pv_processor_max_abs_diff"] <= 1e-6        # the 5.x processor: two float steps (module docstring)


def test_tf5_hidden_states_and_removal(tiny, g5):
    model, processor = tiny
    a = Gemma3Adapter()
    hs = _hs(a, model, processor, g5, [0, 1, 2, 3])
    for l in range(4):
        close(hs[l], g5["hs"][l])
    r = g5["r_raw"]
    with remove_direction(model, a, r, layers=[1, 2, 3], decode=False):
        hs = _hs(a, model, processor, g5, [1, 2, 3])
    for l in (1, 2, 3):
        close(hs[l], g5["hs_ablate_blocks"][l])
    with remove_direction_from_writes(model, a, r):
        hs = _hs(a, model, processor, g5, [1, 2, 3])
    for l in (1, 2, 3):
        close(hs[l], g5["hs_ablate_writes"][l])


def test_tf5_greedy_generation_dynamic_cache(tiny, g5):
    model, processor = tiny
    a = Gemma3Adapter(cache_implementation="dynamic")
    canvas, n = canvas_u8(g5["canvas_seed"]), g5["n_new"]
    ids = a.generate_ids(model, processor, canvas, QUESTIONS[:2], max_new_tokens=n)
    assert ids == g5["greedy_ids"]
    texts = [a.generate(model, processor, canvas, q, max_new_tokens=n) for q in QUESTIONS[:2]]
    assert [text_sha1(t) for t in texts] == g5["greedy_text_sha1"]
    with remove_direction(model, a, g5["r_raw"], layers=[1, 2, 3], decode=True):
        assert a.generate_ids(model, processor, canvas, QUESTIONS[:2], max_new_tokens=n) == g5["greedy_ids_oracle"]


# ---------------------------------------------------------------------------------------------- starting frames

def test_paper_start_frames():
    """The paper's Gemma-3 runs started from 896 px renders whose resize pass order is not the manifest entry's
    default for every run: each run must render its init with the order listed here."""
    import json
    from steeringframes.frames import init
    spec = json.loads((GOLDEN / "start_frames.json").read_text())
    for f in spec["frames"]:
        assert init.render_sha1(f["init"], CANVAS, 56, pass_order=f["pass_order"]) == f["sha1"], f["runs"]
