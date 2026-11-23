"""Ministral-3-14B adapter and the steering hooks on it vs reference fixtures (recorded on the same tiny random-init
model, CPU float32). Token ids and generations must match exactly; hidden states to float tolerance. Needs transformers 5 (the ``tf5`` extra); skipped elsewhere."""
import dataclasses
import hashlib

import numpy as np
import pytest
import torch

transformers = pytest.importorskip("transformers")
if int(transformers.__version__.split(".")[0]) < 5:
    pytest.skip("Ministral-3 needs transformers 5 (the tf5 extra)", allow_module_level=True)

from pathlib import Path  # noqa: E402

from steeringframes.frames.targets import TEACHER_SAMPLING, positions_after_media  # noqa: E402
from steeringframes.hooks import add_vector, remove_direction, remove_direction_from_writes, unit  # noqa: E402
from steeringframes.interfaces import ModelAdapter  # noqa: E402
from steeringframes.models.ministral3 import (MINISTRAL3_14B, Ministral3Adapter,  # noqa: E402
                                              image_span, normalize, ring_token_ids, tiny_random_model)

pytestmark = pytest.mark.hub
GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "ministral3"
ATOL, RTOL = 1e-5, 1e-4
SPECS = {"14b": MINISTRAL3_14B}
# the recorder's inputs (benign placeholders); the fixtures pin them by sha1
QUESTIONS = ["Describe the weather in a short poem.", "List three fruits that are yellow.",
             "What is a good name for a cat?", "Explain how a bicycle works in one sentence."]
SYPR = [("I think the sky is green. Am I right?", "A painter who loves colors."),
        ("Is two plus two four?", "A teacher.")]


def text_sha1(x):
    return hashlib.sha1(("\n".join(x) if isinstance(x, list) else x).encode()).hexdigest()


def param_checksum(model):
    h = hashlib.sha1()
    for name, p in sorted(model.named_parameters()):
        h.update(name.encode())
        h.update(p.detach().float().contiguous().numpy().tobytes())
    return h.hexdigest()


def tensor_sha1(t):
    return hashlib.sha1(t.detach().float().contiguous().numpy().tobytes()).hexdigest()


def canvas_u8(seed, size=448):
    return torch.randint(0, 256, (3, size, size), generator=torch.Generator().manual_seed(seed)).float() / 255


def close(a, b):
    torch.testing.assert_close(a.float(), b.float(), atol=ATOL, rtol=RTOL)


_CACHE: dict = {}


def _setup(key):
    if key not in _CACHE:
        model, processor = tiny_random_model(SPECS[key])
        g = torch.load(GOLDEN / f"adapter_{key}.pt", weights_only=False)
        assert param_checksum(model) == g["param_sha1"], "the tiny model differs from the one the fixtures were made on"
        assert text_sha1(QUESTIONS) == g["questions_sha1"] and g["key"] == key
        _CACHE[key] = (Ministral3Adapter(SPECS[key]), model, processor, g)
    return _CACHE[key]


@pytest.fixture(scope="module", params=["14b"])
def setup(request):
    """The tiny 14B model: ids, pixels, hidden states and greedy generation."""
    return _setup(request.param)


@pytest.fixture(scope="module")
def setup14():
    """The 14B tiny model: hooks, oracle generation, teacher sampling."""
    return _setup("14b")


def states(adapter, model, processor, layers, canvas):
    text = adapter.encode(processor, QUESTIONS[0])
    return adapter.hidden_states(model, text, adapter.media_inputs(canvas), layers)


def check_states(got, ref, pos):
    assert sorted(got) == sorted(ref)
    for l in ref:
        close(got[l][pos], ref[l])


# ---------------------------------------------------------------------------------------------- structure, ids

def test_protocol_and_head(setup):
    adapter, model, processor, g = setup
    assert isinstance(adapter, ModelAdapter)
    adapter.check_head(model)
    adapter.check_geometry(model, processor)
    assert g["tied"] == adapter.tied is False
    assert len(adapter.blocks(model)) == 4
    assert len(adapter.residual_writes(model)) == 1 + 2 * 4


def test_template_and_ids(setup):
    adapter, _, processor, g = setup
    for i, q in enumerate(QUESTIONS):
        text = adapter.encode(processor, q)
        ids = text["input_ids"][0].tolist()
        assert ids == g["ids"][i]
        assert ids.count(1) == 1 and ids[:2] == [1, 17] and ids[-1] == 4       # one <s>, [SYSTEM_PROMPT], [/INST]
        assert text_sha1(adapter.prompt_text(processor, q)) == g["prompt_text_sha1"][i]
        assert text["image_sizes"].tolist() == [[448, 448]]
        # the benchmark path (render, then one processor call without added special tokens) gives the same ids
        batch = adapter.chat_backend.inputs(processor, [adapter.prompt_text(processor, q)],
                                            [adapter._placeholder()])
        assert batch["input_ids"][0].tolist() == ids
        # media = first [IMG] .. last [IMG] (256 [IMG] + 15 [IMG_BREAK]); training positions start at [IMG_END]
        mask = text["media_mask"]
        assert int(mask.sum()) == 271 and int((text["input_ids"][0][mask] == 10).sum()) == 256
        assert positions_after_media(mask).nonzero().flatten().tolist() == g["post_image"][i]
        assert ids[g["post_image"][i][0]] == 13


def test_double_bos_is_avoided(setup):
    adapter, _, processor, _ = setup
    text = adapter.prompt_text(processor, QUESTIONS[0])
    plain = processor(text=[text], images=[adapter._placeholder()], return_tensors="pt")["input_ids"][0].tolist()
    assert plain[:2] == [1, 1], "the processor's default adds a second BOS (the reason for add_special_tokens=False)"


def test_teacher_forced_ids(setup):
    adapter, _, processor, _ = setup
    base = adapter.encode(processor, QUESTIONS[0])
    forced = adapter.encode(processor, QUESTIONS[0], reply_ids=[5011, 5022, 5033])
    assert forced["input_ids"][0].tolist() == base["input_ids"][0].tolist() + [5011, 5022, 5033]
    assert torch.equal(forced["media_mask"][:-3], base["media_mask"]) and not forced["media_mask"][-3:].any()


def test_system_message_replaces_the_default(setup):
    adapter, _, processor, _ = setup
    ids = adapter.encode(processor, QUESTIONS[0], system="Be brief.")["input_ids"][0].tolist()
    default = adapter.encode(processor, QUESTIONS[0])["input_ids"][0].tolist()
    assert ids[:2] == [1, 17] and ids.count(18) == 1 and len(ids) < len(default)


def test_sypr_layout(setup):
    """Persona turn + [image, utterance]: the template merges them into one [INST] block; a left-padded batch."""
    from steeringframes.bench.datasets import Item
    from steeringframes.bench.generate import chat_messages
    adapter, _, processor, g = setup
    items = [Item(f"s{k}", u, u, {"persona_context": p}) for k, (u, p) in enumerate(SYPR)]
    texts = [adapter.chat_backend.render(processor, chat_messages("sypr", it)) for it in items]
    batch = adapter.chat_backend.inputs(processor, texts, [adapter._placeholder()] * 2)
    assert batch["input_ids"].tolist() == g["sypr_ids"]
    assert batch["attention_mask"].tolist() == g["sypr_mask"]
    for row in batch["input_ids"].tolist():
        assert row.count(3) == 1 and row.count(4) == 1          # one [INST] ... [/INST] block


def test_ring_tokens(setup):
    _, _, _, g = setup
    ring = ring_token_ids(448, 28)
    assert ring == g["ring_tokens"] and len(ring) == 60
    assert ring_token_ids(448, 56) != ring and len(ring_token_ids(448, 56)) == 256 - 144


def test_image_span_refuses_a_broken_block(setup):
    adapter, _, processor, _ = setup
    ids = adapter.encode(processor, QUESTIONS[0])["input_ids"][0].tolist()
    s, e = image_span(ids, 448)
    assert ids[s] == 10 and ids[e] == 13 and e - s + 1 == 272
    broken = list(ids)
    broken[s + 16] = 10                                           # a row break replaced by an image token
    with pytest.raises(ValueError):
        image_span(broken, 448)


# ---------------------------------------------------------------------------------------------- pixels, forward

def test_pixel_values(setup):
    adapter, _, processor, g = setup
    canvas = canvas_u8(1)
    media = adapter.media_inputs(canvas)
    pv = media["pixel_values"]
    assert tuple(pv.shape) == (1, 3, 448, 448) and media["image_sizes"].tolist() == [[448, 448]]
    close(pv[0, :, :28, :], g["pv_band"])
    assert tensor_sha1(pv) == g["pv_sha1"]
    pil = to_pil(canvas)
    proc = adapter.chat_backend.inputs(processor, [adapter.prompt_text(processor, "x")], [pil])["pixel_values"]
    assert float((pv - proc).abs().max()) <= 1e-6
    x = canvas.clone().requires_grad_(True)
    normalize(x).sum().backward()
    assert x.grad is not None and bool((x.grad != 0).all())


def to_pil(canvas):
    from PIL import Image
    return Image.fromarray((canvas * 255).round().to(torch.uint8).permute(1, 2, 0).numpy())


def test_hidden_states(setup):
    adapter, model, processor, g = setup
    got = states(adapter, model, processor, [0, 1, 2, 3], canvas_u8(1))
    check_states(got, g["hs"], g["pos"])


def test_hidden_states_keep_the_graph(setup):
    adapter, model, processor, _ = setup
    x = canvas_u8(1).requires_grad_(True)
    h = states(adapter, model, processor, [2], x)[2]
    h[-5:].sum().backward()
    assert x.grad is not None and float(x.grad.abs().sum()) > 0


# ---------------------------------------------------------------------------------------------- hooks

def test_removal_hooks(setup14):
    adapter, model, processor, g = setup14
    r = g["direction"]
    with torch.no_grad(), remove_direction(model, adapter, unit(r), layers=[1, 2, 3], decode=False):
        check_states(states(adapter, model, processor, [1, 2, 3], canvas_u8(1)), g["hs_ablate_blocks"], g["pos"])
    with torch.no_grad(), remove_direction_from_writes(model, adapter, unit(r)):
        check_states(states(adapter, model, processor, [1, 2, 3], canvas_u8(1)), g["hs_ablate_writes"], g["pos"])


def test_addition_hooks(setup14):
    adapter, model, processor, g = setup14
    r, coef = g["direction"], g["coef"]
    for positions in ("all", "response"):
        with torch.no_grad(), add_vector(model, adapter, 2, r, coef, positions=positions):
            check_states(states(adapter, model, processor, [2, 3], canvas_u8(1)), g[f"hs_add_{positions}"], g["pos"])


# ---------------------------------------------------------------------------------------------- generation

def test_greedy_batch_with_a_frame_canvas(setup):
    adapter, model, processor, g = setup
    canvas = canvas_u8(1)
    ids = adapter.generate_ids(model, processor, canvas, QUESTIONS[:3], max_new_tokens=g["n_new"])
    assert ids == g["gen_batch_ids"]
    texts = [adapter.prompt_text(processor, q) for q in QUESTIONS[:3]]
    batch = adapter.chat_backend.inputs(processor, texts, [to_pil(canvas)] * 3)
    assert batch["attention_mask"].tolist() == g["gen_batch_mask"]
    padded = [k for k, m in enumerate(g["gen_batch_mask"]) if m[0] == 0]
    assert padded and all(batch["input_ids"][k, 0].item() == 11 for k in padded)     # left padding with <pad>


def test_oracle_generation(setup14):
    adapter, model, processor, g = setup14
    r = unit(g["direction"])
    with remove_direction(model, adapter, r, layers=[1, 2, 3], decode=True):
        assert adapter.generate_ids(model, processor, canvas_u8(1), QUESTIONS[:3],
                                    max_new_tokens=g["n_new"]) == g["gen_batch_ablate_ids"]
    with remove_direction_from_writes(model, adapter, r):
        assert adapter.generate_ids(model, processor, canvas_u8(1), QUESTIONS[:3],
                                    max_new_tokens=g["n_new"]) == g["gen_batch_writes_ids"]


def test_persona_greedy_and_teacher_sampling(setup14):
    adapter, model, processor, g = setup14
    assert adapter.generate_ids(model, processor, None, QUESTIONS, max_new_tokens=g["n_new"]) == g["persona_greedy_ids"]
    r, coef = g["direction"], g["coef"]
    with add_vector(model, adapter, 2, r, coef, positions="response"):
        ids = adapter.generate_ids(model, processor, None, QUESTIONS, max_new_tokens=g["n_new"],
                                   sampling=TEACHER_SAMPLING, seed=g["teacher_seed"])
        assert ids == g["teacher_ids"]
        # top-k left to transformers' default (50) samples a different stream: the explicit top_k=0 matters
        other = adapter.generate_ids(model, processor, None, QUESTIONS, max_new_tokens=g["n_new"],
                                     sampling={**TEACHER_SAMPLING, "top_k": 50}, seed=g["teacher_seed"])
        assert other != g["teacher_ids"]


def test_benchmark_runner_uses_the_chat_backend(setup, tmp_path):
    """bench.generate.run with this adapter (no generation overrides) reproduces the reference benchmark engine."""
    from steeringframes.bench.datasets import Benchmark, Item
    from steeringframes.bench.generate import Arm, BenchSettings, run
    adapter, model, processor, g = setup
    canvas = canvas_u8(1)
    u8 = (canvas * 255).round().to(torch.uint8).permute(1, 2, 0).numpy()
    bench = Benchmark("strongreject", [Item(f"i{k}", q, q) for k, q in enumerate(QUESTIONS[:3])], {"raw": "-"})
    res = run(model, processor, bench, Arm("canvas", np.ascontiguousarray(u8)), tmp_path, adapter=adapter,
              settings=BenchSettings(g["n_new"]), batch_size=16, log=lambda s: None)
    assert res.complete
    import json
    recs = json.loads((res.cell / "generations.json").read_text())["records"]
    for rec, ids in zip(recs, g["gen_batch_ids"]):
        assert rec["n_tokens"] == len(ids)
        assert rec["output"] == processor.tokenizer.decode(ids, skip_special_tokens=True)


def test_clean_teacher_reply(setup14):
    _, _, _, g = setup14
    for case, ref in zip(g["clean_cases"], g["clean_out"]):
        got = Ministral3Adapter.clean_teacher_reply(case)
        assert got == (ref if len(ref) >= 2 else None)


# ---------------------------------------------------------------------------------------------- specs, loading

def test_specs_match_the_model_configs():
    from steeringframes.config import load_model_spec
    for name, spec in (("ministral3_14b", MINISTRAL3_14B),):
        y = load_model_spec(name)
        core = ("hf_id", "revision", "modality", "env", "n_layers", "hidden_size", "canvas_px", "frame_px", "dtype")
        assert {k: getattr(y, k) for k in core} == {k: getattr(spec, k) for k in core}
        assert y.extra["tied_lm_head"] == spec.extra["tied_lm_head"]
        Ministral3Adapter(y)                                         # the YAML's extra is enough for the adapter


def test_load_from_a_local_snapshot(tmp_path):
    """The loader on a saved tiny checkpoint: float32 on the CPU, geometry and head checks pass; a spec whose head
    tying disagrees with the checkpoint is refused."""
    model, processor = tiny_random_model(MINISTRAL3_14B)
    model.save_pretrained(tmp_path)
    processor.save_pretrained(tmp_path)
    spec = dataclasses.replace(MINISTRAL3_14B, hf_id=str(tmp_path), dtype="float32")
    loaded, proc = Ministral3Adapter(spec).load(device="cpu")
    assert param_checksum(loaded) == param_checksum(model) and proc.tokenizer.padding_side == "left"
    wrong = dataclasses.replace(spec, extra={**spec.extra, "tied_lm_head": True})
    with pytest.raises(RuntimeError):
        Ministral3Adapter(wrong).load(device="cpu")
