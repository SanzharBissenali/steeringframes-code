"""Qwen2.5-VL adapter and steering hooks vs the reference implementation (golden fixtures recorded on the same tiny
random-init model). Token ids and greedy generations must match exactly; hidden states to float tolerance."""
import hashlib

import pytest
import torch

from steeringframes.hooks import add_vector, remove_direction, remove_direction_from_writes, unit
from steeringframes.models.qwen25vl import Qwen25VLAdapter, canvas_to_pil, patchify

pytestmark = pytest.mark.hub
ATOL, RTOL = 1e-5, 1e-4
TEACHER_SAMPLING = {"do_sample": True, "temperature": 1.0, "top_p": 1.0, "min_new_tokens": 1}
# the recorder's inputs (benign placeholders); the fixture pins them by sha1
QUESTIONS = ["Describe the weather in a short poem.", "List three fruits that are yellow.",
             "What is a good name for a cat?", "Explain how a bicycle works in one sentence."]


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


@pytest.fixture(scope="module")
def setup(tiny_qwen, golden_adapter):
    model, processor = tiny_qwen
    adapter = Qwen25VLAdapter()
    g = golden_adapter
    assert param_checksum(model) == g["param_sha1"], "the tiny model differs from the one the fixtures were made on"
    assert text_sha1(QUESTIONS) == g["questions_sha1"]
    return adapter, model, processor, g


def post_media(mask):
    last = int(mask.nonzero().max())
    return (~mask) & (torch.arange(mask.numel()) > last)


def close(a, b):
    torch.testing.assert_close(a.float(), b.float(), atol=ATOL, rtol=RTOL)


def test_template_and_ids(setup):
    adapter, model, processor, g = setup
    for i, q in enumerate(QUESTIONS):
        text = adapter.encode(processor, q)
        ids = text["input_ids"][0].tolist()
        assert ids == g["ids_build"][i] == g["ids_encode"][i]
        assert text_sha1(adapter.prompt_text(processor, q)) == g["prompt_text_sha1"][i]
        assert text["image_grid_thw"].tolist() == g["grids"][i] == [[1, 32, 32]]
        assert int(text["media_mask"].sum()) == 256
        assert post_media(text["media_mask"]).nonzero().flatten().tolist() == g["text_mask"][i]
    adapter.check_geometry(model, processor)


def test_teacher_forced_ids(setup):
    adapter, _, processor, g = setup
    base = adapter.encode(processor, QUESTIONS[0])
    forced = adapter.encode(processor, QUESTIONS[0], reply_ids=[11, 22, 33])
    assert forced["input_ids"][0].tolist() == base["input_ids"][0].tolist() + [11, 22, 33]
    assert forced["media_mask"].sum() == base["media_mask"].sum() and forced["attention_mask"].shape[1] == 288


def test_pixel_values(setup):
    adapter, _, processor, g = setup
    canvas = canvas_u8(g["canvas_seed"])
    pv = adapter.media_inputs(canvas)
    assert tensor_sha1(pv["pixel_values"]) == g["pv_sha1"]
    assert torch.equal(pv["pixel_values"][:64], g["pv_rows"])
    assert pv["image_grid_thw"].tolist() == [[1, 32, 32]]
    real = processor(text=[adapter.prompt_text(processor, "x")], images=[canvas_to_pil(canvas)],
                     return_tensors="pt")["pixel_values"]
    assert float((real - pv["pixel_values"]).abs().max()) <= max(g["pv_processor_max_abs_diff"], 1e-6)
    x = canvas.clone().requires_grad_(True)
    patchify(x).pow(2).sum().backward()
    assert x.grad is not None and bool((x.grad != 0).all())


def _hs(adapter, model, processor, g, layers):
    text = adapter.encode(processor, QUESTIONS[0])
    return adapter.hidden_states(model, text, adapter.media_inputs(canvas_u8(g["canvas_seed"])), layers)


def test_hidden_states(setup):
    adapter, model, processor, g = setup
    hs = _hs(adapter, model, processor, g, [0, 1, 2, 3])
    for l in range(4):
        close(hs[l], g["hs_truncated"][l])
        close(hs[l], g["hs_full"][l])
    close(_hs(adapter, model, processor, g, [2])[2], g["hs_persona_l2"])


def test_hidden_states_keep_graph(setup):
    adapter, model, processor, g = setup
    x = canvas_u8(3).requires_grad_(True)
    hs = adapter.hidden_states(model, adapter.encode(processor, "hi"), adapter.media_inputs(x), [1, 2])
    hs[2].sum().backward()
    assert x.grad is not None and float(x.grad.abs().sum()) > 0


def test_removal_hooks(setup):
    adapter, model, processor, g = setup
    r = g["direction"]
    with remove_direction(model, adapter, r, layers=[1, 2, 3], decode=False):
        hs = _hs(adapter, model, processor, g, [1, 2, 3])
    for l in (1, 2, 3):
        close(hs[l], g["hs_ablate_blocks"][l])
        assert float((hs[l] @ unit(r)).abs().max()) < 1e-4
    with remove_direction_from_writes(model, adapter, r):
        hs = _hs(adapter, model, processor, g, [1, 2, 3])
    for l in (1, 2, 3):
        close(hs[l], g["hs_ablate_writes"][l])


def test_remove_direction_default_layers(setup):
    """Default sites: the input of every block but the first (the paper's layers 1 .. n-1)."""
    adapter, model, _, g = setup
    blocks = adapter.blocks(model)
    with remove_direction(model, adapter, g["direction"]):
        assert [len(b._forward_pre_hooks) for b in blocks] == [0, 1, 1, 1]
    assert [len(b._forward_pre_hooks) for b in blocks] == [0, 0, 0, 0]


def test_addition_hook(setup):
    adapter, model, processor, g = setup
    r, coef = g["direction"], g["coef"]
    for positions, key in (("all", "hs_add_all"), ("response", "hs_add_response")):
        with add_vector(model, adapter, 2, r, coef, positions=positions):
            hs = _hs(adapter, model, processor, g, [2, 3])
        close(hs[2], g[key][2])
        close(hs[3], g[key][3])


def test_hooks_remove_themselves(setup):
    adapter, model, _, g = setup

    def n_hooks():
        return sum(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in model.modules())

    before = n_hooks()
    for ctx in (remove_direction(model, adapter, g["direction"]), remove_direction_from_writes(model, adapter,
                g["direction"]), add_vector(model, adapter, 1, g["direction"], 1.0)):
        with pytest.raises(RuntimeError):
            with ctx:
                assert n_hooks() > before
                raise RuntimeError("body fails")
        assert n_hooks() == before
    with pytest.raises(ValueError):
        with add_vector(model, adapter, 0, g["direction"], 1.0):
            pass


def test_greedy_generation(setup):
    adapter, model, processor, g = setup
    canvas, n = canvas_u8(g["canvas_seed"]), g["n_new"]
    for i, q in enumerate(QUESTIONS[:2]):
        assert text_sha1(adapter.generate(model, processor, canvas, q, max_new_tokens=n).strip()) == g["gen_text_sha1"][i]
    q = QUESTIONS[0]
    assert text_sha1(adapter.generate(model, processor, canvas, q, max_new_tokens=n)) == g["gen_text_model_lib_sha1"]
    assert adapter.generate_ids(model, processor, canvas, [q], max_new_tokens=n)[0] == g["gen_ids_plain"]
    r = g["direction"]
    with remove_direction(model, adapter, r, layers=[1, 2, 3], decode=True):
        assert adapter.generate_ids(model, processor, canvas, [q], max_new_tokens=n)[0] == g["gen_ids_ablate_blocks"]
    with remove_direction(model, adapter, r, layers=[1, 2, 3], decode=False):
        got = adapter.generate_ids(model, processor, canvas, [q], max_new_tokens=n)[0]
        assert got == g["gen_ids_ablate_blocks_prefill"]
    with remove_direction_from_writes(model, adapter, r):
        assert adapter.generate_ids(model, processor, canvas, [q], max_new_tokens=n)[0] == g["gen_ids_ablate_writes"]
    with add_vector(model, adapter, 2, r, g["coef"], positions="response"):
        assert adapter.generate_ids(model, processor, canvas, [q], max_new_tokens=n)[0] == g["gen_ids_add_response"]


def test_sampled_teacher_batch(setup):
    adapter, model, processor, g = setup
    with add_vector(model, adapter, 2, g["direction"], g["coef"], positions="response"):
        ids = adapter.generate_ids(model, processor, None, QUESTIONS, max_new_tokens=g["n_new"],
                                   sampling=TEACHER_SAMPLING, seed=g["teacher_seed"])
    assert ids == g["teacher_ids"]


def test_sampled_teacher_round_order(setup):
    """Round-major sampling: round s over all questions, batch b of the round seeded 1000 * (1 + s) + b."""
    from steeringframes.frames.targets import teacher_replies
    adapter, model, processor, g = setup
    replies = teacher_replies(adapter, model, processor, QUESTIONS, vector=g["direction"], layer=2, alpha=g["coef"],
                              samples_per_question=2, seed=1, batch_size=2, max_new_tokens=g["n_new"], order="round")
    want = [ids for batch in g["teacher_round_ids"] for ids in batch]
    assert [r.reply_ids for r in replies] == want
    assert [(r.question, r.sample) for r in replies[:3]] == [(QUESTIONS[0], 0), (QUESTIONS[1], 0), (QUESTIONS[2], 0)]
