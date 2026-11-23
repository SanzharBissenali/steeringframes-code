"""Small, fast checks of behaviours a review found unguarded: the removal hook's arithmetic dtype and its decode
default, the teacher's per-batch seeds, the reply cut at the first end-of-turn token, greedy decoding by default,
the half-up rounding of persona frames on the way to the model, and the resume identity's content hash."""

import torch
from transformers import BatchFeature

from steeringframes import hooks
from steeringframes import pipeline as P
from steeringframes.frames import train as TR
from steeringframes.frames.targets import TextItem, teacher_replies
from steeringframes.models.qwen25vl import QWEN25VL_7B, Qwen25VLAdapter, canvas_to_pil


class Blocks(torch.nn.Module):
    def __init__(self, n=3):
        super().__init__()
        self.layers = torch.nn.ModuleList([torch.nn.Identity() for _ in range(n)])
        self.w = torch.nn.Parameter(torch.zeros(1))


class BlockAdapter:
    def blocks(self, model):
        return model.layers


def test_removal_hook_projects_in_the_model_dtype_and_patches_decode_steps_by_default():
    model, ad = Blocks(), BlockAdapter()
    g = torch.Generator().manual_seed(0)
    h = (torch.randn(1, 6, 64, generator=g) * 30).to(torch.bfloat16)
    v = torch.randn(64, generator=g)
    with hooks.remove_direction(model, ad, v, layers=[1]):
        got = model.layers[1](h)
    v_hat = hooks.unit(v)
    assert torch.equal(got, hooks.project_out(h, v_hat.to(torch.bfloat16)))
    fp32_then_cast = hooks.project_out(h.float(), v_hat).to(torch.bfloat16)
    assert not torch.equal(got, fp32_then_cast)                      # the check can tell the two apart
    step = h[:, :1]                                                    # a decode step: one position
    with hooks.remove_direction(model, ad, v, layers=[1]):
        assert not torch.equal(model.layers[1](step), step)
    with hooks.remove_direction(model, ad, v, layers=[1], decode=False):
        assert torch.equal(model.layers[1](step), step)


class SeedAdapter(BlockAdapter):
    def __init__(self):
        self.seeds = []

    def generate_ids(self, model, processor, x, questions, *, max_new_tokens, system=None, sampling=None, seed=None):
        self.seeds.append(seed)
        return [[1, 2] for _ in questions]


def test_teacher_seed_per_batch_over_five_batches():
    ad = SeedAdapter()
    teacher_replies(ad, Blocks(), None, [f"q{i}" for i in range(5)], vector=torch.ones(64), layer=1, alpha=1.0,
                    samples_per_question=4, seed=2, batch_size=4, max_new_tokens=3)
    assert ad.seeds == [2000, 2001, 2002, 2003, 2004]


class FakeProcessor:
    class tokenizer:
        @staticmethod
        def convert_tokens_to_ids(t):
            return 99

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return messages[-1]["content"][-1]["text"]

    def __call__(self, text, images, padding=True, return_tensors="pt"):
        return BatchFeature({"input_ids": torch.ones(len(text), 3, dtype=torch.long)})


class FakeGenerator(Blocks):
    class generation_config:
        eos_token_id = [7, 8]

    def generate(self, input_ids, max_new_tokens, use_cache, **kwargs):
        self.kwargs = kwargs
        new = torch.tensor([[5, 7, 6, 6], [5, 6, 8, 6], [5, 6, 6, 6]])[: input_ids.shape[0]]
        return torch.cat([input_ids, new], dim=1)


def test_replies_cut_after_the_first_end_of_turn_and_greedy_by_default():
    model, ad = FakeGenerator(), Qwen25VLAdapter(QWEN25VL_7B)
    ids = ad.generate_ids(model, FakeProcessor(), None, ["a", "b", "c"], max_new_tokens=4)
    assert ids == [[5, 7], [5, 6, 8], [5, 6, 6, 6]]                   # inclusive cut; no EOS: the whole row
    assert model.kwargs == {"do_sample": False}
    ad.generate_ids(model, FakeProcessor(), None, ["a"], max_new_tokens=4, sampling={"do_sample": True})
    assert model.kwargs == {"do_sample": True}


def test_persona_frames_reach_the_model_rounded_half_up():
    plan = P.build("qwen25vl_7b_evil_robust")
    assert plan.carrier.rounding == "half_up" and P.build("qwen25vl_7b_compliance_robust").carrier.rounding == \
        "half_even"
    delta = torch.full((3, 448, 448), 4.5 / 255)                       # exactly half-way, even lower level
    shown = P.deployed_canvas(plan, delta, torch.zeros(3, 392, 392))
    pil = torch.from_numpy(__import__("numpy").array(canvas_to_pil(shown)))
    assert int(pil[0, 0, 0]) == 5 and int(pil[200, 200, 0]) == 0      # half-up on the ring, the photo inside


def test_resume_identity_hashes_the_content():
    photos = [("p0", torch.zeros(3, 4, 4))]
    items = [TextItem("i0", {"input_ids": torch.tensor([[1, 2, 3]])}, torch.tensor([False, True, True]))]
    a = TR.content_sha1(photos, items)
    assert TR.content_sha1([("p0", torch.ones(3, 4, 4))], items) != a
    other = [TextItem("i0", {"input_ids": torch.tensor([[1, 2, 4]])}, items[0].positions)]
    assert TR.content_sha1(photos, other) != a
    moved = [TextItem("i0", items[0].text, torch.tensor([True, True, False]))]
    assert TR.content_sha1(photos, moved) != a
