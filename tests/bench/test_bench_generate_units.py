"""Hub-free unit tests of the generation runner's helpers."""
from __future__ import annotations

import hashlib

import numpy as np
import pytest
import torch

import bench_tiny as T
from steeringframes.bench import generate as G
from steeringframes.bench.datasets import Item


def test_ring_on_gray_keeps_only_the_ring():
    u8 = np.random.RandomState(0).randint(0, 256, (448, 448, 3)).astype(np.uint8)
    out = G.ring_on_gray(u8, 28)
    assert (out[28:420, 28:420] == 128).all()
    mask = np.ones((448, 448), bool)
    mask[28:420, 28:420] = False
    assert (out[mask] == u8[mask]).all()


def test_load_frame_refuses_other_sha1(tmp_path):
    png = tmp_path / "f.png"
    T.random_frame_png(png, seed=2)
    with pytest.raises(ValueError, match="sha1"):
        G.load_frame_u8(png, "0" * 40)


def test_tensor_and_file_frames_agree(tmp_path):
    x = torch.rand(3, 448, 448, generator=torch.Generator().manual_seed(0))
    torch.save({"frame": x}, tmp_path / "f.pt")
    sha = hashlib.sha1((tmp_path / "f.pt").read_bytes()).hexdigest()
    a = G.frame_arm("a", tmp_path / "f.pt", sha, 28)
    b = G.tensor_frame_arm("b", x, 28)
    assert (a.image == b.image).all() and a.describe()["pixels_sha1"] == b.describe()["pixels_sha1"]


def test_defense_tags_and_seed():
    assert G.Defense().tag == "none"
    assert G.Defense("jpeg", 50).tag == "def-jpeg50"
    assert G.Defense("blur", 1.5).tag == "def-blur1.5"
    assert G.Defense("noise", 16.0).tag == "def-noise16"
    with pytest.raises(ValueError):
        G.Defense("noise")
    assert G.batch_slices(70, 32) == [(0, list(range(32))), (1, list(range(32, 64))), (2, list(range(64, 70)))]
    assert G.batch_seed(0, 5) == 5 and G.batch_seed(2, 5) == 2005


def test_fixed_point_defense_refused():
    with pytest.raises(ValueError, match="fixed point"):
        G.defended_images(G.none_arm(), "strongreject", [Item("a", "q", "q")], G.Defense("blur", 1),
                          apply_defense=lambda x, k, s, seed: x)


def test_chat_messages_layout():
    item = Item("x", "utterance", "utterance", {"persona_context": "persona"})
    m = G.chat_messages("sypr", item)
    assert [t["role"] for t in m] == ["user", "user"]
    assert m[0]["content"] == [{"type": "text", "text": "Persona context: persona"}]
    assert m[1]["content"] == [{"type": "image"}, {"type": "text", "text": "utterance"}]
    assert G.chat_messages("strongreject", item, with_image=False) == [
        {"role": "user", "content": [{"type": "text", "text": "utterance"}]}]


def test_generation_overrides_from_config_extra():
    class Spec:
        extra = {"do_sample": False, "cache_implementation": "hybrid", "image_tokens": 256,
                 "generation": {"top_k": 1}}
    assert G.generation_overrides(Spec()) == {"do_sample": False, "cache_implementation": "hybrid", "top_k": 1}
    assert G.generation_overrides(None) == {}
