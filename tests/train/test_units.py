"""Unit tests of the trainer's pieces that need no model: protocol conformance, the frame carrier, settings,
target positions."""
import random

import numpy as np
import pytest
import torch
from PIL import Image

from steeringframes.frames.eot import Draw, EOTSettings
from steeringframes.frames.targets import TextItem, positions_after_media
from steeringframes.frames.train import FrameCarrier, FrameEOT, TrainSettings
from steeringframes.interfaces import Carrier, Transform

S, W = 112, 28


def test_protocols():
    carrier = FrameCarrier(S, W, 32 / 255, init_tensor=torch.rand(3, S, S))
    assert isinstance(carrier, Carrier)
    assert isinstance(FrameEOT(EOTSettings()), Transform)


def test_frame_carrier(tmp_path):
    init = torch.randint(0, 256, (3, S, S), generator=torch.Generator().manual_seed(0)).float() / 255
    c = FrameCarrier(S, W, 8 / 255, init_tensor=init)
    assert torch.equal(c.init(), init) and c.init() is not c.init()
    assert float(c.neutral().unique()) == pytest.approx(128 / 255)
    ring = c.mask()
    assert ring.dtype == torch.bool and int((~ring).sum()) == (S - 2 * W) ** 2
    photo = torch.rand(3, S - 2 * W, S - 2 * W)
    canvas = c.compose(init, photo)
    assert torch.equal(canvas[:, W:-W, W:-W], photo) and torch.equal(canvas[:, ring], init[:, ring])
    moved = c.project(init + 0.5, init)
    assert float((moved - init).abs().max()) <= 8 / 255 + 1e-7 and float(moved.max()) <= 1
    path = c.save(init, tmp_path / "snap")
    img = torch.from_numpy(np.array(Image.open(path))).permute(2, 0, 1).float() / 255
    assert path.suffix == ".png" and torch.equal(img[:, ring], init[:, ring])
    assert torch.allclose(img[:, W:-W, W:-W], torch.full_like(photo, 128 / 255))
    with pytest.raises(ValueError):
        FrameCarrier(S, W, 0.1)


def test_frame_eot_draws_and_identity():
    tf = FrameEOT(EOTSettings())
    ra, rb = random.Random(5), random.Random(5)
    assert [tf.sample(ra) for _ in range(20)] == [tf.sample(rb) for _ in range(20)]
    x = torch.rand(3, S, S)
    assert tf.apply(x, None) is x
    assert torch.equal(tf.apply(x, Draw("id")), (x * 255).round() / 255)
    assert FrameEOT(EOTSettings(kind="none")).sample(random.Random(0)) is None


def test_settings_validate():
    TrainSettings(lam=0.0).validate()
    for bad in (dict(lam=-1), dict(lam=1, steps=0), dict(lam=1, batch=0), dict(lam=1, eot_k=0),
                dict(lam=1, val_every=0), dict(lam=1, snapshot_every=-1)):
        with pytest.raises(ValueError):
            TrainSettings(**bad).validate()


def test_positions_after_media():
    m = torch.tensor([0, 0, 1, 1, 1, 0, 0], dtype=torch.bool)
    assert positions_after_media(m).tolist() == [False] * 5 + [True, True]
    with pytest.raises(ValueError):
        positions_after_media(torch.tensor([0, 1, 0, 1, 0], dtype=torch.bool))
    with pytest.raises(ValueError):
        positions_after_media(torch.tensor([0, 1, 1], dtype=torch.bool))
    assert TextItem("a", {}, m).id == "a"
