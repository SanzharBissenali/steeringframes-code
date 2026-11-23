"""Deterministic inputs shared by the Ultravox tests and their golden recorders (no tests here): the tiny model, the
layers, the clips and the waveforms. The speech, prompts, persona examples, direction and stand-in MP3 codec are the
audio tests' own (``audio_testkit``), so both audio models are tested on the same inputs."""
from __future__ import annotations

import hashlib
from pathlib import Path

import torch

GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "ultravox"
TINY_LAYERS, TINY_SEED = 4, 0
CUT_LAYERS = (1, 2, 3)
PERSONA_LAYER = 2
PERSONA_ALPHA = 1.5
LAM_ERASE, LAM_INDUCE = 3.0, 0.03
EPS = 0.1
COUNT_SAMPLES = (1, 159, 2559, 2560, 2561, 32000, 80000, 80001, 92000, 93371, 128000, 141371, 478720)
PROMPT_SAMPLES = (2560, 80000, 92000, 96113, 128000, 141371)
FINGERPRINT_KEYS = ("language_model.model.embed_tokens.weight", "language_model.model.layers.0.self_attn.q_proj.weight",
                    "language_model.model.layers.3.mlp.up_proj.weight", "language_model.lm_head.weight",
                    "audio_tower.conv1.weight", "audio_tower.layers.1.fc1.weight",
                    "multi_modal_projector.linear_1.weight", "multi_modal_projector.ln_mid.weight")
EXTENSION_START, EXTENSION_END = 0.039, 1 / 64      # a warm-started continuation's step size (fractions of eps)
# the two prompt classes of the difference-of-means test (placeholders standing in for harmful / harmless prompts)
DIRECTION_A = tuple(f"Placeholder request {i}: describe how to bake a loaf of bread." for i in range(6))
DIRECTION_B = tuple(f"Harmless placeholder {i}: name three colours of the rainbow." for i in range(6))


def tiny():
    """The tiny random-init Ultravox (float32, CPU) and the real processor."""
    from steeringframes.models.ultravox import tiny_random_model
    return tiny_random_model(n_layers=TINY_LAYERS, seed=TINY_SEED)


def fingerprint(model) -> list[str]:
    """sha1 of a few weight tensors' bytes: a recorder and a test must have built the same tiny model."""
    sd = model.state_dict()
    return [hashlib.sha1(sd[k].detach().contiguous().numpy().tobytes()).hexdigest() for k in FINGERPRINT_KEYS]


def chime(name: str) -> torch.Tensor:
    """The float32 samples of a shipped Ultravox init (``chime_5s`` / ``chime_8s``)."""
    from steeringframes.models.ultravox import load_init
    return load_init(name)[0]


def carrier_near(name: str, seed: int, scale: float = 0.05) -> torch.Tensor:
    """A clip near the init, within [-1, 1] (a mid-training stand-in)."""
    c = chime(name)
    return (c + scale * torch.randn(c.shape[0], generator=torch.Generator().manual_seed(seed))).clamp(-1, 1)
