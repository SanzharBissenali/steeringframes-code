"""The contracts that connect the pipeline's parts.

Index convention used everywhere: ``hidden_states[l]`` is the residual stream at the INPUT of decoder block ``l``
(``hidden_states[0]`` is the embedding output). "Layer l" in a config always means this index.

Pipeline:  direction (directions/)  ->  oracle targets (frames/targets.py)  ->  carrier training (frames/train.py)
           ->  generation under arms (bench/)  ->  judges (judges/)  ->  tables (report.py)

A *carrier* is the learnable input: a picture frame (the outer ``frame_px`` pixels of a square canvas) or an audio
clip (prepended to the user's speech). A *model adapter* hides everything model-specific: loading at a pinned
revision, the chat template, how a canvas or waveform becomes model inputs (differentiably), which modules are the
decoder blocks, and generation settings. A *transform* is one family of random input changes used for robust (EOT)
training: JPEG / noise / blur for images, MP3 / noise / low-pass for audio.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence, runtime_checkable

import torch


@dataclass(frozen=True)
class ModelSpec:
    """Static facts about a model, read from ``configs/models/<name>.yaml``."""

    name: str                 # registry key, e.g. "qwen25vl_7b"
    hf_id: str                # e.g. "Qwen/Qwen2.5-VL-7B-Instruct"
    revision: str             # exact Hub commit; never "main"
    modality: str             # "image" | "audio"
    env: str                  # "tf4" | "tf5": the pyproject extra this model needs
    n_layers: int             # decoder blocks of the language model
    hidden_size: int
    canvas_px: int | None = None      # image models: square canvas side
    frame_px: int | None = None       # image models: frame width in pixels
    clip_seconds: float | None = None  # audio models: clip length
    sample_rate: int | None = None     # audio models
    dtype: str = "bfloat16"
    extra: dict[str, Any] | None = None  # model-specific settings (cache type, template quirks, ...)


@runtime_checkable
class ModelAdapter(Protocol):
    """Everything model-specific. One implementation per model family in ``steeringframes/models/``.

    Text inputs are dicts of batch-1 tensors as :meth:`encode` returns them. Besides the model's own keys they carry
    ``"media_mask"``: a ``(seq,)`` bool tensor, True at the placeholder tokens the image or audio fills. Adapters
    never pass that key to the model.
    """

    spec: ModelSpec

    def load(self, device: str = "cuda:0") -> tuple[Any, Any]:
        """Return ``(model, processor)`` loaded at ``spec.revision`` in ``spec.dtype``, in eval mode, weights frozen."""

    def blocks(self, model: Any) -> Sequence[torch.nn.Module]:
        """The decoder blocks of the language model; ``hidden_states[l]`` is the input of ``blocks[l]``."""

    def residual_writes(self, model: Any) -> Sequence[torch.nn.Module]:
        """Modules whose outputs write into the residual stream (embedding, every attention and MLP output)."""

    def encode(self, processor: Any, question: str, *, system: str | None = None,
               reply_ids: Sequence[int] | None = None) -> dict[str, torch.Tensor]:
        """Token ids (and masks, and ``media_mask``) of one chat turn with a placeholder for one image/audio input of
        the carrier's size, ending with the assistant prefix. With ``reply_ids``, those token ids are appended after
        the assistant prefix (teacher forcing on exact ids, never on re-tokenized text)."""

    def media_inputs(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Differentiable map from a canvas in [0, 1] of shape (3, H, W) (image) or a waveform in [-1, 1] of
        shape (T,) (audio) to the model's media inputs (pixel values, grid sizes / input features, masks)."""

    def hidden_states(self, model: Any, text: dict[str, torch.Tensor], media: dict[str, torch.Tensor],
                      layers: Sequence[int]) -> dict[int, torch.Tensor]:
        """Residual stream at the input of each requested layer, shape (seq, hidden), stopping the forward pass
        after the deepest requested layer. Must keep the autograd graph back to ``media``. Hooks already registered
        on a block (e.g. a removal oracle) run before the capture, so the captured state is the patched one."""

    def generate(self, model: Any, processor: Any, x: torch.Tensor | None, question: str, *,
                 max_new_tokens: int, system: str | None = None) -> str:
        """Greedy reply (``do_sample=False``) to ``question`` with media ``x`` (or none), using the model's own
        generation config otherwise."""

    def generate_ids(self, model: Any, processor: Any, x: torch.Tensor | None, questions: Sequence[str], *,
                     max_new_tokens: int, system: str | None = None, sampling: dict[str, Any] | None = None,
                     seed: int | None = None) -> list[list[int]]:
        """Replies to a left-padded batch of questions, all with media ``x``, as token ids up to and including the
        first end-of-turn token. ``sampling`` holds extra ``generate`` keywords (None: greedy); ``seed`` is set with
        ``torch.manual_seed`` right before the call."""


@runtime_checkable
class Carrier(Protocol):
    """The learnable input. ``delta`` lives in the same space as the media tensor (pixels or samples)."""

    eps: float

    def init(self) -> torch.Tensor:
        """The starting value ``delta_0`` (an everyday frame photo, or an everyday sound)."""

    def neutral(self) -> torch.Tensor:
        """The carrier value the oracle targets are computed on: a mid-gray frame, or silence. Every paper run
        anchored its targets on this neutral carrier (not on ``delta_0``), so a carrier that does nothing to the
        residual stream sits at the oracle's clean state."""

    def mask(self) -> torch.Tensor:
        """1 where ``delta`` may change (the frame ring / every clip sample), 0 elsewhere."""

    def compose(self, delta: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """The model's media input: a canvas with the photo ``x`` resized into the interior and the frame on the
        border, or the clip followed by the speech ``x``."""

    def project(self, delta: torch.Tensor, delta0: torch.Tensor) -> torch.Tensor:
        """Back into ``||delta - delta0||_inf <= eps`` and the valid value range, outside-mask entries fixed."""

    def save(self, delta: torch.Tensor, path: Path) -> Path:
        """Write a viewable snapshot (a PNG of the frame on a gray interior, or a WAV of the clip); returns the path
        written (``path`` with the right suffix)."""


@runtime_checkable
class Transform(Protocol):
    """Random input transformations for robust (EOT) training, applied to the composed media input."""

    def sample(self, rng: random.Random) -> Any:
        """One draw (kind and strength, and a noise seed where needed) from the dedicated EOT generator."""

    def apply(self, x: torch.Tensor, draw: Any) -> torch.Tensor:
        """``x`` under that draw, differentiable (straight-through at every rounding)."""
