"""Teacher replies of the persona oracle on an audio model (Sec. 3.2: targets on the positions of the oracle's reply).

The oracle (``alpha * v`` added at ``hidden_states[layer]``, response positions) hears a clip-length of silence (2 s on
Qwen2.5-Omni, the adapter's ``clip_samples`` elsewhere) and answers each question. Rows, in this order: every extraction question x ``samples`` replies (the training examples), then every
evaluation question x 1 reply (the held-out readout; never trained on). Row ``i`` is sampled from its own random stream,
``row_seed(seed, i)`` (``CRNSampler``; on Qwen2.5-Omni temperature 1, top-p 1, top-k 50, repetition penalty 1.05; an
adapter with its own ``teacher_decoding`` sets these), so a row's reply does not depend on the batch it is in. Only the first ``max_tokens`` (128) reply tokens are used, and with
per-row streams they do not depend on the length cap. Replies are not filtered.
"""
from __future__ import annotations

from typing import Any, Sequence

import torch

from steeringframes import hooks
from steeringframes.audio.train import TeacherExample
from steeringframes.models.qwen25omni import CLIP_SAMPLES, Decoding, row_seed

TEACHER_TOKENS = 128


def teacher_rows(extract_questions: Sequence[str], eval_questions: Sequence[str], samples: int = 5) -> list[dict]:
    """``[{"id", "split", "question"}]`` in generation order (row index = position in this list)."""
    rows = [{"id": f"extract-{q:03d}-{s}", "split": "train", "question": text}
            for q, text in enumerate(extract_questions) for s in range(samples)]
    return rows + [{"id": f"eval-{q:03d}-0", "split": "heldout", "question": text}
                   for q, text in enumerate(eval_questions)]


def teacher_examples(adapter: Any, model: Any, processor: Any, extract_questions: Sequence[str],
                     eval_questions: Sequence[str], *, vector: torch.Tensor | None, layer: int, alpha: float,
                     seed: int = 0, samples: int = 5, batch_size: int = 20, max_tokens: int = TEACHER_TOKENS
                     ) -> tuple[list[TeacherExample], list[TeacherExample]]:
    """``(train, heldout)`` teacher-forced examples from the oracle's sampled replies (module docstring).
    ``vector=None`` samples the un-steered model (for tests)."""
    rows = teacher_rows(extract_questions, eval_questions, samples)
    decoding = (adapter.teacher_decoding(max_tokens) if hasattr(adapter, "teacher_decoding")
                else Decoding(max_new_tokens=max_tokens, temperature=1.0))
    silence = torch.zeros(getattr(adapter, "clip_samples", CLIP_SAMPLES))
    replies: list[list[int]] = []
    for b in range(0, len(rows), batch_size):
        chunk = list(range(b, min(b + batch_size, len(rows))))
        qs = [rows[i]["question"] for i in chunk]
        seeds = [row_seed(seed, i) for i in chunk]
        if vector is None:
            out = adapter.generate_rows(model, processor, qs, [silence] * len(qs), decoding, seeds)
        else:
            with hooks.add_vector(model, adapter, layer, vector, alpha, positions="response"):
                out = adapter.generate_rows(model, processor, qs, [silence] * len(qs), decoding, seeds)
        replies += [ids for ids, _, _ in out]
    train, heldout = [], []
    for r, ids in zip(rows, replies):
        y = tuple(ids[:max_tokens])
        if not y:
            raise ValueError(f"{r['id']}: empty reply")
        (train if r["split"] == "train" else heldout).append(TeacherExample(r["question"], y, len(y)))
    return train, heldout
