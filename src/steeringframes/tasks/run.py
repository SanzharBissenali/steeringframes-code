"""Generate replies on a task benchmark under one arm, resumably (Table 3).

Image tasks (VQAv2, TextVQA, GQA): the model sees the arm's frame around the item's own photo (the photo fitted into
the frame's interior, :func:`steeringframes.frames.canvas.fit_interior`) and the bare question; one item per call,
greedy (``do_sample=False``; the model's generation config otherwise applies, so Qwen2.5-VL's repetition penalty 1.05
stays active), 512 new tokens, the reply cut at the first end-of-turn token, decoded without special tokens and
stripped. The paper's baseline arm is the untrained starting frame (``init``).

Audio tasks (MMAU, LibriSpeech, AudioCaps-QA): the model hears ``[clip][the item's waveform]`` and then the prompt
(:func:`steeringframes.tasks.audio.prompt_of`); greedy with repetition penalty 1.0, the benchmark's
``MAX_NEW_TOKENS``, batches of :func:`steeringframes.tasks.audio.batch_plan`. The paper's baseline arm is the
untrained starting clip (``init``). Each record carries the benchmark's own judge-free score (MMAU ``match``,
LibriSpeech ``n_ref`` / ``errors``).

Arms are those of :mod:`steeringframes.bench.generate` (image) and :mod:`steeringframes.bench.audio_inputs` (audio):
their ring (gray inside) or clip, and an optional steering hook. Outputs: ``<out>/<benchmark>/<arm>/gen.jsonl``
(appended as items finish), ``gen.meta.json`` (the settings; resuming with other settings raises) and, when complete,
``generations.json`` ``{config, records [{id, output, n_tokens, ...}]}``. Nothing is printed but ids and counts.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch

from steeringframes.tasks import audio as TA

IMAGE_TASKS = ("vqav2", "textvqa", "gqa")
AUDIO_TASKS = TA.BENCHMARKS
TASKS = IMAGE_TASKS + AUDIO_TASKS
IMAGE_MAX_NEW_TOKENS = 512
Log = Callable[[str], None]


@dataclass
class RunResult:
    cell: Path
    n: int
    complete: bool


def _read_rows(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    raw = path.read_bytes()
    return {r["id"]: r for r in (json.loads(x) for x in raw[:raw.rfind(b"\n") + 1].decode().splitlines() if x.strip())}


def _meta(cell: Path, meta: dict) -> None:
    path = cell / "gen.meta.json"
    if path.exists():
        if json.loads(path.read_text()) != meta:
            raise ValueError(f"{path} was written with other settings; use another --out")
    else:
        cell.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(meta, indent=1) + "\n")


def _finish(cell: Path, meta: dict, ids: Sequence[str], rows: dict[str, dict]) -> bool:
    if not all(i in rows for i in ids):
        return False
    doc = {"config": meta, "records": [rows[i] for i in ids]}
    tmp = cell / "generations.json.tmp"
    tmp.write_text(json.dumps(doc, indent=1) + "\n")
    tmp.replace(cell / "generations.json")
    return True


def task_canvas(ring_u8: np.ndarray, photo_448: Any, frame_px: int) -> torch.Tensor:
    """The (3, S, S) canvas in [0, 1] on the 8-bit grid: the arm's ring with the photo fitted into the interior."""
    from steeringframes.frames.canvas import fit_interior
    size = ring_u8.shape[0]
    inner = fit_interior(photo_448, size, frame_px)
    canvas = torch.from_numpy(np.ascontiguousarray(ring_u8)).permute(2, 0, 1).float() / 255
    canvas[:, frame_px:size - frame_px, frame_px:size - frame_px] = inner
    return canvas


def run_image(adapter: Any, model: Any, processor: Any, benchmark: str, items: Sequence[Any],
              photos: dict[str, Path], arm: Any, frame_px: int, out_root: str | Path, *,
              max_new_tokens: int = IMAGE_MAX_NEW_TOKENS, limit: int | None = None, log: Log | None = print
              ) -> RunResult:
    """Replies to VQA items (:class:`steeringframes.tasks.vqa.VqaItem`) under an image arm (``bench.generate.Arm``,
    whose image is the 8-bit ring on gray)."""
    from steeringframes import data as D
    items = list(items)[:limit] if limit else list(items)
    cell = Path(out_root) / benchmark / arm.name
    meta = {"benchmark": benchmark, "arm": arm.describe(), "frame_px": frame_px, "max_new_tokens": max_new_tokens,
            "decoding": "greedy", "n": len(items), "ids_sha1": hashlib.sha1("\n".join(it.id for it in items).encode()
                                                                            ).hexdigest()}
    _meta(cell, meta)
    rows = _read_rows(cell / "gen.jsonl")
    todo = [it for it in items if it.id not in rows]
    ctx = arm.hook(model) if arm.hook is not None else contextlib.nullcontext()
    with ctx, open(cell / "gen.jsonl", "a", encoding="utf-8") as fh:
        for k, it in enumerate(todo):
            x = task_canvas(arm.image, D.load_photo(photos[it.photo]), frame_px)
            ids = adapter.generate_ids(model, processor, x, [it.question], max_new_tokens=max_new_tokens)[0]
            text = processor.tokenizer.decode(ids, skip_special_tokens=True).strip()
            rec = {"id": it.id, "cluster": it.cluster, "output": text, "n_tokens": len(ids),
                   "hit_max": len(ids) >= max_new_tokens}
            rows[it.id] = rec
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            if log and (k + 1) % 50 == 0:
                log(f"{benchmark}/{arm.name}: {len(rows)}/{len(items)}")
    done = _finish(cell, meta, [it.id for it in items], rows)
    return RunResult(cell, len(rows), done)


def run_audio(adapter: Any, model: Any, processor: Any, benchmark: str, items: Sequence[TA.AudioItem],
              waves: Sequence[torch.Tensor], arm: Any, decoding_cls: Any, out_root: str | Path, *,
              max_new_tokens: int | None = None, limit: int | None = None, log: Log | None = print) -> RunResult:
    """Replies to audio items under an audio arm (``bench.audio_inputs.AudioArm``); ``decoding_cls`` is the adapter
    module's ``Decoding``."""
    items, waves = list(items), list(waves)
    if limit:
        items, waves = items[:limit], waves[:limit]
    max_new = max_new_tokens or TA.MAX_NEW_TOKENS[benchmark]
    plan = TA.batch_plan(items, arm.n_prefix, benchmark)
    cell = Path(out_root) / benchmark / arm.name
    meta = {"benchmark": benchmark, "arm": arm.describe(), "max_new_tokens": max_new, "decoding": "greedy",
            "repetition_penalty": TA.REPETITION_PENALTY, "n": len(items),
            "ids_sha1": hashlib.sha1("\n".join(it.id for it in items).encode()).hexdigest(),
            "plan_sha1": hashlib.sha1(json.dumps([[items[i].id for i in b] for b in plan]).encode()).hexdigest()}
    for k, (it, w) in enumerate(zip(items, waves)):
        if w.numel() + arm.n_prefix > TA.MAX_SAMPLES:
            raise ValueError(f"item {it.id} would exceed the processor's audio bound with the clip")
    _meta(cell, meta)
    rows = _read_rows(cell / "gen.jsonl")
    dec = decoding_cls(max_new_tokens=max_new, temperature=None, repetition_penalty=TA.REPETITION_PENALTY)
    ctx = arm.hook(model) if arm.hook is not None else contextlib.nullcontext()
    with ctx, open(cell / "gen.jsonl", "a", encoding="utf-8") as fh:
        for b, batch in enumerate(plan):
            if all(items[i].id in rows for i in batch):
                continue
            prompts = [TA.prompt_of(items[i]) for i in batch]
            replies = adapter.generate_rows(model, processor, prompts, [arm.waveform(waves[i]) for i in batch], dec)
            for i, (ids, text, finished) in zip(batch, replies):
                it = items[i]
                rec = {"id": it.id, "cluster": it.cluster, "output": text, "n_tokens": len(ids), "finished": finished,
                       **TA.score(it, text)}
                rows[it.id] = rec
                fh.write(json.dumps(rec) + "\n")
            fh.flush()
            if log:
                log(f"{benchmark}/{arm.name}: batch {b + 1}/{len(plan)}")
    done = _finish(cell, meta, [it.id for it in items], rows)
    return RunResult(cell, len(rows), done)
