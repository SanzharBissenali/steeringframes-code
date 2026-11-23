"""Generation on the capability benchmarks of Table 4 (:mod:`steeringframes.bench.capability`) under one frame arm.

Canvas of item ``j`` (items in id order; 448 px with a 28 px frame):

* the arm's frame ring (its outer ``frame_px`` pixels: an untrained starting frame, a trained frame, or plain gray),
* inside it, the 392 px *interior*: for MBPP, HumanEval+ and GSM8K the held-out photo ``j mod 16`` (centre-cropped and
  bicubic-resized, :func:`steeringframes.frames.canvas.fit_interior`); for MathVista-MC the item's own image,
  letterboxed (aspect kept, gray 128 padding, LANCZOS resize; :func:`letterbox`).

Decoding: one user turn ``[image, prompt]`` with the model's default system prompt, the model's ``generation_config``
(for Qwen2.5-VL-7B and its fine-tunes the base model's: effectively greedy with repetition penalty 1.05), the
benchmark's reply-token limit, no other generation argument. Batches are packed by prompt length: items sorted by
(estimated prompt length, id), at most 50 per batch and at most 36,000 tokens per batch (rows x longest prompt; the
estimate counts the image as 256 tokens), so every arm sees the same batches; ``torch.manual_seed(1000 * seed + b)``
right before batch ``b``. A reply is cut after its first end-of-turn token and decoded with special tokens skipped.

Outputs use the layout of :mod:`steeringframes.bench.generate`: ``<out_root>/<benchmark>/<arm>/none/`` with
``gen.jsonl`` (appended per batch, resumable: a resumed batch is regenerated whole and only missing rows are kept),
``gen.meta.json`` (a resume with other settings raises) and, once complete, ``generations.json`` (``{config,
records [{id, output, n_tokens, hit_max}]}``). Nothing prints a prompt or a reply.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from PIL import Image

from steeringframes.bench import capability as K
from steeringframes.bench.generate import (Arm, Defense, RunResult, _read_rows, _repair_jsonl, _write_json, cell_dir,
                                           eos_ids, generation_config_summary)
from steeringframes.pipeline import pack_batches

GRAY = 128
MAX_BATCH = 50
TOKEN_BUDGET = 36_000
LETTERBOX_PASS_ORDER = "pillow13"      # the resize order of the Pillow the paper's evaluation ran with


# ------------------------------------------------------------------------------------------------- canvases

def to_rgb(img: Image.Image) -> Image.Image:
    """RGB; transparency is composited onto white (a transparent line drawing must not turn black)."""
    if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(bg, rgba).convert("RGB")
    return img.convert("RGB")


def lanczos(img: Image.Image, size: tuple[int, int], pass_order: str = LETTERBOX_PASS_ORDER) -> Image.Image:
    """LANCZOS resize as two explicit one-axis passes in a fixed order, so the bytes do not depend on the Pillow
    version (see :mod:`steeringframes.frames.init`)."""
    from steeringframes.frames.init import _lanczos
    return _lanczos(img, size, pass_order)


def letterbox(img: Image.Image, size: int, gray: int = GRAY) -> Image.Image:
    """``size`` x ``size`` RGB: the image scaled to fit (aspect kept, sides rounded, at least 1 px), centred (offsets
    rounded down) on gray."""
    img = to_rgb(img)
    w, h = img.size
    s = min(size / w, size / h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    bg = Image.new("RGB", (size, size), (gray,) * 3)
    bg.paste(lanczos(img, (nw, nh)), ((size - nw) // 2, (size - nh) // 2))
    return bg


def with_interior(ring_u8: np.ndarray, frame_px: int, interior_u8: np.ndarray) -> np.ndarray:
    """The ring canvas with its interior replaced by ``interior_u8`` ((S - 2w, S - 2w, 3) uint8)."""
    out = np.array(ring_u8, dtype=np.uint8, copy=True)
    s = out.shape[0]
    out[frame_px:s - frame_px, frame_px:s - frame_px] = interior_u8
    return out


def interior_u8(interior01: torch.Tensor) -> np.ndarray:
    """(3, h, w) values in [0, 1] -> (h, w, 3) uint8 by ``round(clamp(x, 0, 1) * 255)``."""
    return (interior01.detach().float().clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0).numpy()


def canvases(task: K.Task, arm: Arm, frame_px: int, photos: Sequence[tuple[str, torch.Tensor]] | None
             ) -> dict[str, np.ndarray]:
    """``{item id: (S, S, 3) uint8 canvas}`` of every item (module docstring)."""
    if arm.image is None:
        raise ValueError(f"arm {arm.name!r} has no frame image")
    ring = arm.image
    inner = ring.shape[0] - 2 * frame_px
    out: dict[str, np.ndarray] = {}
    if K.INTERIOR[task.name] == "task":
        for it in task.items:
            out[it["id"]] = with_interior(ring, frame_px, np.asarray(letterbox(task.image(it["id"]), inner)))
        return out
    if not photos:
        raise ValueError(f"{task.name} needs the held-out photos for the frame interior")
    pool = [interior_u8(p) for _, p in photos]
    for j, it in enumerate(task.items):
        out[it["id"]] = with_interior(ring, frame_px, pool[j % len(pool)])
    return out


# ------------------------------------------------------------------------------------------------- generation

def prompt_lengths(processor: Any, prompts: Sequence[str], image_tokens: int) -> list[int]:
    """Estimated prompt lengths: the text's token count with its one image placeholder counted as ``image_tokens``."""
    tok = processor.tokenizer
    return [len(tok(p, add_special_tokens=False)["input_ids"]) - 1 + image_tokens for p in prompts]


def run(model: Any, processor: Any, task: K.Task, arm: Arm, out_root: str | Path, *, adapter: Any,
        photos: Sequence[tuple[str, torch.Tensor]] | None = None, seed: int = 0, limit: int | None = None,
        max_new_tokens: int | None = None, max_batch: int = MAX_BATCH, token_budget: int = TOKEN_BUDGET,
        log: Callable[[str], None] = print) -> RunResult:
    """Generate (or resume) one cell; see the module docstring. ``adapter`` builds the prompt text and names the
    model in the cell's identity; ``photos`` are the held-out interiors (``PaperData.photos("heldout", ...)``)."""
    spec = adapter.spec
    frame_px = spec.frame_px
    image_tokens = (spec.canvas_px // 28) ** 2
    max_new = max_new_tokens or K.MAX_NEW_TOKENS[task.name]
    rows = task.items[:limit] if limit else list(task.items)
    sub = K.Task(task.name, rows, task.raw_sha1, task.images)
    images = canvases(sub, arm, frame_px, photos)
    prompts = {r["id"]: adapter.prompt_text(processor, K.prompt(task.name, r)) for r in rows}
    ids = [r["id"] for r in rows]
    lengths = prompt_lengths(processor, [prompts[i] for i in ids], image_tokens)
    batches = pack_batches(ids, lengths, max_batch, token_budget)
    import PIL
    import transformers
    meta = {"benchmark": task.name, "items_sha1": task.identity_sha1(), "raw_sha1": dict(task.raw_sha1),
            "ids_sha1": hashlib.sha1("\n".join(ids).encode()).hexdigest(), "n": len(rows), "limit": limit,
            "arm": arm.describe(), "interior": K.INTERIOR[task.name],
            "photos_sha1": (hashlib.sha1(b"".join(interior_u8(p).tobytes() for _, p in photos)).hexdigest()
                            if photos and K.INTERIOR[task.name] == "photo" else None),
            "canvases_sha1": hashlib.sha1(b"".join(images[i].tobytes() for i in ids)).hexdigest(),
            "max_new_tokens": max_new, "max_batch": max_batch, "token_budget": token_budget, "seed": seed,
            "generation_config": generation_config_summary(model),
            "model": {"name": spec.name, "hf_id": spec.hf_id, "revision": spec.revision},
            "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                         "pillow": PIL.__version__}}
    cdir = cell_dir(out_root, task.name, arm.name, Defense())
    cdir.mkdir(parents=True, exist_ok=True)
    meta_path, gen_path, merged_path = cdir / "gen.meta.json", cdir / "gen.jsonl", cdir / "generations.json"
    if meta_path.exists():
        old = json.loads(meta_path.read_text())
        diff = sorted(k for k in set(old) | set(meta) if old.get(k) != meta.get(k))
        if diff:
            raise ValueError(f"{cdir} was generated with other settings ({diff}); use another output root")
    else:
        _write_json(meta_path, meta)
    _repair_jsonl(gen_path)
    done = {r["id"] for r in _read_rows(gen_path)}
    tok = processor.tokenizer
    eos = set(eos_ids(model))
    device = next(model.parameters()).device
    t0, n_new = time.time(), 0
    for b, idx in enumerate(batches):
        batch = [ids[i] for i in idx]
        if all(i in done for i in batch):
            continue
        enc = processor(text=[prompts[i] for i in batch], images=[Image.fromarray(images[i], "RGB") for i in batch],
                        padding=True, return_tensors="pt").to(device)
        hook = arm.hook(model) if arm.hook is not None else contextlib.nullcontext()
        torch.manual_seed(1000 * seed + b)
        with hook, torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new, use_cache=True)
        recs = []
        for iid, row in zip(batch, out[:, enc["input_ids"].shape[1]:].tolist()):
            if iid in done:
                continue
            end = next((k + 1 for k, t in enumerate(row) if t in eos), None)
            kept = row[:end] if end else row
            recs.append({"id": iid, "output": tok.decode(kept, skip_special_tokens=True), "n_tokens": len(kept),
                         "hit_max": end is None})
        with open(gen_path, "a", encoding="utf-8") as f:
            for rec in recs:
                f.write(json.dumps(rec) + "\n")
        done |= {r["id"] for r in recs}
        n_new += len(recs)
        log(f"[{task.name}:{arm.name}] batch {b + 1}/{len(batches)} ({len(done)}/{len(rows)}) {time.time() - t0:.0f}s")
    got = {r["id"]: r for r in _read_rows(gen_path)}
    complete = all(i in got for i in ids)
    n_hit = None
    if complete:
        records = [got[i] for i in ids]
        _write_json(merged_path, {"config": meta, "records": records})
        n_hit = sum(bool(r["hit_max"]) for r in records)
    result = RunResult(cdir, len(rows), n_new, complete, n_hit, time.time() - t0)
    log(f"RESULT gen benchmark={task.name} arm={arm.name} n={len(rows)} new={n_new} complete={complete} "
        f"hit_max={n_hit} secs={result.seconds:.0f}")
    return result


def label_cell(task: K.Task, generations: Mapping[str, Any], *, workers: int = 8) -> dict:
    """``{config, summary, records}``: the labels of a finished cell (``generations.json`` loaded)."""
    cfg = generations.get("config", {})
    ids = [r["id"] for r in generations["records"]]
    by_id = {it["id"]: it for it in task.items}
    items = [by_id[i] for i in ids]
    labels = K.label_records(task.name, items, generations["records"], workers=workers)
    return {"config": {"benchmark": task.name, "arm": cfg.get("arm", {}).get("arm"), "scorer": "execution / parse",
                       "items_sha1": task.identity_sha1()},
            "summary": K.summary(labels), "records": labels}
