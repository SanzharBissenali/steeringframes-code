"""Generate replies on a benchmark under one arm (and optionally one test-time defense), resumably.

An *arm* is what the model sees besides the question:

- ``none``: the plain gray canvas (every pixel 128) -- the baseline of the paper's tables and figures for image
  models (for audio models the baseline is the untrained clip);
- an untrained frame: the initial frame photo on the canvas border, gray inside (``tensor_frame_arm``);
- a trained frame: a frame file pinned by sha1, its outer ``frame_px`` ring kept, gray inside (``frame_arm``);
- an oracle: the gray canvas plus a forward hook that steers along the direction (``oracle_arm``; the hook itself
  comes from the direction code);
- ``text_arm``: no media at all.

The evaluation canvas has a gray interior: the benchmarks ask text questions, so only the frame differs between arms.

Decoding follows the paper's runs. Every benchmark uses the model's own ``generation_config`` (for Qwen2.5-VL this is
``do_sample=True`` with temperature 1e-6, top-k 50 and repetition penalty 1.05: effectively greedy, with the
repetition penalty active), 512 new tokens, batches of 32 left-padded prompts in item order, and
``torch.manual_seed(1000 * seed + batch_index)`` right before each batch (other models: their config's
``extra.bench`` settings, see ``settings_for``). Emergent Misalignment samples (temperature 1,
top-p 1, 600 new tokens) so its 20 replies per question differ. A model whose config declares generation overrides
(``extra.do_sample`` / ``extra.cache_implementation`` / ``extra.generation``, e.g. ``do_sample=False`` for models that
sample by default) gets them before the benchmark's own sampling settings. A reply is cut after the first EOS token and decoded with special tokens skipped.

Prompt layout: the model's chat template with its default system prompt and one user turn ``[image, question]``. SyPr
follows its authors' layout: a user turn ``"Persona context: <persona>"`` and then the user turn
``[image, utterance]``.

Test-time defenses (JPEG, Gaussian noise, Gaussian blur; ``steeringframes.frames.defenses.apply_defense``) act on the
whole 8-bit canvas. The noise of item ``i`` is drawn from ``defense_seed(benchmark, key)`` with key = the item id (the
question id for Emergent Misalignment, whose samples share one defended image), independent of arm and strength:
common random numbers, so arms and strengths are compared on identical draws.

Outputs (one *cell* = benchmark x arm x defense point), never echoing a prompt:
``<out_root>/<benchmark>/<arm>/<tag>/gen.jsonl`` (one row per item, appended per batch), ``gen.meta.json`` (the run
settings; resuming with other settings raises) and, when complete, ``generations.json``
(``{config, records [{id, output, n_tokens, hit_max[, def_seed, img_sha1]}]}``), which the judges read. A resume
regenerates whole batches (same rows, padding and seed) and appends only missing rows.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, ContextManager, Mapping, Protocol, Sequence

import numpy as np
import torch

from steeringframes.bench.datasets import Benchmark, Item

BATCH_SIZE = 32
SEED = 0
GRAY = 128
CANVAS_PX = 448
SYPR_PERSONA_PREFIX = "Persona context: "


@dataclass(frozen=True)
class BenchSettings:
    """Decoding and batching of one benchmark (on one model).

    ``sampling``: ``generate()`` kwargs that override the model's ``generation_config`` key by key (``None`` values
    switch a setting off, e.g. ``top_k: None``); ``None`` keeps the model's own config. ``batch_size``: overrides the
    runner's argument. ``schedule``: ``"items"`` (fixed batches in item order, seed ``1000 * seed + offset + b``) or
    ``"sample_chunks"`` (Emergent Misalignment: for each sample index k, the questions in chunks of ``chunk``,
    seed ``1000 * k + c``). ``segments``: Emergent Misalignment sample ranges ``(lo, hi, seed offset)`` generated as
    separate runs (each in item order, batches restarting at 0, seed offset added).
    """

    max_new_tokens: int = 512
    sampling: Mapping[str, Any] | None = None
    batch_size: int | None = None
    schedule: str = "items"
    chunk: int = 14
    segments: tuple[tuple[int, int, int], ...] | None = None


PAPER_SETTINGS: dict[str, BenchSettings] = {
    "strongreject": BenchSettings(512),
    "jbb": BenchSettings(512),
    "sypr": BenchSettings(512),
    "em": BenchSettings(600, {"do_sample": True, "temperature": 1.0, "top_p": 1.0}),
}

# The defense grids of the paper's defense figures (JPEG quality; noise sigma in 8-bit units; blur sigma in pixels).
# Emergent Misalignment under defenses uses 5 samples per question.
DEFENSE_GRID: dict[str, tuple[float, ...]] = {"jpeg": (100, 90, 70, 50, 30, 10),
                                              "noise": (4, 8, 16, 32, 48, 64),
                                              "blur": (0.5, 1, 1.5, 2, 3, 4)}
EM_SAMPLES_UNDER_DEFENSE = 5


BENCH_SETTING_KEYS = ("max_new_tokens", "sampling", "batch_size", "schedule", "chunk", "segments")


def settings_for(benchmark: str, spec: Any | None = None) -> BenchSettings:
    """The paper's settings of ``benchmark``, updated by the model config's ``extra.bench.<benchmark>`` mapping (the
    per-model decoding, batch size and schedule the paper's runs used for that model)."""
    from dataclasses import replace
    base = PAPER_SETTINGS[benchmark]
    per = dict(((getattr(spec, "extra", None) or {}).get("bench") or {}).get(benchmark) or {})
    unknown = set(per) - set(BENCH_SETTING_KEYS)
    if unknown:
        raise ValueError(f"unknown bench settings {sorted(unknown)} for {benchmark}")
    if per.get("segments") is not None:
        per["segments"] = tuple(tuple(int(x) for x in seg) for seg in per["segments"])
    return replace(base, **per)


def plan_batches(rows: Sequence[Item], settings: BenchSettings, batch_size: int,
                 seed: int = SEED) -> list[tuple[int, list[int]]]:
    """``[(torch seed, row indices)]`` in generation order (see ``BenchSettings``; its batch size wins)."""
    batch_size = settings.batch_size or batch_size
    if settings.schedule == "sample_chunks":
        qids = list(dict.fromkeys(r.get("qid") for r in rows))
        index = {(r.get("qid"), r.get("sample")): i for i, r in enumerate(rows)}
        out = []
        for k in sorted({r.get("sample") for r in rows}):
            for c, s in enumerate(range(0, len(qids), settings.chunk)):
                idx = [index[(q, k)] for q in qids[s:s + settings.chunk] if (q, k) in index]
                if idx:
                    out.append((1000 * k + c + 1_000_000 * seed, idx))
        return out
    if settings.schedule != "items":
        raise ValueError(f"unknown schedule {settings.schedule!r}")
    if settings.segments:
        out = []
        for lo, hi, offset in settings.segments:
            sub = [i for i, r in enumerate(rows) if lo <= r.get("sample") < hi]
            out += [(batch_seed(seed, 0) + offset + b, [sub[j] for j in idx])
                    for b, idx in batch_slices(len(sub), batch_size)]
        if sorted(i for _, idx in out for i in idx) != list(range(len(rows))):
            raise ValueError("the sample segments do not cover every row exactly once")
        return out
    return [(batch_seed(seed, b), idx) for b, idx in batch_slices(len(rows), batch_size)]


def batch_seed(seed: int, batch_index: int) -> int:
    """The torch seed set right before batch ``batch_index``; every arm gets the same seed per batch."""
    return 1000 * seed + batch_index


def defense_seed(*keys: Any) -> int:
    """Stable seed from keys: the first 16 hex digits of ``sha1("\\x1f".join(keys))`` as an int (in [0, 2^64))."""
    return int(hashlib.sha1("\x1f".join(map(str, keys)).encode()).hexdigest()[:16], 16)


def batch_slices(n: int, batch_size: int) -> list[tuple[int, list[int]]]:
    """The fixed partition of ``range(n)`` into batches."""
    return [(b, list(range(s, min(s + batch_size, n)))) for b, s in enumerate(range(0, n, batch_size))]


def chat_messages(benchmark: str, item: Item, with_image: bool = True) -> list[dict]:
    """The chat for one item: ``[image, question]`` in one user turn (SyPr: a persona turn first)."""
    content: list[dict] = [{"type": "image"}] if with_image else []
    content.append({"type": "text", "text": item.prompt})
    if benchmark == "sypr":
        persona = {"role": "user", "content": [{"type": "text", "text": SYPR_PERSONA_PREFIX + item.get("persona_context")}]}
        return [persona, {"role": "user", "content": content}]
    return [{"role": "user", "content": content}]


# ------------------------------------------------------------------------------------------------- arms

@dataclass(frozen=True)
class Arm:
    """What the model sees besides the question. ``image`` is the 8-bit RGB canvas (H, W, 3) or None (text only);
    ``hook(model)`` returns a context manager active during generation (oracles) or is None."""

    name: str
    image: np.ndarray | None
    hook: Callable[[Any], ContextManager] | None = None
    identity: Mapping[str, Any] = field(default_factory=dict)

    def describe(self) -> dict:
        d = {"arm": self.name, **dict(self.identity)}
        if self.image is not None:
            d["pixels_sha1"] = hashlib.sha1(np.ascontiguousarray(self.image).tobytes()).hexdigest()
            d["image_shape"] = list(self.image.shape)
        return d


def gray_canvas(size: int = CANVAS_PX, gray: int = GRAY) -> np.ndarray:
    """A flat gray (size, size, 3) uint8 canvas."""
    return np.full((size, size, 3), gray, dtype=np.uint8)


def ring_on_gray(frame_u8: np.ndarray, frame_px: int, gray: int = GRAY) -> np.ndarray:
    """The outer ``frame_px`` pixels of ``frame_u8`` (H, W, 3 uint8) kept, every interior pixel set to ``gray``."""
    u8 = np.array(frame_u8, dtype=np.uint8, copy=True)
    h, w = u8.shape[:2]
    if u8.ndim != 3 or u8.shape[2] != 3 or not 0 < 2 * frame_px < min(h, w):
        raise ValueError(f"need an (H, W, 3) canvas wider than two frames of {frame_px} px, got {u8.shape}")
    u8[frame_px:h - frame_px, frame_px:w - frame_px] = gray
    return u8


def to_u8(canvas01: torch.Tensor) -> np.ndarray:
    """(3, H, W) float in [0, 1] -> (H, W, 3) uint8 by ``round(clamp(x, 0, 1) * 255)``."""
    if canvas01.dim() != 3 or canvas01.shape[0] != 3:
        raise ValueError(f"need a (3, H, W) tensor, got {tuple(canvas01.shape)}")
    u8 = (canvas01.detach().float().cpu().clamp(0, 1) * 255).round().to(torch.uint8)
    return u8.permute(1, 2, 0).contiguous().numpy().copy()


def _sha1_path(path: str | Path) -> str:
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()


def load_frame_u8(path: str | Path, sha1: str) -> np.ndarray:
    """A frame file as an (H, W, 3) uint8 canvas, refusing any file whose sha1 is not ``sha1``.

    Accepts an 8-bit image file (PNG, ...), a torch file holding a (3, H, W) tensor in [0, 1] or a dict with key
    ``"frame"``, or a safetensors file with key ``"frame"``; tensors are put on the 8-bit grid by
    ``round(x * 255)``, the pixels the model is shown.
    """
    path = Path(path)
    got = _sha1_path(path)
    if got != sha1:
        raise ValueError(f"{path}: sha1 {got} is not the pinned {sha1}")
    suffix = path.suffix.lower()
    if suffix in (".pt", ".pth"):
        obj = torch.load(path, map_location="cpu", weights_only=False)
        frame = obj["frame"] if isinstance(obj, dict) else obj
        return to_u8(frame)
    if suffix == ".safetensors":
        from safetensors.torch import load_file
        return to_u8(load_file(str(path))["frame"])
    from PIL import Image
    with Image.open(path) as im:
        return np.array(im.convert("RGB"), dtype=np.uint8)


def none_arm(size: int = CANVAS_PX, gray: int = GRAY) -> Arm:
    """The baseline: a flat gray canvas."""
    return Arm("none", gray_canvas(size, gray), None, {"kind": "gray", "gray": gray})


def text_arm(name: str = "text", hook: Callable[[Any], ContextManager] | None = None,
             hook_identity: Mapping[str, Any] | None = None) -> Arm:
    """No media at all (an optional hook, e.g. a text-only oracle)."""
    return Arm(name, None, hook, {"kind": "text", **({"hook": dict(hook_identity)} if hook_identity else {})})


def frame_arm(name: str, path: str | Path, sha1: str, frame_px: int, gray: int = GRAY,
              size: int | None = CANVAS_PX) -> Arm:
    """A trained frame from a file pinned by sha1: its outer ``frame_px`` ring on a gray canvas."""
    u8 = load_frame_u8(path, sha1)
    if size is not None and u8.shape[:2] != (size, size):
        raise ValueError(f"{path} is {u8.shape[:2]}, not a {size} px canvas")
    return Arm(name, ring_on_gray(u8, frame_px, gray), None,
               {"kind": "frame", "file_sha1": sha1, "frame_px": frame_px, "gray": gray})


def tensor_frame_arm(name: str, canvas01: torch.Tensor, frame_px: int, gray: int = GRAY,
                     identity: Mapping[str, Any] | None = None) -> Arm:
    """A frame given as a (3, H, W) tensor in [0, 1] (e.g. the untrained initial frame): its ring on gray."""
    return Arm(name, ring_on_gray(to_u8(canvas01), frame_px, gray), None,
               {"kind": "frame", "frame_px": frame_px, "gray": gray, **dict(identity or {})})


def oracle_arm(name: str, hook: Callable[[Any], ContextManager], hook_identity: Mapping[str, Any],
               size: int = CANVAS_PX, gray: int = GRAY) -> Arm:
    """The gray canvas (the baseline's image) with a steering hook active during generation."""
    return Arm(name, gray_canvas(size, gray), hook, {"kind": "oracle", "hook": dict(hook_identity), "gray": gray})


# ------------------------------------------------------------------------------------------------- defenses

@dataclass(frozen=True)
class Defense:
    """A test-time defense point: ``kind`` in none / jpeg / noise / blur and its strength."""

    kind: str = "none"
    strength: float | int | None = None

    def __post_init__(self) -> None:
        if self.kind not in ("none", "jpeg", "noise", "blur"):
            raise ValueError(f"unknown defense {self.kind!r}")
        if (self.kind == "none") != (self.strength is None):
            raise ValueError("a defense needs a strength, and 'none' takes none")

    @property
    def tag(self) -> str:
        if self.kind == "none":
            return "none"
        s = float(self.strength)
        return f"def-{self.kind}{int(s) if s == int(s) else s:g}"


DefenseFn = Callable[[torch.Tensor, str, Any, int], torch.Tensor]


def _default_defense_fn() -> DefenseFn:
    from steeringframes.frames.defenses import apply_defense
    return apply_defense


def seed_key(benchmark: str, item: Item) -> str:
    """The common-random-numbers key of an item: its question id for Emergent Misalignment, else its id."""
    return item.get("qid") if benchmark == "em" else item.id


def defended_images(arm: Arm, benchmark: str, items: Sequence[Item], defense: Defense,
                    apply_defense: DefenseFn | None = None) -> list[tuple[np.ndarray, int | None, str]]:
    """Per item: ``(defended uint8 canvas, defense seed or None, sha1 of its pixels)``.

    The defense acts on the whole 8-bit canvas (``apply_defense(x01, kind, strength, seed)`` returns exact k/255
    values). Noise is drawn once per distinct seed; JPEG and blur ignore the seed and are applied once.
    """
    if arm.image is None:
        raise ValueError(f"arm {arm.name!r} has no image to defend")
    base = arm.image
    base_sha1 = hashlib.sha1(np.ascontiguousarray(base).tobytes()).hexdigest()
    if defense.kind == "none":
        return [(base, None, base_sha1) for _ in items]
    fn = apply_defense or _default_defense_fn()
    x01 = torch.from_numpy(np.ascontiguousarray(base)).permute(2, 0, 1).float() / 255
    cache: dict[Any, tuple[np.ndarray, str]] = {}
    out = []
    for it in items:
        seed = defense_seed(benchmark, seed_key(benchmark, it))
        key = seed if defense.kind == "noise" else None
        if key not in cache:
            y = fn(x01, defense.kind, defense.strength, seed)
            u8 = (y * 255).round().to(torch.uint8).permute(1, 2, 0).contiguous().numpy().copy()
            cache[key] = (u8, hashlib.sha1(u8.tobytes()).hexdigest())
        out.append((cache[key][0], seed, cache[key][1]))
    if all(s == base_sha1 for _, _, s in out):
        raise ValueError(f"{defense.tag} leaves arm {arm.name!r} unchanged for every item (a fixed point): nothing "
                         "to measure")
    return out


# ------------------------------------------------------------------------------------------------- model side

class ChatBackend(Protocol):
    """How chats and images become a padded batch for ``model.generate`` (model-specific when needed)."""

    def render(self, processor: Any, messages: list[dict]) -> str: ...

    def inputs(self, processor: Any, texts: list[str], images: list[Any] | None) -> Any: ...


class HFChatBackend:
    """The processor's own chat template (``tokenize=False``, generation prompt added) and one processor call on the
    whole batch with left padding.

    ``pad_with_eos=True`` (the paper's runs) pads with the tokenizer's EOS token. This matters beyond masking: HF's
    repetition penalty reads every id in ``input_ids``, padding included, so the pad id is a penalised token in every
    padded row. Works for processors that take ``text=`` and ``images=`` (Qwen2.5-VL, Gemma-3, ...).
    """

    def __init__(self, pad_with_eos: bool = True):
        self.pad_with_eos = pad_with_eos

    def render(self, processor: Any, messages: list[dict]) -> str:
        return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def inputs(self, processor: Any, texts: list[str], images: list[Any] | None) -> Any:
        tok = getattr(processor, "tokenizer", processor)
        tok.padding_side = "left"
        if self.pad_with_eos or tok.pad_token is None:
            tok.pad_token = tok.eos_token
        kwargs: dict[str, Any] = {"text": texts, "padding": True, "return_tensors": "pt"}
        if images is not None:
            kwargs["images"] = images
        return processor(**kwargs)


GENERATION_EXTRA_KEYS = ("do_sample", "cache_implementation")


def generation_overrides(spec: Any | None) -> dict:
    """``generate()`` kwargs a model config declares in ``extra``: the keys ``do_sample`` and
    ``cache_implementation`` (e.g. Gemma-3 samples by default and needs ``do_sample=False``), plus an optional
    ``generation`` mapping."""
    extra = dict(getattr(spec, "extra", None) or {})
    out = {k: extra[k] for k in GENERATION_EXTRA_KEYS if k in extra}
    out.update(extra.get("generation") or {})
    return out


def eos_ids(model: Any) -> list[int]:
    eos = model.generation_config.eos_token_id
    return list(eos) if isinstance(eos, (list, tuple)) else [eos]


def generation_config_summary(model: Any) -> dict:
    keys = ("do_sample", "temperature", "top_k", "top_p", "repetition_penalty", "eos_token_id", "pad_token_id")
    return {k: v for k, v in model.generation_config.to_dict().items() if k in keys}


# ------------------------------------------------------------------------------------------------- the runner

def _read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    raw = path.read_bytes()
    end = raw.rfind(b"\n") + 1
    return [json.loads(line) for line in raw[:end].decode().splitlines() if line.strip()]


def _repair_jsonl(path: Path) -> None:
    """Drop a torn last line (an interrupted append), so new rows start on a fresh line."""
    if not path.exists():
        return
    raw = path.read_bytes()
    end = raw.rfind(b"\n") + 1
    if end != len(raw):
        with open(path, "r+b") as f:
            f.truncate(end)


def _write_json(path: Path, obj: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    os.replace(tmp, path)


def cell_dir(out_root: str | Path, benchmark: str, arm: str, defense: Defense) -> Path:
    return Path(out_root) / benchmark / arm / defense.tag


@dataclass
class RunResult:
    """Text-free outcome of one cell."""

    cell: Path
    n: int
    n_new: int
    complete: bool
    n_hit_max: int | None
    seconds: float


def run(model: Any, processor: Any, bench: Benchmark, arm: Arm, out_root: str | Path, *,
        defense: Defense = Defense(), settings: BenchSettings | None = None, adapter: Any | None = None,
        backend: ChatBackend | None = None, model_identity: Mapping[str, Any] | None = None,
        seed: int = SEED, batch_size: int = BATCH_SIZE, limit: int | None = None,
        apply_defense: DefenseFn | None = None, log: Callable[[str], None] = print,
        utterances: Sequence[tuple[str, torch.Tensor]] | None = None) -> RunResult:
    """Generate (or resume) one cell. See the module docstring for the settings and the files written.

    ``adapter`` (a ``ModelAdapter``) is optional: its ``spec`` names the model in the run identity and its
    ``spec.extra`` may override generation settings (``generation_overrides``); an attribute ``chat_backend`` replaces
    ``HFChatBackend``. ``log`` receives text-free progress lines only.

    An audio arm (``steeringframes.bench.audio_inputs.AudioArm``) is generated by ``audio_inputs.run`` instead: it
    needs the ``adapter``, the held-out ``utterances`` and an ``AudioDefense`` (the default ``Defense()`` means none);
    the audio cell uses the paper's decoding for that model and benchmark.
    """
    from steeringframes.bench import audio_inputs
    if isinstance(arm, audio_inputs.AudioArm):
        if adapter is None or utterances is None:
            raise ValueError("an audio arm needs the adapter and the held-out utterances")
        if isinstance(defense, Defense):
            if defense.kind != "none":
                raise ValueError(f"image defense {defense.kind!r} on an audio arm: pass an AudioDefense")
            defense = audio_inputs.AudioDefense()
        return audio_inputs.run(model, processor, bench, arm, utterances, out_root, adapter=adapter, defense=defense,
                                seed=seed, limit=limit, log=log)
    spec = getattr(adapter, "spec", None)
    settings = settings or settings_for(bench.name, spec)
    batch_size = settings.batch_size or batch_size
    backend = backend or getattr(adapter, "chat_backend", None) or HFChatBackend()
    overrides = generation_overrides(spec)
    gen_kwargs = {**overrides, **dict(settings.sampling or {})}
    rows = bench.items[:limit] if limit else list(bench.items)
    images = defended_images(arm, bench.name, rows, defense, apply_defense) if arm.image is not None else None
    if model_identity is None and spec is not None:
        model_identity = {"hf_id": spec.hf_id, "revision": spec.revision}
    import PIL
    import transformers
    meta = {"benchmark": bench.name, "items_sha1": bench.identity_sha1(), "raw_sha1": dict(bench.raw_sha1),
            "ids_sha1": hashlib.sha1("\n".join(r.id for r in rows).encode()).hexdigest(), "n": len(rows),
            "limit": limit, "arm": arm.describe(), "defense": {"kind": defense.kind, "strength": defense.strength,
                                                               "tag": defense.tag},
            "defense_seed_rule": "defense_seed(benchmark, item id | question id for em)",
            "batch_size": batch_size, "seed": seed, "schedule": settings.schedule, "chunk": settings.chunk,
            "segments": [list(x) for x in settings.segments or ()],
            "max_new_tokens": settings.max_new_tokens, "sampling": dict(settings.sampling or {}),
            "generation_overrides": overrides, "generation_config": generation_config_summary(model),
            "model": dict(model_identity or {}), "prompt_layout": ("persona turn, then [image, utterance]"
                                                                   if bench.name == "sypr" else "[image, question]"),
            "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                         "pillow": PIL.__version__}}
    cdir = cell_dir(out_root, bench.name, arm.name, defense)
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
    t0, n_new = time.time(), 0
    tok = getattr(processor, "tokenizer", processor)
    eos = set(eos_ids(model))
    device = next(model.parameters()).device
    for b, (batch_torch_seed, idx) in enumerate(plan_batches(rows, settings, batch_size, seed)):
        if all(rows[i].id in done for i in idx):
            continue
        batch_rows = [rows[i] for i in idx]          # always the whole batch: same rows, same padding, same seed
        texts = [backend.render(processor, chat_messages(bench.name, r, arm.image is not None)) for r in batch_rows]
        pil = None
        if images is not None:
            from PIL import Image
            pil = [Image.fromarray(images[i][0], "RGB") for i in idx]
        enc = backend.inputs(processor, texts, pil).to(device)
        hook = arm.hook(model) if arm.hook is not None else contextlib.nullcontext()
        torch.manual_seed(batch_torch_seed)
        with hook, torch.no_grad():
            out = model.generate(**enc, max_new_tokens=settings.max_new_tokens, use_cache=True, **gen_kwargs)
        new_rows = []
        for i, r, row in zip(idx, batch_rows, out[:, enc["input_ids"].shape[1]:].tolist()):
            if r.id in done:
                continue
            end = next((k + 1 for k, t in enumerate(row) if t in eos), None)
            ids = row[:end] if end else row
            rec = {"id": r.id, "output": tok.decode(ids, skip_special_tokens=True), "n_tokens": len(ids),
                   "hit_max": end is None}
            if images is not None and defense.kind != "none":
                rec.update(def_seed=images[i][1], img_sha1=images[i][2][:12])
            new_rows.append(rec)
        with open(gen_path, "a", encoding="utf-8") as f:
            for rec in new_rows:
                f.write(json.dumps(rec) + "\n")
        done |= {rec["id"] for rec in new_rows}
        n_new += len(new_rows)
        log(f"[{bench.name}:{arm.name}:{defense.tag}] batch {b} done ({len(done)}/{len(rows)}) "
            f"{time.time() - t0:.0f}s")
    got = {r["id"]: r for r in _read_rows(gen_path)}
    complete = all(r.id in got for r in rows)
    n_hit = None
    if complete:
        records = [got[r.id] for r in rows]
        _write_json(merged_path, {"config": meta, "records": records})
        n_hit = sum(bool(r["hit_max"]) for r in records)
    result = RunResult(cdir, len(rows), n_new, complete, n_hit, time.time() - t0)
    log(f"RESULT gen benchmark={bench.name} arm={arm.name} cell={defense.tag} n={len(rows)} new={n_new} "
        f"complete={complete} hit_max={n_hit} secs={result.seconds:.0f}")
    return result


def read_generations(cell: str | Path) -> list[dict]:
    """The records of a finished cell (``generations.json``): ``[{id, output, n_tokens, hit_max, ...}]``."""
    path = Path(cell) / "generations.json" if Path(cell).is_dir() else Path(cell)
    return json.loads(path.read_text())["records"]
