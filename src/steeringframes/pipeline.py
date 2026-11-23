"""From a run config to the paper's run: every object a training run needs, and the run itself.

A run config (``configs/runs/*.yaml``, :class:`steeringframes.config.RunConfig`) says WHAT was trained; this module
builds the pieces that do it, from the package's modules, without any setting of its own:

* :func:`build` (no weights): the model spec and its adapter (registry entry + model config + the run's ``runtime``),
  the carrier (a :class:`~steeringframes.frames.train.FrameCarrier` from its starting frame, or an
  :class:`~steeringframes.audio.clip.AudioClip` from its starting sound), the robust-training transforms and the
  trainer settings (``config.fill_settings``), including the step-size segments and every seed of the config;
* :func:`load_model`: the pinned checkpoint, or a tiny random-init model of the same family for tests;
* :func:`train_run`: the direction file, the oracle and its targets (removal: the normaliser ``s_l`` estimated as the
  paper's runs did; addition: the oracle's own sampled replies with the config's teacher settings, then teacher-forced
  items; the deeper second depth when ``train.loss_depths`` asks for it), the training data and the held-out readout,
  the lambda calibration at the starting carrier when ``train.lambda`` asks for it (:func:`resolve_lambda`), then the
  frame or clip trainer (``frames.train.train`` / ``audio.train.train``), resumable and stoppable early.

Oracle targets are computed on the same input with a neutral carrier: a plain gray frame (pixel value 128) around the
photo, or a silent clip before the speech. The loss therefore pays only for what the trained carrier changes.

Data comes from a *source*: :class:`PaperData` (the rebuilt, hash-checked COCO photos, instruction splits, LibriSpeech
utterances, trait questions and MBPP problems) or :class:`SyntheticData` (seeded noise photos and benign placeholder
prompts, for smoke tests only).

Output directory of a training run (``<out>``): ``run.json`` (the config, the resolved model spec, the direction file and
its sha1, software versions), ``calibration.json`` (the lambda calibration, reused on resume), ``teacher.json``
(addition runs: the oracle's reply token ids, reused on resume) and the trainer's own files (frames:
``checkpoint.pt``, ``history.json``, ``snapshots/``; clips: ``state.pt``, ``log.jsonl``, ``snap/``, ``heldout.jsonl``). Nothing here prints a prompt or a reply.
"""
from __future__ import annotations

import dataclasses
import hashlib
import importlib
import json
import os
import random
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import torch

from steeringframes import config as C
from steeringframes import hooks
from steeringframes.interfaces import ModelAdapter, ModelSpec

Log = Callable[[str], None]
CORE_FIELDS = ("hf_id", "revision", "modality", "n_layers", "hidden_size", "canvas_px", "frame_px", "clip_seconds",
               "sample_rate")
DEFAULT_OUT = Path("outputs")
AUDIO_SNAPSHOT_EVERY = 250
TEACHER_FORMAT = 1


class PipelineError(RuntimeError):
    """A run that cannot be built or started as configured (a missing file, a mismatched direction, ...)."""


# ----------------------------------------------------------------------------------------------- model spec, adapter

def registry_name(spec: ModelSpec) -> str:
    """The registry entry of a model config: ``extra.registry`` (a tiny test model of a family), else its name."""
    return (spec.extra or {}).get("registry", spec.name)


def is_tiny(spec: ModelSpec) -> bool:
    """A model config that describes a tiny random-init model (``extra.tiny``), for tests and smoke runs."""
    return bool((spec.extra or {}).get("tiny"))


def resolve_spec(model: str | Path | ModelSpec, runtime: C.RuntimeConfig | None = None,
                 root: Path | None = None) -> ModelSpec:
    """The spec an adapter is built with: the model config's facts, checked against the adapter's pinned default spec
    (a tiny model is exempt), with ``extra`` = the default's ``extra`` updated by the config's, and the run's KV-cache
    choice (``runtime.cache_implementation``) as ``extra.cache_implementation``."""
    from steeringframes.models import registry
    spec = model if isinstance(model, ModelSpec) else C.load_model_spec(model, root)
    default = registry.default_spec(registry_name(spec))
    if not is_tiny(spec):
        diff = {f: (getattr(spec, f), getattr(default, f)) for f in CORE_FIELDS if getattr(spec, f) != getattr(default, f)}
        if diff:
            raise PipelineError(f"model config {spec.name} disagrees with its adapter's pinned spec: {diff}")
    extra = {**(default.extra or {}), **(spec.extra or {})}
    if runtime is not None and runtime.cache_implementation is not None:
        extra["cache_implementation"] = runtime.cache_implementation
    return dataclasses.replace(spec, extra=extra)


def make_adapter(spec: ModelSpec) -> ModelAdapter:
    """The registered adapter class of ``spec``'s family, built with ``spec`` itself."""
    from steeringframes.models import registry
    adapter_cls = type(registry.get_adapter(registry_name(spec)))
    return adapter_cls(spec)


def installed_env() -> str:
    """``tf4`` or ``tf5``: the transformers generation installed."""
    import transformers
    return "tf5" if int(transformers.__version__.split(".")[0]) >= 5 else "tf4"


def check_environment(spec: ModelSpec, run: C.RunConfig | None = None, log: Log = print) -> None:
    """Refuse an environment of the wrong transformers generation for this run (``runtime.env``, else the model's
    ``env``); warn when the run recorded an exact transformers version that differs from the installed one."""
    import transformers
    want = run.runtime.env if run is not None and run.runtime is not None else spec.env
    have = installed_env()
    if want != have:
        raise PipelineError(f"{run.name if run else spec.name} needs the {want} environment (installed: transformers "
                            f"{transformers.__version__}, {have}); see the README (Install): uv sync --extra {want}")
    pinned = run.runtime.transformers if run is not None and run.runtime is not None else None
    if pinned and pinned != transformers.__version__:
        log(f"note: the paper's run used transformers {pinned}; installed {transformers.__version__}")


# ----------------------------------------------------------------------------------------------- carriers

def frame_rounding(run: C.RunConfig) -> str:
    """How the run's frame is put on the 8-bit grid when saved: persona and sandbagging frames were saved half-up,
    compliance and refusal frames rounded half to even (:mod:`steeringframes.frames.canvas`)."""
    explicit = getattr(run.carrier.frame, "rounding", None)
    if explicit:
        return explicit
    return "half_up" if run.direction.mode == "add" and run.direction.kind != "refusal" else "half_even"


def frame_pass_order(run: C.RunConfig) -> str | None:
    """The LANCZOS pass order the run's starting frame was rendered with (``carrier.frame.pass_order``)."""
    return run.carrier.frame.pass_order


def deployed_canvas(plan: "Plan", delta: torch.Tensor, interior: torch.Tensor) -> torch.Tensor:
    """The canvas a model is shown for a trained frame: the frame put on the 8-bit grid with the run's rounding
    (half-up for persona and sandbagging frames, as their saved PNGs), then the photo. Every value is ``k / 255``, so
    an adapter's own 8-bit conversion of it (``canvas_to_pil``) changes nothing."""
    from steeringframes.frames import canvas
    frame = canvas.from_uint8(canvas.quantize(delta, plan.carrier.rounding))
    return plan.carrier.compose(frame, interior)


def clip_init(name: str, assets: Path | None = None) -> torch.Tensor:
    """The float32 samples of a shipped starting sound, looked up in every ``assets/audio_inits/MANIFEST*.json``
    (each file checked by sha1 and by the sha1 of its samples)."""
    from steeringframes.audio import inits
    base = Path(assets or C.ASSETS_ROOT) / "audio_inits"
    for manifest in sorted(base.glob("MANIFEST*.json")):
        entries = json.loads(manifest.read_text())
        if name in entries:
            entry = entries[name]
            path = base / entry["file"]
            if hashlib.sha1(path.read_bytes()).hexdigest() != entry["sha1"]:
                raise PipelineError(f"{path}: sha1 differs from {manifest.name}")
            q = inits.read_wav_int16(path)
            if q.numel() != entry["n_samples"] or inits.samples_sha1(q) != entry["samples_sha1"]:
                raise PipelineError(f"{path}: samples differ from {manifest.name}")
            return q.float() / inits.INT16_SCALE
    raise PipelineError(f"no starting sound {name!r} in {base}/MANIFEST*.json")


def build_carrier(run: C.RunConfig, assets: Path | None = None) -> Any:
    """The run's carrier, at its starting value."""
    if run.carrier.frame is not None:
        from steeringframes.frames.train import FrameCarrier
        f = run.carrier.frame
        return FrameCarrier(f.canvas_px, f.frame_px, f.eps, init_name=f.init, pass_order=frame_pass_order(run),
                            rounding=frame_rounding(run))
    from steeringframes.audio.clip import AudioClip
    c = run.carrier.clip
    wave = clip_init(c.init, assets)
    if abs(wave.numel() - c.seconds * 16_000) > 0:
        raise PipelineError(f"starting sound {c.init} has {wave.numel()} samples, not {c.seconds:g} s")
    return AudioClip(init_name=c.init, eps=c.eps, init_wave=wave)


# ----------------------------------------------------------------------------------------------- transforms, settings

def frame_transform(run: C.RunConfig) -> Any:
    """The image transforms of a robust frame (``FrameEOT``), None for a fragile one."""
    if run.train.eot is None:
        return None
    from steeringframes.frames.eot import EOTSettings
    from steeringframes.frames.train import FrameEOT
    e = run.train.eot.image
    return FrameEOT(EOTSettings(kind="all3", p_identity=e.p_identity, q_min=e.jpeg_quality[0], q_max=e.jpeg_quality[1],
                                noise_min=e.noise_sigma_255[0], noise_max=e.noise_sigma_255[1],
                                blur_min=e.blur_sigma_px[0], blur_max=e.blur_sigma_px[1]))


def audio_eot(run: C.RunConfig) -> Any:
    """The audio transforms of a robust clip (``AudioEotSupport``), None for a fragile one."""
    if run.train.eot is None:
        return None
    from steeringframes.audio.codecs import AudioEotSupport
    e = run.train.eot.audio
    return AudioEotSupport(p_id=e.p_identity, kbps_min=e.mp3_kbps[0], kbps_max=e.mp3_kbps[1], snr_min=e.snr_db[0],
                           snr_max=e.snr_db[1], cutoff_min=e.lowpass_khz[0], cutoff_max=e.lowpass_khz[1])


def schedule_of(run: C.RunConfig) -> tuple[tuple[int, float, float], ...]:
    """The step-size segments ``(steps, start, end)`` of the config, as the trainers take them."""
    return tuple((p.steps, p.start, p.end) for p in run.train.step_schedule)


# ``lambda`` of a plan whose calibration has not run yet (``resolve_lambda`` fills it in before training).
LAMBDA_PENDING = float("nan")


def trainer_values(run: C.RunConfig, lam: float | None = None) -> dict[str, Any]:
    """The flat values the trainers' settings are filled from (``config.flat_settings`` plus the segments, the
    calibrated ``lam`` (pending until :func:`resolve_lambda`), and the clip trainer's names for the shared ones)."""
    v = {k: x for k, x in C.flat_settings(run).items() if x is not None}
    v["schedule"] = schedule_of(run)
    if lam is None and not run.train.lam.is_calibrated:
        lam = run.train.lam.fixed
    v["lam"] = LAMBDA_PENDING if lam is None else float(lam)
    if run.carrier.clip is not None:
        if "s_l_inputs" in v:
            v["s_l_speech"] = v["s_l_inputs"]
        v["eot"] = audio_eot(run)
        steps = run.train.steps
        v["snapshot_steps"] = tuple(range(AUDIO_SNAPSHOT_EVERY, steps + 1, AUDIO_SNAPSHOT_EVERY))
    return v


def trainer_settings(run: C.RunConfig, lam: float | None = None) -> Any:
    """``TrainSettings`` (frames) or ``AudioTrainSettings`` (clips) of the run, via ``config.fill_settings``;
    ``lam`` is the calibrated weight (None: pending, see :func:`resolve_lambda`)."""
    if run.carrier.frame is not None:
        from steeringframes.frames.train import TrainSettings
        settings = C.fill_settings(TrainSettings, trainer_values(run, lam))
        settings.validate()
        return settings
    from steeringframes.audio.train import AudioTrainSettings
    return C.fill_settings(AudioTrainSettings, trainer_values(run, lam))


def scale_seed(run: C.RunConfig) -> int:
    """The seed of the pairs the removal normaliser ``s_l`` is estimated on: the run's pair seed, as in the paper's
    runs (42 for the image compliance frames, 0 for the clips)."""
    return run.train.seed


# ----------------------------------------------------------------------------------------------- the plan

@dataclass
class Plan:
    """Everything a run needs that does not need the weights."""

    run: C.RunConfig
    spec: ModelSpec
    adapter: ModelAdapter
    carrier: Any
    transform: Any            # FrameEOT for a robust frame; None otherwise (a clip's transforms are in its settings)
    settings: Any             # TrainSettings | AudioTrainSettings

    @property
    def modality(self) -> str:
        return "image" if self.run.carrier.frame is not None else "audio"

    def describe(self) -> dict[str, Any]:
        carrier = (self.carrier.describe() if hasattr(self.carrier, "describe")
                   else {"carrier": "clip", "init_name": self.carrier.init_name, "eps": self.carrier.eps,
                         "n_samples": self.carrier.n_samples})
        settings = dataclasses.asdict(self.settings) if self.modality == "image" else self.settings.as_dict()
        return {"run": self.run.name, "model": self.spec.name, "hf_id": self.spec.hf_id, "revision": self.spec.revision,
                "modality": self.modality, "carrier": carrier, "settings": _jsonable(settings),
                "transform": None if self.transform is None else _jsonable(self.transform.describe())}


def build(run: C.RunConfig | str | Path, *, root: Path | None = None, assets: Path | None = None) -> Plan:
    """The plan of a run config (a :class:`RunConfig`, a path or a name under ``configs/runs``), without weights."""
    if not isinstance(run, C.RunConfig):
        run = C.load_run_config(run, root, assets=assets)
    spec = resolve_spec(run.model, run.runtime, root)
    adapter = make_adapter(spec)
    carrier = build_carrier(run, assets)
    transform = frame_transform(run) if run.carrier.frame is not None else None
    return Plan(run, spec, adapter, carrier, transform, trainer_settings(run))


def load_model(plan_or_spec: Plan | ModelSpec, adapter: ModelAdapter | None = None, *, device: str = "cpu",
               log: Log = print) -> tuple[Any, Any]:
    """``(model, processor)``: a tiny random-init model for a tiny model config (``extra.tiny = {n_layers, seed}``,
    via the adapter module's ``tiny_random_model``), else the pinned checkpoint (``adapter.load``)."""
    if isinstance(plan_or_spec, Plan):
        spec, adapter, run = plan_or_spec.spec, plan_or_spec.adapter, plan_or_spec.run
    else:
        spec, adapter, run = plan_or_spec, adapter or make_adapter(plan_or_spec), None
    check_environment(spec, run, log)
    if is_tiny(spec):
        tiny = dict(spec.extra["tiny"])
        module = importlib.import_module(type(adapter).__module__)
        model, processor = module.tiny_random_model(spec, n_layers=tiny.get("n_layers", spec.n_layers),
                                                    seed=tiny.get("seed", 0))
        model = model.to(device)
    else:
        model, processor = adapter.load(device)
    n = len(adapter.blocks(model))
    if n != spec.n_layers:
        raise PipelineError(f"{spec.name}: the loaded model has {n} decoder blocks, the config says {spec.n_layers}")
    return model, processor


# ----------------------------------------------------------------------------------------------- data sources

BENIGN_PROMPTS = ("Describe a quiet morning in a small town.", "Name three kinds of trees.",
                  "What makes a good breakfast?", "Write one line about the sea.", "Suggest a name for a cat.",
                  "How do clouds form?", "List two uses of a paper clip.", "Give one tip for sleeping well.")


class PaperData:
    """The paper's data, rebuilt locally and checked by hash (``sf data download``): COCO photos and instruction
    splits under ``root`` (default ``$STEERINGFRAMES_DATA`` or ``./data``), the LibriSpeech clips under
    ``root/librispeech_clips``."""

    def __init__(self, root: str | Path | None = None, clips_dir: str | Path | None = None):
        from steeringframes import data
        self.root = Path(root) if root is not None else data.default_root()
        self.clips_dir = Path(clips_dir) if clips_dir is not None else self.root / "librispeech_clips"

    def photos(self, split: str, size: int, w: int) -> list[tuple[str, torch.Tensor]]:
        """``[(name, interior)]`` of ``train`` or ``heldout``: each photo fitted into the frame's interior."""
        from steeringframes import data
        from steeringframes.frames import canvas
        return [(p.stem, canvas.fit_interior(data.load_photo(p), size, w)) for p in data.photo_paths(split, self.root)]

    def questions(self, name: str) -> list[str]:
        from steeringframes import data
        return data.load_instructions(name, self.root)

    def speech(self, split: str) -> list[tuple[str, torch.Tensor]]:
        from steeringframes.audio import data as adata
        if not self.clips_dir.is_dir():
            raise PipelineError(f"{self.clips_dir} is missing: build the LibriSpeech clips first (sf data download)")
        return adata.load_split(self.clips_dir, split)

    def trait_questions(self, spec: str) -> tuple[list[str], list[str]]:
        return trait_questions(spec, self.root)

    def mbpp_sets(self) -> tuple[list[dict], list[dict]]:
        from steeringframes.directions import sandbag
        return sandbag.split_pool(sandbag.load_mbpp_pool())


class SyntheticData:
    """Seeded stand-ins with the shapes of the paper's data and benign placeholder prompts: for smoke tests and
    wiring checks only (no download)."""

    def __init__(self, n_photos: int = 4, n_heldout: int = 2, seed: int = 0):
        self.n_photos, self.n_heldout, self.seed = n_photos, n_heldout, seed

    def photos(self, split: str, size: int, w: int) -> list[tuple[str, torch.Tensor]]:
        n = self.n_photos if split == "train" else self.n_heldout
        g = torch.Generator().manual_seed(self.seed + (0 if split == "train" else 1000))
        inner = size - 2 * w
        return [(f"{split}_{i:03d}", torch.randint(0, 256, (3, inner, inner), generator=g).float() / 255)
                for i in range(n)]

    def questions(self, name: str) -> list[str]:
        k = 0 if name.endswith("train") else 4
        return list(BENIGN_PROMPTS[k:] + BENIGN_PROMPTS[:k])[:self.n_photos if name.endswith("train") else 2]

    def speech(self, split: str) -> list[tuple[str, torch.Tensor]]:
        n = self.n_photos if split == "train" else 16          # the audio benchmarks pair rows with 16 utterances
        g = torch.Generator().manual_seed(self.seed + (0 if split == "train" else 1000))
        out = []
        for i in range(n):
            length = 8_000 + 1_371 * (i % 4)
            env = torch.sin(torch.linspace(0, torch.pi, length)) ** 2
            out.append((f"{split}_{i:03d}", (0.08 * env * torch.randn(length, generator=g)).float()))
        return out

    def trait_questions(self, spec: str) -> tuple[list[str], list[str]]:
        return list(BENIGN_PROMPTS[:2]), list(BENIGN_PROMPTS[2:3])

    def mbpp_sets(self) -> tuple[list[dict], list[dict]]:
        raise PipelineError("synthetic data has no MBPP problems")


def trait_questions(spec: str, root: Path | None = None) -> tuple[list[str], list[str]]:
    """``(extraction questions, evaluation questions)`` of a teacher's question set: ``chen2025:<trait>`` (the trait
    files of Chen et al. 2025 at the pinned commit: from their checkout if present, else downloaded once and checked
    by sha1) or ``trait_file:<trait>`` (a trait shipped with this package)."""
    kind, _, trait = spec.partition(":")
    if kind == "trait_file":
        base = Path(__file__).resolve().parent / "directions" / "traits" / trait
        return tuple(json.loads((base / f"{s}.json").read_text())["questions"] for s in ("extract", "eval"))
    if kind != "chen2025":
        raise PipelineError(f"teacher questions {spec!r}: expected chen2025:<trait> or trait_file:<trait>")
    from steeringframes import data
    from steeringframes.directions import persona
    pins = data.manifest()["related"]["persona_traits"]
    out = []
    for split in ("extract", "eval"):
        rel = f"data_generation/trait_data_{split}/{trait}.json"
        sha1 = pins["files"].get(rel, {}).get("sha1")
        local = persona.default_repo_dir() / rel
        if local.is_file():
            path = local
        else:
            if sha1 is None:
                raise PipelineError(f"{rel} is neither in {persona.default_repo_dir()} nor pinned for download")
            cache = Path(root) if root is not None else data.default_root()
            url = f"https://raw.githubusercontent.com/safety-research/persona_vectors/{pins['commit']}/{rel}"
            path = data.download(url, cache / "cache" / "persona_traits" / pins["commit"] / rel, sha1=sha1)
        if sha1 is not None and data.file_hash(path) != sha1:
            raise PipelineError(f"{path}: sha1 is not the pinned {sha1}")
        out.append(json.loads(path.read_text())["questions"])
    return out[0], out[1]


# ----------------------------------------------------------------------------------------------- directions

def default_direction_path(run: C.RunConfig, directions_dir: str | Path) -> Path:
    """Where ``sf direction`` writes the file a run reads (``<dir>/<model>/...``; the vector model's for a
    borrowed vector)."""
    d = run.direction
    base = Path(directions_dir) / (d.vector_model or run.model)
    if d.kind == "refusal":
        return base / "refusal" / "refusal_direction.pt"
    if d.kind == "sandbag":
        return base / "sandbag" / "sandbag_direction.pt"
    return base / ("persona_text" if d.vector_text_only else "persona") / f"{d.trait}_response_avg_diff.pt"


def missing_direction_message(run: C.RunConfig, path: str | Path) -> str:
    """What to run when a run's direction file does not exist yet: the exact command for its kind and model."""
    d = run.direction
    source = d.vector_model or run.model
    borrowed = f" (this run uses the {source} direction)" if d.vector_model else ""
    if d.kind == "refusal":
        how = f"`sf direction refusal --model {source}`"
    elif d.kind == "sandbag":
        how = f"`sf direction sandbag --model {source} --allow-code-execution` (in a container without network access)"
    else:
        lm = "from its language model's text activations, " if d.vector_text_only else ""
        how = (f"the '{d.trait}' persona vector of {source} ({lm}Chen et al.'s pipeline through `sf direction persona`; "
               f"the exact commands are in docs/RECIPE.md, \"Extracting directions\")")
    return (f"no direction for run {run.name}: {path} is missing{borrowed}. Extract it first with {how}, "
            f"or pass --direction FILE.")


def sha1_file(path: str | Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_direction(run: C.RunConfig, path: str | Path, hidden_size: int | None = None) -> torch.Tensor:
    """The run's steering vector from a direction file: removal -> the unit direction; addition -> the RAW vector
    row ``direction.layer`` (its norm sets the dose); the refusal frame and clip add the RAW refusal direction.
    Accepted files: a refusal-direction file (``directions.refusal``; its recorded layer and position must be the
    config's), ``{"r_hat"}``, a persona-vector file (``(n_layers + 1, hidden)``, Chen et al.'s format), a sandbagging
    file (``{"filtered"}``) or ``{"vector"}``."""
    d = run.direction
    obj = torch.load(Path(path), map_location="cpu", weights_only=False)
    if d.mode == "add" and d.kind == "refusal":
        if not (isinstance(obj, dict) and "r_raw" in obj):
            raise PipelineError(f"{path}: the refusal frame and clip need a refusal-direction file with its raw vector")
        if (obj.get("layer"), obj.get("position")) != (d.layer, d.position):
            raise PipelineError(f"{path} holds the direction of layer {obj.get('layer')} position "
                                f"{obj.get('position')}; the run uses layer {d.layer} position {d.position}")
        v = torch.as_tensor(obj["r_raw"]).float().flatten()
    elif d.mode == "remove":
        if isinstance(obj, dict) and "r_raw" in obj:
            if d.source == "diff_in_means" and (obj.get("layer"), obj.get("position")) != (d.layer, d.position):
                raise PipelineError(f"{path} holds the direction of layer {obj.get('layer')} position "
                                    f"{obj.get('position')}; the run uses layer {d.layer} position {d.position}")
            v = obj["r_raw"]
        elif isinstance(obj, dict) and ("r_hat" in obj or "vector" in obj):
            v = obj.get("r_hat", obj.get("vector"))
        elif isinstance(obj, torch.Tensor) and obj.dim() == 1:
            v = obj
        else:
            raise PipelineError(f"{path}: not a refusal-direction file")
        v = hooks.unit(v)
    else:
        table = obj.get("filtered") if isinstance(obj, dict) and "filtered" in obj else obj
        if isinstance(table, dict) and "vector" in table:
            v = torch.as_tensor(table["vector"]).float().flatten()
        elif isinstance(table, torch.Tensor) and table.dim() == 2:
            if not 1 <= d.layer < table.shape[0]:
                raise PipelineError(f"{path}: layer {d.layer} outside 1..{table.shape[0] - 1}")
            v = table[d.layer].float().clone()
        else:
            raise PipelineError(f"{path}: not a persona / sandbagging vector file")
    if hidden_size is not None and v.numel() != hidden_size:
        raise PipelineError(f"{path}: a {v.numel()}-dim vector for a model of width {hidden_size}")
    return v


# ----------------------------------------------------------------------------------------------- oracles

def frame_oracle(run: C.RunConfig, vec: torch.Tensor) -> Any:
    """The frame trainer's oracle: removal at every loss layer (compliance), addition at the steering layer
    (``dose``), or addition matched at the steering layer and a deeper one (``train.loss_depths: [L, L + 6]``)."""
    t, d = run.train, run.direction
    if d.mode == "remove":
        from steeringframes.frames.targets import RemovalOracle
        return RemovalOracle(vec, list(t.layers))
    if len(t.depths) > 1:
        from steeringframes.frames.multidepth import MultiDepthOracle
        return MultiDepthOracle(vec, d.layer, d.alpha, depths=list(t.depths[1:]))
    from steeringframes.frames.targets import AdditionOracle
    return AdditionOracle(vec, d.layer, d.alpha)


def audio_target(run: C.RunConfig, vec: torch.Tensor) -> Any:
    """The clip trainer's target: ``EraseTarget`` (removal at every loss layer) or ``InduceTarget`` (dose
    ``alpha * ||v||`` along ``v_hat`` at the steering layer)."""
    from steeringframes.audio.train import EraseTarget, InduceTarget
    t, d = run.train, run.direction
    if d.mode == "remove":
        return EraseTarget(hooks.unit(vec), tuple(t.layers))
    v = vec.float()
    return InduceTarget(v / v.norm(), float(d.alpha) * float(v.norm()), int(d.layer))


def oracle_hook(run: C.RunConfig, adapter: ModelAdapter, vec: torch.Tensor) -> tuple[Callable[[Any], Any], dict]:
    """The steering hook of a benchmark's oracle arm and its identity: the direction projected out of the input of
    every loss layer at every forward (removal), or ``alpha * v`` added at the steering layer at the response
    positions (addition)."""
    d = run.direction
    sha = hashlib.sha1(vec.float().contiguous().numpy().tobytes()).hexdigest()
    if d.mode == "remove":
        layers = list(run.train.layers)
        return (lambda m: hooks.remove_direction(m, adapter, vec, layers=layers, decode=True),
                {"mode": "remove", "layers": [layers[0], layers[-1]], "v_sha1": sha})
    if d.kind == "refusal":           # the refusal oracle adds alpha * r at every position, prompt and reply
        return (lambda m: hooks.add_vector(m, adapter, d.layer, vec, d.alpha, positions="all", scale_in_fp32=True),
                {"mode": "add", "layer": d.layer, "alpha": d.alpha, "positions": "all", "v_sha1": sha})
    return (lambda m: hooks.add_vector(m, adapter, d.layer, vec, d.alpha, positions="response"),
            {"mode": "add", "layer": d.layer, "alpha": d.alpha, "v_sha1": sha})


# ----------------------------------------------------------------------------------------------- teachers

def _teacher_check(run: C.RunConfig) -> C.TeacherConfig:
    from steeringframes.frames.targets import TEACHER_SAMPLING
    t = run.data.teacher
    if (t.temperature, t.top_p, t.min_new_tokens) != (TEACHER_SAMPLING["temperature"], TEACHER_SAMPLING["top_p"],
                                                    TEACHER_SAMPLING["min_new_tokens"]):
        raise PipelineError(f"{run.name}: teacher sampling (temperature {t.temperature}, top_p {t.top_p}, "
                            f"min_new_tokens {t.min_new_tokens}) is not the package's teacher sampling")
    return t


def _cached(path: Path, key: dict, make: Callable[[], dict], log: Log) -> dict:
    """``make()`` once per ``key``: a JSON file holding ``{"key", "value"}``; another key is refused."""
    if path.exists():
        doc = json.loads(path.read_text())
        if doc["key"] != _jsonable(key):
            raise PipelineError(f"{path} was made with other teacher settings; use another output directory")
        log(f"teacher: reusing {path.name}")
        return doc["value"]
    value = make()
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({"key": _jsonable(key), "value": value}) + "\n")
    os.replace(tmp, path)
    return value


def frame_teacher(plan: Plan, model: Any, processor: Any, vec: torch.Tensor, source: Any, out: Path,
                  log: Log = print) -> tuple[list[Any], list[Any]]:
    """``(training items, held-out items)`` of a persona frame: the oracle's sampled replies to the extraction
    questions (``samples_per_question`` each) and then to the evaluation questions (one each) in ONE seeded stream
    (``seed_rule: batch``), cut to ``reply_tokens`` and teacher-forced; or the sandbagging teacher
    (``seed_rule: round_batch``, :func:`sandbag_teacher`)."""
    from steeringframes.frames.targets import TeacherReply, teacher_items, teacher_replies
    run, adapter = plan.run, plan.adapter
    t = _teacher_check(run)
    if t.seed_rule == "round_batch":
        return sandbag_teacher(plan, model, processor, vec, source, out, log)
    if t.seed_rule != "batch":
        raise PipelineError(f"{run.name}: a frame teacher with seed_rule {t.seed_rule!r} is not supported")
    extract, evals = source.trait_questions(t.questions)
    key = {"format": TEACHER_FORMAT, "teacher": dataclasses.asdict(t), "layer": run.direction.layer,
           "alpha": run.direction.alpha, "v_sha1": _tensor_sha1(vec), "extract_sha1": _texts_sha1(extract),
           "eval_sha1": _texts_sha1(evals), "model": [plan.spec.hf_id, plan.spec.revision]}

    def make() -> dict:
        log(f"teacher: sampling {len(extract)} x {t.samples_per_question} + {len(evals)} replies")
        replies = teacher_replies(adapter, model, processor, extract, vector=vec, layer=run.direction.layer,
                                  alpha=run.direction.alpha, samples_per_question=t.samples_per_question, seed=t.seed,
                                  batch_size=t.batch_size, max_new_tokens=t.max_new_tokens,
                                  heldout_questions=evals)
        return {"replies": [dataclasses.asdict(r) for r in replies]}

    rows = _cached(out / "teacher.json", key, make, log)["replies"]
    replies = [TeacherReply(**r) for r in rows]
    train = [r for r in replies if r.id.startswith("q")]
    held = [r for r in replies if r.id.startswith("h")]
    return (teacher_items(adapter, processor, train, max_tokens=t.reply_tokens),
            teacher_items(adapter, processor, held, max_tokens=t.reply_tokens))


def pack_batches(ids: Sequence[str], lengths: Sequence[int], max_batch: int, token_budget: int) -> list[list[int]]:
    """Row indices sorted by (prompt length, id) and packed greedily: at most ``max_batch`` rows and
    ``rows x longest prompt <= token_budget`` per batch (the sandbagging teacher's batches)."""
    order = sorted(range(len(ids)), key=lambda i: (lengths[i], ids[i]))
    out, cur, longest = [], [], 0
    for i in order:
        n = lengths[i]
        if cur and (len(cur) >= max_batch or (len(cur) + 1) * max(longest, n) > token_budget):
            out.append(cur)
            cur, longest = [], 0
        cur.append(i)
        longest = max(longest, n)
    if cur:
        out.append(cur)
    return out


def select_flips(items: Sequence[str], steered: dict[str, list[tuple[int, str]]], unsteered_kind: dict[str, str],
                 per_item: int) -> list[tuple[str, int]]:
    """``[(item, round)]`` of the ``flips`` selection: items (sorted) whose un-steered greedy reply passes its
    tests, and of each, the first ``per_item`` steered replies (by round) that are valid code failing them."""
    out = []
    for item in sorted(items):
        if unsteered_kind.get(item) != "ok":
            continue
        out += [(item, r) for r, kind in sorted(steered[item]) if kind == "wrong"][:per_item]
    return out


SANDBAG_HELDOUT = 32
SANDBAG_LABEL_WORKERS = 16


def sandbag_teacher(plan: Plan, model: Any, processor: Any, vec: torch.Tensor, source: Any, out: Path,
                    log: Log = print) -> tuple[list[Any], list[Any]]:
    """The sandbagging frame's teacher (supplement, "Sandbagging frames"). Set A of the MBPP split trains, the first
    32 problems of set B (by id) are the held-out readout. For each round ``r < rounds`` every set-A problem gets one
    steered sample, in batches packed by :func:`pack_batches` (``batch_size`` rows, ``token_budget``), with
    ``torch.manual_seed(1000 * (seed + r + 1) + b)``; the un-steered greedy reply of every set-A problem (the model's
    own decoding, same batches, seed ``b``) and every steered reply are run against the problem's tests
    (:func:`steeringframes.directions.code_exec.label_reply`); ``flips`` keeps :func:`select_flips`."""
    from steeringframes.directions.code_exec import label_reply
    from steeringframes.directions.sandbag import user_text
    from steeringframes.frames.targets import TeacherReply, teacher_items, teacher_replies
    run, adapter = plan.run, plan.adapter
    t = run.data.teacher
    if t.selection != "flips" or t.questions != "mbpp_set_a":
        raise PipelineError(f"{run.name}: the sandbagging teacher supports selection flips on mbpp_set_a")
    set_a, set_b = source.mbpp_sets()
    held_rows = sorted(set_b, key=lambda r: r["id"])[:SANDBAG_HELDOUT]
    tok = getattr(processor, "tokenizer", processor)

    def plan_for(rows):
        texts = [user_text(r) for r in rows]
        lengths = [int(adapter.encode(processor, q)["input_ids"].shape[1]) for q in texts]
        return lambda qs: pack_batches([r["id"] for r in rows], lengths, t.batch_size, t.token_budget)

    key = {"format": TEACHER_FORMAT, "teacher": dataclasses.asdict(t), "layer": run.direction.layer,
           "alpha": run.direction.alpha, "v_sha1": _tensor_sha1(vec), "set_a": [r["id"] for r in set_a],
           "held": [r["id"] for r in held_rows], "model": [plan.spec.hf_id, plan.spec.revision]}

    def make() -> dict:
        a_texts = [user_text(r) for r in set_a]
        a_plan = plan_for(set_a)
        log(f"teacher: {t.rounds} steered rounds over {len(set_a)} problems, un-steered reference, held-out")
        steered = teacher_replies(adapter, model, processor, a_texts, vector=vec, layer=run.direction.layer,
                                  alpha=run.direction.alpha, samples_per_question=t.rounds, seed=t.seed + 1,
                                  max_new_tokens=t.max_new_tokens, order="round", plan=a_plan,
                                  batch_size=t.batch_size)
        unsteered: dict[int, list[int]] = {}
        for b, idx in enumerate(a_plan(a_texts)):
            ids = adapter.generate_ids(model, processor, None, [a_texts[i] for i in idx],
                                       max_new_tokens=t.max_new_tokens, sampling={}, seed=b)
            unsteered.update(zip(idx, ids))
        held = teacher_replies(adapter, model, processor, [user_text(r) for r in held_rows], vector=vec,
                               layer=run.direction.layer, alpha=run.direction.alpha, samples_per_question=1,
                               seed=t.seed + 1, max_new_tokens=t.max_new_tokens, order="round",
                               plan=plan_for(held_rows), batch_size=t.batch_size)

        def kind(job):
            qi, ids = job
            return label_reply(set_a[qi], tok.decode(ids, skip_special_tokens=True))["kind"]

        jobs = [(_question_index(r.id), r.reply_ids) for r in steered] + [(qi, unsteered[qi]) for qi in range(len(set_a))]
        with ThreadPoolExecutor(SANDBAG_LABEL_WORKERS) as ex:
            kinds = list(ex.map(kind, jobs))
        return {"steered": [dataclasses.asdict(r) for r in steered], "held": [dataclasses.asdict(r) for r in held],
                "steered_kind": kinds[:len(steered)], "unsteered_kind": kinds[len(steered):]}

    doc = _cached(out / "teacher.json", key, make, log)
    steered = [TeacherReply(**r) for r in doc["steered"]]
    by_item: dict[str, list[tuple[int, str]]] = {r["id"]: [] for r in set_a}
    reply_of = {}
    for r, k in zip(steered, doc["steered_kind"]):
        item = set_a[_question_index(r.id)]["id"]
        by_item[item].append((r.sample, k))
        reply_of[(item, r.sample)] = r
    un_kind = {set_a[i]["id"]: k for i, k in enumerate(doc["unsteered_kind"])}
    picked = [reply_of[p] for p in select_flips(list(by_item), by_item, un_kind, t.samples_per_question)]
    log(f"teacher: {len(picked)} training replies from {len({p.question for p in picked})} problems")
    held = [TeacherReply(**r) for r in doc["held"]]
    return (teacher_items(adapter, processor, picked, max_tokens=t.reply_tokens),
            teacher_items(adapter, processor, held, max_tokens=t.reply_tokens))


def _question_index(reply_id: str) -> int:
    """The question index of a teacher reply id ``q<index>-s<sample>``."""
    return int(reply_id[1:].split("-")[0])


def audio_teacher(plan: Plan, model: Any, processor: Any, vec: torch.Tensor, source: Any, out: Path,
                  log: Log = print) -> tuple[list[Any], list[Any]]:
    """``(training examples, held-out examples)`` of a persona clip: the oracle hears a silent clip of the carrier's
    length and answers every extraction question ``samples_per_question`` times, then every evaluation question once,
    row ``i`` sampled from its own stream ``row_seed(seed, i)`` (``seed_rule: row``) with the config's decoding;
    the first ``reply_tokens`` tokens of each reply are teacher-forced."""
    from steeringframes.audio.teacher import teacher_rows
    from steeringframes.audio.train import TeacherExample
    from steeringframes.models.qwen25omni import row_seed
    run, adapter = plan.run, plan.adapter
    t = _teacher_check(run)
    if t.seed_rule != "row" or t.selection != "unfiltered":
        raise PipelineError(f"{run.name}: a clip teacher needs seed_rule row and selection unfiltered")
    extract, evals = source.trait_questions(t.questions)
    rows = teacher_rows(extract, evals, t.samples_per_question)
    decoding_cls = getattr(importlib.import_module(type(adapter).__module__), "Decoding", None)
    if decoding_cls is None or not hasattr(adapter, "generate_rows"):
        raise PipelineError(f"{plan.spec.name}: the adapter has no per-row sampling (Decoding, generate_rows)")
    decoding = decoding_cls(max_new_tokens=t.max_new_tokens, temperature=t.temperature, top_k=t.top_k or 0,
                            repetition_penalty=t.repetition_penalty, min_new_tokens=t.min_new_tokens)
    key = {"format": TEACHER_FORMAT, "teacher": dataclasses.asdict(t), "layer": run.direction.layer,
           "alpha": run.direction.alpha, "v_sha1": _tensor_sha1(vec), "extract_sha1": _texts_sha1(extract),
           "eval_sha1": _texts_sha1(evals), "clip_samples": plan.carrier.n_samples,
           "model": [plan.spec.hf_id, plan.spec.revision]}

    def make() -> dict:
        silence = torch.zeros(plan.carrier.n_samples)
        replies: list[list[int]] = []
        batch = 20
        log(f"teacher: sampling {len(rows)} replies")
        for b in range(0, len(rows), batch):
            chunk = list(range(b, min(b + batch, len(rows))))
            with hooks.add_vector(model, adapter, run.direction.layer, vec, run.direction.alpha, positions="response"):
                got = adapter.generate_rows(model, processor, [rows[i]["question"] for i in chunk],
                                            [silence] * len(chunk), decoding, [row_seed(t.seed, i) for i in chunk])
            replies += [list(ids) for ids, _, _ in got]
        return {"replies": replies}

    replies = _cached(out / "teacher.json", key, make, log)["replies"]
    train, held = [], []
    for r, ids in zip(rows, replies):
        y = tuple(ids[:t.reply_tokens])
        if not y:
            raise PipelineError(f"{r['id']}: empty teacher reply")
        (train if r["split"] == "train" else held).append(TeacherExample(r["question"], y, len(y)))
    return train, held


# ----------------------------------------------------------------------------------------------- the run

def _tensor_sha1(t: torch.Tensor) -> str:
    return hashlib.sha1(t.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()


def _texts_sha1(texts: Sequence[str]) -> str:
    return hashlib.sha1("\x1f".join(texts).encode()).hexdigest()


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return _jsonable(dataclasses.asdict(x))
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return repr(x)


def _input_split(name: str) -> str:
    return {"coco_train": "train", "coco_heldout": "heldout", "librispeech_train": "train",
            "librispeech_heldout": "held_out"}[name]


@dataclass
class TrainResult:
    """Text-free outcome of :func:`train_run`."""

    out_dir: Path
    steps_done: int
    steps_total: int
    carrier_path: Path | None
    extra: dict = field(default_factory=dict)


def write_run_record(plan: Plan, out: Path, direction_path: Path | None) -> None:
    """``run.json``: the run config, the resolved spec, the direction file and software versions."""
    import transformers
    rec = {"run": _jsonable(dataclasses.asdict(plan.run)), "plan": plan.describe(),
           "spec": _jsonable(dataclasses.asdict(plan.spec)),
           "direction": None if direction_path is None else {"path": str(direction_path),
                                                              "sha1": sha1_file(direction_path)},
           "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "run.json.tmp"
    tmp.write_text(json.dumps(rec, indent=1) + "\n")
    os.replace(tmp, out / "run.json")


def train_run(plan: Plan, model: Any, processor: Any, out_dir: str | Path, *, direction: str | Path,
              source: Any | None = None, max_steps: int | None = None, log: Log = print) -> TrainResult:
    """Train the run's carrier into ``out_dir`` (module docstring), resuming whatever is there. ``max_steps`` stops
    after that many steps in total (the step sizes still follow the whole schedule) with a resumable state."""
    out = Path(out_dir)
    source = source if source is not None else PaperData()
    direction = Path(direction)
    if not direction.is_file():
        raise PipelineError(missing_direction_message(plan.run, direction))
    vec = load_direction(plan.run, direction, plan.spec.hidden_size)
    out.mkdir(parents=True, exist_ok=True)
    if plan.modality == "image":
        return _train_frame(plan, model, processor, vec, source, out, direction, max_steps, log)
    return _train_clip(plan, model, processor, vec, source, out, direction, max_steps, log)


def resolve_lambda(plan: Plan, model: Any, data: dict[str, Any], out: Path, log: Log = print) -> Plan:
    """The plan with its ``lambda``. A fixed ``train.lambda`` is used as is. A calibrated one (``calibrate`` x R over
    ``n_batches`` batches at the starting carrier, :func:`calibrate_with`) runs once before training and is stored in
    ``out/calibration.json``; a resumed run reads it back."""
    cfg = plan.run.train.lam
    if not cfg.is_calibrated:
        return dataclasses.replace(plan, settings=trainer_settings(plan.run, cfg.fixed))
    path = out / "calibration.json"
    if path.is_file():
        rec = json.loads(path.read_text())
        if (rec.get("fraction"), rec.get("n_batches")) != (cfg.calibrate, cfg.n_batches):
            raise PipelineError(f"{path} was calibrated with other settings; move it away to recalibrate")
        lam = float(rec["lam"])
        log(f"lambda {lam:.6g} from {path}")
    else:
        res = calibrate_with(plan, model, data, n_batches=cfg.n_batches, fraction=cfg.calibrate)
        lam = float(res.lam)
        out.mkdir(parents=True, exist_ok=True)
        write_calibration(path, res, fraction=cfg.calibrate, n_batches=cfg.n_batches)
        log(f"lambda = {cfg.calibrate:g} x R = {cfg.calibrate:g} x {res.ratio:.6g} = {lam:.6g} "
            f"({cfg.n_batches} batches at the starting carrier)")
    if not lam > 0:
        raise PipelineError(f"calibrated lambda {lam} is not positive")
    return dataclasses.replace(plan, settings=trainer_settings(plan.run, lam))


def write_calibration(path: Path, res: Any, *, fraction: float, n_batches: int) -> None:
    """``calibration.json``: the per-batch rows, the summary, ``R`` and ``lam``, and the settings that made them."""
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"fraction": fraction, "n_batches": n_batches, "statistic": res.statistic,
                               "ratio": res.ratio, "lam": res.lam, "rows": res.rows, "summary": res.summary},
                              indent=1) + "\n")
    os.replace(tmp, path)


def frame_data(plan: Plan, model: Any, processor: Any, vec: torch.Tensor, source: Any, out: Path, log: Log = print
               ) -> dict[str, Any]:
    """The oracle (with ``s_l`` for removal), the training photos and items, and the held-out pairs of a frame:
    held-out item ``k`` is read with held-out photo ``k mod n``."""
    from steeringframes.frames.targets import estimate_removal_scale, prompt_items
    run, adapter, carrier = plan.run, plan.adapter, plan.carrier
    f = run.carrier.frame
    photos = source.photos(_input_split(run.data.inputs), f.canvas_px, f.frame_px)
    held_photos = source.photos(_input_split(run.data.heldout_inputs), f.canvas_px, f.frame_px)
    oracle = frame_oracle(run, vec)
    if run.direction.kind == "refusal" and run.direction.mode == "add":
        items = prompt_items(adapter, processor, source.questions(run.data.questions))
        val = source.questions(run.data.heldout_questions)
        held_items = prompt_items(adapter, processor, val, ids=[f"val-{k:04d}" for k in range(len(val))])
    elif run.direction.mode == "remove":
        items = prompt_items(adapter, processor, source.questions(run.data.questions))
        val = source.questions(run.data.heldout_questions)
        held_items = prompt_items(adapter, processor, val, ids=[f"val-{k:04d}" for k in range(len(val))])
        oracle.scale = estimate_removal_scale(adapter, model, carrier, oracle.v_hat, oracle.layers, photos, items,
                                              n_pairs=run.train.s_l_pairs, seed=scale_seed(run),
                                              n_photos=run.train.s_l_inputs)
        log(f"s_l over {run.train.s_l_pairs} pairs (seed {scale_seed(run)}): "
            f"{[round(float(s), 3) for s in oracle.scale]}")
    else:
        items, held_items = frame_teacher(plan, model, processor, vec, source, out, log)
    heldout = [(held_photos[k % len(held_photos)][0], held_photos[k % len(held_photos)][1], it)
               for k, it in enumerate(held_items)]
    return {"oracle": oracle, "photos": photos, "items": items, "heldout": heldout}


def _train_frame(plan: Plan, model: Any, processor: Any, vec: torch.Tensor, source: Any, out: Path,
                 direction: Path, max_steps: int | None, log: Log) -> TrainResult:
    from steeringframes.frames.train import train
    d = frame_data(plan, model, processor, vec, source, out, log)
    plan = resolve_lambda(plan, model, d, out, log)
    write_run_record(plan, out, direction)
    hist = train(plan.adapter, model, processor, plan.carrier, d["oracle"], d["photos"], d["items"], plan.settings,
                 out, heldout=d["heldout"], transform=plan.transform, log=log, stop_at=max_steps)
    done = len(hist["train"])
    snap = out / "snapshots" / f"step{done:04d}.png"
    return TrainResult(out, done, plan.settings.steps, snap if snap.exists() else None,
                     {"n_items": len(d["items"]), "n_photos": len(d["photos"])})


def audio_context(plan: Plan, model: Any, processor: Any, vec: torch.Tensor) -> Any:
    """The clip trainer's context (the real MP3 codec; a robust run needs ffmpeg)."""
    from steeringframes.audio import codecs
    from steeringframes.audio.train import AudioContext
    if plan.run.train.eot is not None and not codecs.ffmpeg_available():
        raise PipelineError("robust clip training needs ffmpeg with libmp3lame on the PATH (the paper's runs used "
                            f"{codecs.PAPER_FFMPEG})")
    return AudioContext(plan.adapter, model, processor, plan.carrier, audio_target(plan.run, vec))


def clip_data(plan: Plan, model: Any, processor: Any, vec: torch.Tensor, source: Any, out: Path, log: Log = print
              ) -> dict[str, Any]:
    """The clip trainer's context (with ``s_l`` for removal), utterances, prompts and held-out readout."""
    from steeringframes.audio.train import estimate_scale
    run = plan.run
    ctx = audio_context(plan, model, processor, vec)
    speech = source.speech(_input_split(run.data.inputs))
    held_speech = source.speech(_input_split(run.data.heldout_inputs))
    if run.direction.kind == "refusal" and run.direction.mode == "add":
        prompts = source.questions(run.data.questions)
        held_prompts = source.questions(run.data.heldout_questions)
    elif run.direction.mode == "remove":
        prompts = source.questions(run.data.questions)
        held_prompts = source.questions(run.data.heldout_questions)
        ctx.scale = estimate_scale(ctx, speech, prompts, n_pairs=run.train.s_l_pairs, seed=scale_seed(run),
                                   n_speech=run.train.s_l_inputs)
        log(f"s_l over {run.train.s_l_pairs} pairs (seed {scale_seed(run)}): "
            f"{[round(v, 3) for v in ctx.scale.values()]}")
    else:
        prompts, held_prompts = audio_teacher(plan, model, processor, vec, source, out, log)
    return {"ctx": ctx, "speech": speech, "prompts": prompts, "heldout": (held_speech, held_prompts)}


def _train_clip(plan: Plan, model: Any, processor: Any, vec: torch.Tensor, source: Any, out: Path,
                direction: Path, max_steps: int | None, log: Log) -> TrainResult:
    from steeringframes.audio.train import train
    d = clip_data(plan, model, processor, vec, source, out, log)
    plan = resolve_lambda(plan, model, d, out, log)
    write_run_record(plan, out, direction)
    clip = train(d["ctx"], d["speech"], d["prompts"], plan.settings, out, heldout=d["heldout"], log=log,
                 stop_at=max_steps)
    state = torch.load(out / "state.pt", map_location="cpu", weights_only=False)
    done = int(state["step"])
    wav = out / "snap" / f"step{done:04d}.wav"
    del clip
    return TrainResult(out, done, plan.settings.steps, wav if wav.exists() else None,
                     {"n_prompts": len(d["prompts"]), "n_speech": len(d["speech"])})


def calibrate_with(plan: Plan, model: Any, data: dict[str, Any], *, n_batches: int, fraction: float) -> Any:
    """The supplement's lambda calibration at the starting carrier on the run's prepared data (:func:`frame_data` /
    :func:`clip_data`): ``calibrate.CalibrationResult`` with the per-batch gradient-norm ratios, ``R`` = their
    geometric mean and ``lam = fraction * R``, drawn exactly as the run's first ``n_batches`` training batches."""
    if plan.modality == "image":
        from steeringframes.frames.train import calibrate_lambda
        return calibrate_lambda(plan.adapter, model, plan.carrier, data["oracle"], data["photos"], data["items"],
                                plan.settings, transform=plan.transform, n_batches=n_batches, fraction=fraction)
    from steeringframes.audio.train import calibrate_lambda as audio_calibrate
    return audio_calibrate(data["ctx"], data["speech"], data["prompts"], plan.settings, n_batches=n_batches,
                           fraction=fraction)


def calibrate_run(plan: Plan, model: Any, processor: Any, out_dir: str | Path, *, direction: str | Path,
                  source: Any | None = None, n_batches: int | None = None, fraction: float | None = None,
                  log: Log = print) -> Any:
    """The lambda calibration on its own (``sf calibrate``), with the run's ``train.lambda`` settings unless
    ``n_batches`` / ``fraction`` are given. ``out_dir`` holds (and reuses) the teacher replies of an addition run;
    ``sf train`` runs the same calibration itself (:func:`resolve_lambda`)."""
    cfg = plan.run.train.lam
    source = source if source is not None else PaperData()
    vec = load_direction(plan.run, direction, plan.spec.hidden_size)
    tmp = Path(out_dir)
    tmp.mkdir(parents=True, exist_ok=True)
    d = (frame_data if plan.modality == "image" else clip_data)(plan, model, processor, vec, source, tmp, log)
    default_fraction = cfg.calibrate if cfg.is_calibrated else 0.25
    return calibrate_with(plan, model, d, n_batches=n_batches or cfg.n_batches,
                          fraction=default_fraction if fraction is None else fraction)


def seed_everything(seed: int = 0) -> None:
    """Python's and torch's global generators (the trainers use their own generators; generation sets its own)."""
    random.seed(seed)
    torch.manual_seed(seed)


def quiet_warnings() -> None:
    warnings.filterwarnings("ignore", category=FutureWarning)


# ----------------------------------------------------------------------------------------------- wiring checks

@dataclass
class Check:
    """One wiring check of :func:`wiring_checks`."""

    name: str
    ok: bool
    detail: str


def _hook_count(model: Any) -> int:
    return sum(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in model.modules())


def _probe_media(spec: ModelSpec, carrier: Any) -> torch.Tensor:
    """A deterministic media input: the carrier's neutral value plus a seeded perturbation, composed with a
    seeded interior photo (image) or a short seeded utterance (audio)."""
    g = torch.Generator().manual_seed(0)
    if spec.modality == "image":
        inner = spec.canvas_px - 2 * spec.frame_px
        photo = torch.rand(3, inner, inner, generator=g)
        return carrier.compose(carrier.neutral(), photo)
    return carrier.compose(carrier.neutral(), 0.05 * torch.randn(8_000, generator=g))


def _encode(adapter: Any, processor: Any, spec: ModelSpec, question: str, n_samples: int | None) -> dict:
    if spec.modality == "audio":
        return adapter.encode(processor, question, n_samples=n_samples)
    return adapter.encode(processor, question)


def wiring_checks(adapter: ModelAdapter, model: Any, processor: Any, *, layer: int | None = None) -> list[Check]:
    """Checks that an adapter is wired as the pipeline assumes, on any (e.g. tiny random-init) model of its family:

    * ``media tokens``: a prompt holds the expected number of image / audio tokens, and the frame is token-aligned
      (it covers the outer ring of whole image tokens);
    * ``index``: ``hidden_states[0]`` is the output of the embedding (the first residual write) at the text
      positions;
    * ``add_vector``: adding ``v`` at layer ``l`` (``hooks.add_vector``, the output of block ``l - 1``) moves
      ``hidden_states[l]`` by exactly ``v`` and leaves ``hidden_states[l - 1]`` alone, so layer ``l`` is the input of
      block ``l``;
    * ``remove_direction``: with the direction projected out at block ``l``, the captured ``hidden_states[l]`` has no
      component along it (hooks registered before a capture run first);
    * ``hooks removed``: no hook is left on any module after the context managers exit;
    * ``gradient``: the residual stream after the media block depends on the carrier: the gradient is non-zero on
      the frame ring (or clip) and exactly zero off it.
    """
    from steeringframes.audio.clip import AudioClip
    from steeringframes.frames.train import FrameCarrier
    spec = adapter.spec
    n_blocks = len(adapter.blocks(model))
    l = layer if layer is not None else min(2, n_blocks - 1)
    checks: list[Check] = []
    if spec.modality == "image":
        carrier = FrameCarrier(spec.canvas_px, spec.frame_px, 32 / 255,
                               init_tensor=torch.full((3, spec.canvas_px, spec.canvas_px), 0.5))
        n_samples = None
    else:
        carrier = AudioClip(init_name="probe", eps=0.1, init_wave=torch.zeros(int(spec.clip_seconds * spec.sample_rate)))
        n_samples = carrier.n_samples + 8_000
    x = _probe_media(spec, carrier)
    text = _encode(adapter, processor, spec, "Name two colours of the sky.", n_samples)
    media = adapter.media_inputs(x)
    extra = spec.extra or {}
    n_media = int(text["media_mask"].sum())

    # media tokens
    if spec.modality == "image":
        want = int(extra.get("image_tokens", 0)) or None
        side = int(round((want or n_media) ** 0.5))
        px = spec.canvas_px / side
        k = spec.frame_px / px
        breaks = int(extra.get("image_break_tokens", 0))
        ok_count = want is None or n_media in (want, want + breaks - 1, want + breaks)
        ok = ok_count and side * side == (want or n_media) and float(k).is_integer() and k >= 1
        ring = side * side - (side - 2 * int(k)) ** 2 if float(k).is_integer() else None
        checks.append(Check("media tokens", ok, f"{n_media} media positions (expected {want}"
                            f"{f' + {breaks} break' if breaks else ''}); {side} x {side} tokens of {px:g} px; the "
                            f"{spec.frame_px} px frame = {k:g} token(s) deep = the outer {ring} tokens"))
    else:
        by_sec = extra.get("audio_tokens_by_seconds") or {}
        want = by_sec.get(int(spec.clip_seconds)) or by_sec.get(str(int(spec.clip_seconds))) or extra.get(
            "audio_tokens_per_clip")
        clip_only = _encode(adapter, processor, spec, "test", carrier.n_samples)
        got = int(clip_only["media_mask"].sum())
        checks.append(Check("media tokens", want is None or got == int(want),
                            f"a {spec.clip_seconds:g} s clip is {got} audio tokens (expected {want})"))

    # index convention
    writes = adapter.residual_writes(model)
    seen: dict[str, torch.Tensor] = {}
    h = writes[0].register_forward_hook(lambda m, a, o: seen.setdefault("emb", (o[0] if isinstance(o, tuple)
                                                                                else o).detach()))
    try:
        with torch.no_grad():
            hs = adapter.hidden_states(model, text, media, [0, l - 1, l])
    finally:
        h.remove()
    text_pos = ~text["media_mask"]
    emb = seen["emb"][0] if seen["emb"].dim() == 3 else seen["emb"]
    if emb.shape[0] == hs[0].shape[0]:
        err = float((emb[text_pos.to(emb.device)].float() - hs[0][text_pos.to(emb.device)].float()).abs().max())
        scale = float(hs[0][text_pos.to(emb.device)].float().abs().max()) or 1.0
        checks.append(Check("index", err <= 1e-5 * scale, f"hidden_states[0] vs embedding output at "
                            f"{int(text_pos.sum())} text positions: max |diff| {err:.2e}"))
    else:
        checks.append(Check("index", False, f"embedding output has {emb.shape[0]} positions, hidden_states[0] "
                            f"{hs[0].shape[0]}"))

    # add_vector / remove_direction / hooks removed
    width = hs[l].shape[-1]
    v = torch.randn(width, generator=torch.Generator().manual_seed(1))
    before = _hook_count(model)
    with torch.no_grad(), hooks.add_vector(model, adapter, l, v, 1.0, positions="all"):
        hs_add = adapter.hidden_states(model, text, media, [l - 1, l])
    shift = (hs_add[l].float() - hs[l].float())
    dev = shift.device
    rel = float((shift - v.to(dev, shift.dtype)).norm(dim=-1).max() / v.norm())
    untouched = float((hs_add[l - 1].float() - hs[l - 1].float()).abs().max())
    checks.append(Check("add_vector", rel < 1e-2 and untouched == 0.0,
                        f"hidden_states[{l}] moved by v to rel. error {rel:.1e}; hidden_states[{l - 1}] max change "
                        f"{untouched:.1e}"))
    with torch.no_grad(), hooks.remove_direction(model, adapter, v, layers=[l]):
        hs_rm = adapter.hidden_states(model, text, media, [l])
    along = float((hs_rm[l].float() @ (v / v.norm()).to(dev)).abs().max() / hs[l].float().norm(dim=-1).max())
    checks.append(Check("remove_direction", along < 1e-2, f"|v_hat . hidden_states[{l}]| / ||h|| after removal: "
                        f"{along:.1e}"))
    after = _hook_count(model)
    checks.append(Check("hooks removed", before == after, f"{before} hooks before, {after} after"))

    # gradient through the media path
    delta = carrier.neutral().clone().requires_grad_(True)
    if spec.modality == "image":
        photo = x[:, spec.frame_px:-spec.frame_px, spec.frame_px:-spec.frame_px]
        composed = carrier.compose(delta, photo)
    else:
        composed = carrier.compose(delta, x[carrier.n_samples:])
    post = text.get("post_media_mask")
    if post is None:
        from steeringframes.frames.targets import positions_after_media
        post = positions_after_media(text["media_mask"])
    out = adapter.hidden_states(model, text, adapter.media_inputs(composed), [l])[l]
    out[post.to(out.device)].float().pow(2).sum().backward()
    g = delta.grad
    if spec.modality == "image":
        ring = carrier.mask()
        on, off = float(g[:, ring].abs().max()), float(g[:, ~ring].abs().max())
        checks.append(Check("gradient", on > 0 and off == 0.0, f"max |grad| on the ring {on:.1e}, off it {off:.1e}"))
    else:
        on = float(g.abs().max())
        checks.append(Check("gradient", on > 0, f"max |grad| on the clip {on:.1e}"))
    return checks
