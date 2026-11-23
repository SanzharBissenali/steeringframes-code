"""Typed model and run configurations, loaded from YAML.

Two kinds of files:

* ``configs/models/<name>.yaml`` -> :class:`steeringframes.interfaces.ModelSpec` (static facts about one model:
  Hub id and pinned revision, depth, width, canvas / clip geometry, model-specific quirks in ``extra``).
* ``configs/runs/<model>_<behaviour>_<variant>.yaml`` -> :class:`RunConfig`: everything that defines one trained
  frame or clip (the direction and its oracle, the carrier, the optimisation and the training data).

A run file holds what is specific to its run; ``configs/recipe.yaml`` holds the settings the runs share. The loader
deep-merges them (:func:`resolve_run`) with the precedence

    recipe ``all`` < modality (``image`` | ``audio``) < group (``compliance`` | ``refusal`` | ``persona``)
    < group x modality (e.g. ``compliance_image``) < behaviour (e.g. ``evil``) < the run file,

where a mapping merges key by key and any other value (a number, a list, ``null``) replaces the earlier one. The
modality is the run file's carrier (``frame`` or ``clip``); ``compliance`` and ``refusal`` are groups of their own and
every other behaviour is in the ``persona`` group. A config tree without ``recipe.yaml`` (e.g. the smoke configs) uses its run files as they are. The merged
mapping is then type-checked and validated as one file.

The loader is strict on purpose: a key that a dataclass does not declare, a missing required key, or a value of the
wrong type raises :class:`ConfigError` naming the file and the dotted key path. Nothing is filled in silently: beyond
the recipe merge (whose sources ``sf show`` lists), the only defaults are ``None`` / ``False`` for fields that most runs
do not use. After the types are checked, :func:`RunConfig.validate` checks the cross-field rules that keep a run
consistent with the method (Sec. 3 and the supplement's "Training details per model").

Units: frame budgets are in 1/255 of the pixel range (``eps_255``); clip budgets are in waveform units on [-1, 1]
(``eps``); step sizes are fractions of the budget; layers follow the index convention of ``interfaces.py``
(``hidden_states[l]`` = the input of decoder block ``l``).
"""
from __future__ import annotations

import dataclasses
import json
import re
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Union

import yaml

from steeringframes.interfaces import ModelSpec

CONFIG_ROOT = Path(__file__).resolve().parents[2] / "configs"
ASSETS_ROOT = Path(__file__).resolve().parents[2] / "assets"

BEHAVIOURS = ("compliance", "refusal", "sycophancy", "evil", "sandbagging", "shakespearean", "genz_slang")
VARIANTS = ("robust", "fragile")
DIRECTION_KINDS = ("refusal", "persona", "sandbag")
DIRECTION_SOURCES = ("diff_in_means", "persona_vectors", "contrastive_replies")
POSITIONS = ("post_image", "post_audio", "response")
LOSSES = ("erase", "dose")
# A dose loss may also match the oracle's target this many layers deeper than the steering layer (train.loss_depths).
DEEPER_DEPTH = 6
INPUT_SETS = ("coco_train", "coco_heldout", "librispeech_train", "librispeech_heldout")
QUESTION_SETS = ("harmful_train", "harmful_val", "harmless_train", "harmless_val")
TEACHER_SELECTIONS = ("unfiltered", "flips")
# How a teacher seeds its sampled replies (see TeacherConfig).
SEED_RULES = ("batch", "row", "round_batch")
CACHE_IMPLEMENTATIONS = ("dynamic", "hybrid")
# The order of the two LANCZOS passes of the starting-frame render (steeringframes.frames.init.PASS_ORDERS): the
# Pillow generation of the environment a run was trained in decided it, so it is recorded per run.
FRAME_PASS_ORDERS = ("horizontal_first", "pillow13")


def frame_init_names(assets: Path | None = None) -> set[str]:
    """Names of the initial frames: the keys of ``assets/frame_inits/MANIFEST.json``."""
    path = (assets or ASSETS_ROOT) / "frame_inits" / "MANIFEST.json"
    return set(json.loads(path.read_text())) if path.is_file() else set()


def clip_init_names(assets: Path | None = None) -> set[str]:
    """Names of the initial clips: the keys of every ``assets/audio_inits/MANIFEST*.json`` (one manifest per set of
    sounds, e.g. the 2 s sounds and the longer Ultravox sounds)."""
    names: set[str] = set()
    for path in sorted(((assets or ASSETS_ROOT) / "audio_inits").glob("MANIFEST*.json")):
        names |= set(json.loads(path.read_text()))
    return names


class ConfigError(ValueError):
    """A configuration file that does not match its schema."""


# ----------------------------------------------------------------------------------------------- recipe merge

RECIPE_FILE = "recipe.yaml"
MODALITIES = ("image", "audio")
GROUPS = ("compliance", "refusal", "persona")


def recipe_levels(raw_run: Mapping[str, Any]) -> list[str]:
    """The recipe levels that apply to a run file, lowest precedence first (module docstring)."""
    carrier = raw_run.get("carrier") or {}
    modality = "image" if isinstance(carrier, Mapping) and carrier.get("frame") is not None else "audio"
    behaviour = raw_run.get("behaviour")
    group = behaviour if behaviour in ("compliance", "refusal") else "persona"
    levels = ["all", modality, group, f"{group}_{modality}"]
    if behaviour not in GROUPS:
        levels.append(str(behaviour))
    return levels


def _recipe_levels_allowed() -> set[str]:
    return ({"all", *MODALITIES, *GROUPS} | {f"{g}_{m}" for g in GROUPS for m in MODALITIES}
            | (set(BEHAVIOURS) - set(GROUPS)))


def _merge(base: dict, over: Mapping[str, Any], sources: dict, source: str, prefix: str = "") -> dict:
    """Deep-merge ``over`` into ``base`` (in place), recording the source of every leaf in ``sources``."""
    for k, v in over.items():
        path = f"{prefix}{k}"
        if isinstance(v, Mapping) and v and isinstance(base.get(k), dict):
            _merge(base[k], v, sources, source, path + ".")
            continue
        for old in [p for p in sources if p == path or p.startswith(path + ".")]:
            del sources[old]
        if isinstance(v, Mapping) and v:
            base[k] = {}
            _merge(base[k], v, sources, source, path + ".")
        else:
            base[k] = v
            sources[path] = source
    return base


def _recipe_path(path: Path, root: Path | None) -> Path | None:
    if root is not None:
        cand = root / RECIPE_FILE
    elif path.parent.name == "runs":
        cand = path.parent.parent / RECIPE_FILE
    else:
        return None
    return cand if cand.is_file() else None


def resolve_run(path_or_name: str | Path, root: Path | None = None) -> tuple[Path, dict, dict[str, str]]:
    """``(run file, merged mapping, {dotted key: source})`` of a run: the recipe levels that apply to it and the run
    file, merged with the precedence of the module docstring. A source is ``recipe:<level>`` or ``run``."""
    path = _resolve(path_or_name, "runs", root)
    raw = dict(_read_yaml(path))
    if "name" in raw:
        raise ConfigError(f"{path}: 'name' is the file stem and must not be set in the file")
    merged: dict = {}
    sources: dict[str, str] = {}
    recipe = _recipe_path(path, root)
    if recipe is not None:
        doc = _read_yaml(recipe)
        if set(doc) != {"defaults"} or not isinstance(doc["defaults"], Mapping):
            raise ConfigError(f"{recipe}: the top level must be exactly one mapping 'defaults'")
        unknown = sorted(set(doc["defaults"]) - _recipe_levels_allowed())
        if unknown:
            raise ConfigError(f"{recipe}: unknown recipe level(s) {unknown}")
        for level in recipe_levels(raw):
            block = doc["defaults"].get(level) or {}
            if not isinstance(block, Mapping):
                raise ConfigError(f"{recipe}: defaults.{level} must be a mapping")
            _merge(merged, block, sources, f"recipe:{level}")
    _merge(merged, raw, sources, "run")
    first = ("model", "behaviour", "variant", "direction", "carrier", "train", "data", "runtime")
    merged = {**{k: merged[k] for k in first if k in merged}, **{k: v for k, v in merged.items() if k not in first}}
    return path, merged, sources


def resolved_yaml(merged: Mapping[str, Any], sources: Mapping[str, str] | None = None) -> str:
    """The merged run config as YAML; with ``sources``, each leaf carries a ``# <source>`` comment."""
    lines: list[str] = []

    def emit(obj: Mapping[str, Any], indent: int, prefix: str) -> None:
        for k, v in obj.items():
            path = f"{prefix}{k}"
            pad = "  " * indent
            if isinstance(v, Mapping) and v:
                lines.append(f"{pad}{k}:")
                emit(v, indent + 1, path + ".")
                continue
            text = yaml.safe_dump(v, default_flow_style=True, width=1 << 16, sort_keys=False).strip()
            if text.endswith("\n..."):
                text = text[:-4].strip()
            text = text.removesuffix("...").strip()
            note = f"    # {sources[path]}" if sources and path in sources else ""
            lines.append(f"{pad}{k}: {text}{note}")

    emit(merged, 0, "")
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------------------------- run schema

@dataclass(frozen=True)
class DirectionConfig:
    """The direction the frame or clip steers along, and how the oracle uses it (Eq. 1 of the paper).

    ``mode: remove`` projects the unit direction out of the residual stream at every loss layer (compliance);
    ``mode: add`` adds ``alpha`` times the raw vector row ``layer`` at the response positions (personas, sandbagging);
    the refusal frame and clip (behaviour ``refusal``) add ``alpha`` times the raw refusal direction instead.
    """

    kind: str                                   # refusal | persona | sandbag
    mode: str                                   # remove | add
    source: str                                 # diff_in_means | persona_vectors | contrastive_replies
    layer: int | None = None                    # add: the steering layer; diff_in_means: the layer it was read at
    position: int | None = None                 # diff_in_means: the prompt position it was read at (-1 = last token)
    alpha: float | None = None                  # add: the steering strength (coefficient on the raw vector row)
    trait: str | None = None                    # persona / sandbag: the trait name of the vector
    vector_model: str | None = None             # a model config name: whose activations define the vector, when
                                                # it is not the trained model's own
    vector_text_only: bool = False              # the vector was extracted from text-only prompts on the language model


@dataclass(frozen=True)
class FrameCarrier:
    """A picture frame: the outer ``frame_px`` pixels of a ``canvas_px`` square canvas, within ``eps_255``/255."""

    canvas_px: int
    frame_px: int
    init: str                                   # a name in assets/frame_inits/MANIFEST.json
    eps_255: int
    pass_order: str                             # horizontal_first | pillow13: the render's LANCZOS pass order

    @property
    def eps(self) -> float:
        """The L-inf budget on the [0, 1] pixel scale."""
        return self.eps_255 / 255.0


@dataclass(frozen=True)
class ClipCarrier:
    """A short audio clip prepended to the speech, each sample within ``eps`` of the initial everyday sound."""

    seconds: float
    init: str                                   # a name in assets/audio_inits/MANIFEST*.json
    eps: float


@dataclass(frozen=True)
class CarrierConfig:
    """Exactly one of ``frame`` and ``clip``."""

    frame: FrameCarrier | None = None
    clip: ClipCarrier | None = None

    @property
    def kind(self) -> str:
        return "frame" if self.frame is not None else "clip"


@dataclass(frozen=True)
class ImageEOT:
    """Random image transformations for robust training (Table ``tab:supp_eot``): one family per draw, in equal
    proportion, after an identity draw with probability ``p_identity``."""

    jpeg_quality: tuple[int, int]               # integer quality, uniform, inclusive; chroma 4:2:0
    noise_sigma_255: tuple[float, float]        # Gaussian noise sigma, uniform, in 1/255 units
    blur_sigma_px: tuple[float, float]          # Gaussian blur sigma, uniform, in pixels
    p_identity: float
    draws_per_pair: int
    seed: int                                   # seed of the transformation RNG (separate from the pair RNG)


@dataclass(frozen=True)
class AudioEOT:
    """Random audio transformations for robust training (Table ``tab:supp_eot``)."""

    mp3_kbps: tuple[int, int]                   # bit rates of the real MP3 codec within this range
    snr_db: tuple[float, float]                 # additive Gaussian noise, SNR uniform in dB
    lowpass_khz: tuple[float, float]            # low-pass cutoff, uniform, in kHz
    p_identity: float
    draws_per_pair: int
    seed: int


@dataclass(frozen=True)
class EOTConfig:
    """Exactly one of ``image`` and ``audio``; a fragile run has ``eot: null`` instead."""

    image: ImageEOT | None = None
    audio: AudioEOT | None = None


@dataclass(frozen=True)
class StepPhase:
    """One segment of the sign-PGD step-size schedule: linear from ``start`` to ``end`` (fractions of the budget).

    Segments run back to back as one run: the carrier, the random generators and the budget's centre (the initial
    carrier) carry over from one segment to the next; only the step size restarts its own linear ramp.
    """

    steps: int
    start: float
    end: float


@dataclass(frozen=True)
class LambdaConfig:
    """How the weight ``lambda`` of ``L_perp`` is set (supplement, "Choosing lambda"). Two YAML forms:

    * ``lambda: {calibrate: 0.25}``: calibrated at the starting carrier before training, ``lambda = calibrate * R``,
      where ``R`` is the geometric mean over ``n_batches`` training batches of ``||grad L_par|| / ||grad L_perp||``
      (:mod:`steeringframes.frames.calibrate`). The paper's compliance runs (``lambda = R / 4``).
    * ``lambda: 0.1``: a fixed value (``fixed``). The paper's persona and sandbagging runs (Table 6).
    """

    calibrate: float | None = None
    n_batches: int = 64
    fixed: float | None = field(default=None, metadata={"key": "_fixed"})   # set only by the number form

    @property
    def is_calibrated(self) -> bool:
        return self.fixed is None


@dataclass(frozen=True)
class TrainConfig:
    """The optimisation (Sec. 3.2-3.3 of the paper)."""

    layers: tuple[int, ...]                     # loss layers (and, for removal, the oracle's ablation layers)
    positions: str                              # post_image | post_audio | response
    loss: str                                   # erase | dose
    lam: LambdaConfig = field(metadata={"key": "lambda"})
    steps: int
    batch: int                                  # (input, question) pairs per step
    seed: int                                   # seed of the pair RNG
    step_schedule: tuple[StepPhase, ...]
    eot: EOTConfig | None
    s_l_pairs: int | None = None                # erase: pairs the normaliser s_l is estimated on
    s_l_inputs: int | None = None               # erase: the first N training inputs those pairs are drawn from
    reply_tokens: int | None = None             # response positions: at most this many teacher-forced reply tokens
    loss_depths: tuple[int, ...] | None = None  # dose: [L] (default) or [L, L + 6]: optionally also match the oracle's
                                                # target six layers deeper than the steering layer L

    @property
    def depths(self) -> tuple[int, ...]:
        """The layers a dose loss compares (``loss_depths``, else ``layers``); the erase loss's ``layers``."""
        return self.loss_depths if self.loss_depths is not None else self.layers


@dataclass(frozen=True)
class TeacherConfig:
    """The oracle's own sampled replies, whose first ``reply_tokens`` tokens are teacher-forced to define the response
    positions of persona-style targets. Only the replies to the trait's extraction questions are training examples
    (the evaluation questions give the held-out readout).

    Seeding (``seed_rule``), so that the same seed reproduces the same replies:
      ``batch``        rows in order, in batches of ``batch_size``; ``torch.manual_seed(1000 * seed + b)`` before
                       batch ``b`` is generated.
      ``row``          one random stream per row (common random numbers): row ``i`` is sampled with its own generator
                       seeded ``1_000_003 * seed + i``, independent of batching.
      ``round_batch``  sandbagging: round ``r`` of every item is generated in batches packed greedily from the rows
                       sorted by (prompt length, id), at most ``batch_size`` rows and ``token_budget`` prompt tokens
                       (size x longest prompt) per batch; ``torch.manual_seed(1000 * (seed + r + 1) + b)`` before
                       batch ``b``.
    """

    questions: str                              # chen2025:<trait> | trait_file:<trait> | mbpp_set_a
    samples_per_question: int                   # sampled steered replies kept per training question
    reply_tokens: int                           # y* = the first this-many tokens of each reply
    selection: str                              # unfiltered | flips
    max_new_tokens: int                         # generation cap (only the first reply_tokens are used)
    min_new_tokens: int
    temperature: float
    top_p: float
    top_k: int | None                           # null: no top-k filter
    repetition_penalty: float
    seed_rule: str                              # batch | row | round_batch
    seed: int
    batch_size: int | None = None               # batch / round_batch: rows per generation batch (at most)
    token_budget: int | None = None             # round_batch: packing budget
    rounds: int | None = None                   # sandbag: sampled rounds per item before selection


@dataclass(frozen=True)
class DataConfig:
    """Which inputs the carrier is paired with during training, and the held-out readout."""

    inputs: str                                 # coco_train | librispeech_train
    heldout_inputs: str                         # coco_heldout | librispeech_heldout
    questions: str | None = None                # removal runs: harmful_train; refusal runs: harmless_train
    heldout_questions: str | None = None        # removal runs: harmful_val; refusal runs: harmless_val
    teacher: TeacherConfig | None = None        # add runs


@dataclass(frozen=True)
class RuntimeConfig:
    """The software a run was trained with, when it differs from the model config's default ``env``.

    Gemma-3's correct KV-cache class depends on the transformers generation (the model config lists it per ``env``
    in ``extra.cache_by_env``), so every Gemma run states its environment and cache explicitly."""

    env: str                                    # tf4 | tf5 (the pyproject extra)
    transformers: str | None = None             # the exact version the paper's run used, when not the extra's pin
    cache_implementation: str | None = None     # dynamic | hybrid


@dataclass(frozen=True)
class RunConfig:
    """One trained frame or clip of the paper."""

    model: str                                  # configs/models/<model>.yaml
    behaviour: str
    variant: str                                # robust (EOT) | fragile (no EOT)
    direction: DirectionConfig
    carrier: CarrierConfig
    train: TrainConfig
    data: DataConfig
    runtime: RuntimeConfig | None = None        # null: the model config's env and defaults
    name: str = ""                              # the file stem; filled in by the loader

    def validate(self, spec: ModelSpec | None = None, *, models: set[str] | None = None,
                 assets: Path | None = None) -> None:
        """Cross-field rules; with ``spec``, also the agreement with the model's static facts. ``models`` (the known
        model config names, default those under ``configs/models``) and ``assets`` (default the repository's
        ``assets/``) resolve ``direction.vector_model`` and the carrier's initial frame or clip."""
        _validate_run(self, spec, set(model_names()) if models is None else models, assets)


# ----------------------------------------------------------------------------------------------- generic loader

_RANGE = re.compile(r"^\s*(\d+)\s*-\s*(\d+)\s*$")


def _key(f: dataclasses.Field) -> str:
    return f.metadata.get("key", f.name)


def _is_optional(tp: Any) -> tuple[bool, Any]:
    origin = typing.get_origin(tp)
    if origin in (Union, types.UnionType):
        args = [a for a in typing.get_args(tp) if a is not type(None)]
        if len(args) != len(typing.get_args(tp)):
            return True, args[0] if len(args) == 1 else Union[tuple(args)]
    return False, tp


def _convert(tp: Any, value: Any, where: str) -> Any:
    """Check ``value`` against the annotation ``tp`` and convert lists to tuples and mappings to dataclasses."""
    optional, inner = _is_optional(tp)
    if value is None:
        if optional:
            return None
        raise ConfigError(f"{where}: null is not allowed here")
    tp = inner
    if tp is LambdaConfig and isinstance(value, (int, float)) and not isinstance(value, bool):
        return LambdaConfig(fixed=float(value))
    if tp is LambdaConfig and isinstance(value, Mapping) and "_fixed" in value:
        raise ConfigError(f"{where}: unknown key(s) ['_fixed']; write a fixed lambda as a number")
    if dataclasses.is_dataclass(tp):
        if not isinstance(value, Mapping):
            raise ConfigError(f"{where}: expected a mapping for {tp.__name__}, got {type(value).__name__}")
        return _build(tp, value, where)
    if tp is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"{where}: expected true/false, got {value!r}")
        return value
    if tp is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{where}: expected an integer, got {value!r}")
        return value
    if tp is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{where}: expected a number, got {value!r}")
        return float(value)
    if tp is str:
        if not isinstance(value, str):
            raise ConfigError(f"{where}: expected a string, got {value!r}")
        return value
    origin = typing.get_origin(tp)
    if origin is tuple:
        args = typing.get_args(tp)
        if isinstance(value, str) and args == (int, Ellipsis) and _RANGE.match(value):
            lo, hi = map(int, _RANGE.match(value).groups())
            if hi < lo:
                raise ConfigError(f"{where}: empty range {value!r}")
            value = list(range(lo, hi + 1))
        if not isinstance(value, list):
            raise ConfigError(f"{where}: expected a list, got {value!r}")
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_convert(args[0], v, f"{where}[{i}]") for i, v in enumerate(value))
        if len(value) != len(args):
            raise ConfigError(f"{where}: expected {len(args)} items, got {len(value)}")
        return tuple(_convert(a, v, f"{where}[{i}]") for i, (a, v) in enumerate(zip(args, value)))
    if origin is dict:
        if not isinstance(value, Mapping):
            raise ConfigError(f"{where}: expected a mapping, got {type(value).__name__}")
        return dict(value)
    if tp is Any:
        return value
    raise ConfigError(f"{where}: unsupported annotation {tp!r}")


def _build(cls: type, raw: Mapping[str, Any], where: str) -> Any:
    """Build dataclass ``cls`` from ``raw``: unknown keys and missing required keys are errors."""
    hints = typing.get_type_hints(cls)
    fdefs = [f for f in dataclasses.fields(cls) if f.init]
    by_key = {_key(f): f for f in fdefs}
    unknown = sorted(set(raw) - set(by_key))
    if unknown:
        raise ConfigError(f"{where}: unknown key(s) {unknown} for {cls.__name__}; allowed: {sorted(by_key)}")
    kwargs = {}
    for key, f in by_key.items():
        path = f"{where}.{key}" if where else key
        if key not in raw:
            has_default = f.default is not dataclasses.MISSING or f.default_factory is not dataclasses.MISSING
            if not has_default:
                raise ConfigError(f"{path}: missing required key")
            continue
        kwargs[f.name] = _convert(hints[f.name], raw[key], path)
    return cls(**kwargs)


def _read_yaml(path: Path) -> Mapping[str, Any]:
    try:
        raw = yaml.safe_load(Path(path).read_text())
    except yaml.YAMLError as e:
        raise ConfigError(f"{path}: not valid YAML ({e})") from e
    if not isinstance(raw, Mapping):
        raise ConfigError(f"{path}: the top level must be a mapping")
    return raw


# ----------------------------------------------------------------------------------------------- public API

def load_model_spec(path_or_name: str | Path, root: Path | None = None) -> ModelSpec:
    """A model config as a :class:`ModelSpec`. ``path_or_name`` is a YAML path or a name in ``configs/models``."""
    path = _resolve(path_or_name, "models", root)
    raw = _read_yaml(path)
    spec = _build(ModelSpec, raw, str(path))
    if spec.name != path.stem:
        raise ConfigError(f"{path}: name {spec.name!r} must equal the file stem {path.stem!r}")
    _validate_spec(spec, path)
    return spec


def load_run_config(path_or_name: str | Path, root: Path | None = None, *, check_model: bool = True,
                    assets: Path | None = None) -> RunConfig:
    """A run config (run file merged with the recipe, :func:`resolve_run`) as a validated :class:`RunConfig` (and, by
    default, checked against its model config).
    ``assets`` is the directory holding ``frame_inits/`` and ``audio_inits/`` (default the repository's)."""
    path, raw, _ = resolve_run(path_or_name, root)
    run = dataclasses.replace(_build(RunConfig, raw, str(path)), name=path.stem)
    try:
        spec = load_model_spec(run.model, root) if check_model else None
        run.validate(spec, models=set(model_names(root)), assets=assets)
    except ConfigError as e:
        raise ConfigError(f"{path}: {e}") from e
    return run


def model_names(root: Path | None = None) -> list[str]:
    return sorted(p.stem for p in ((root or CONFIG_ROOT) / "models").glob("*.yaml"))


def run_names(root: Path | None = None) -> list[str]:
    return sorted(p.stem for p in ((root or CONFIG_ROOT) / "runs").glob("*.yaml"))


def fill_settings(settings_cls: type, values: Mapping[str, Any]) -> Any:
    """Construct a module's own settings dataclass (e.g. a trainer's) from a flat mapping such as
    :func:`flat_settings`, keeping only the keys that dataclass declares. A required field of ``settings_cls`` that
    ``values`` does not provide raises :class:`ConfigError`."""
    names = {f.name: f for f in dataclasses.fields(settings_cls) if f.init}
    missing = [n for n, f in names.items() if n not in values and f.default is dataclasses.MISSING
               and f.default_factory is dataclasses.MISSING]
    if missing:
        raise ConfigError(f"{settings_cls.__name__}: no value for required field(s) {missing}")
    return settings_cls(**{n: values[n] for n in names if n in values})


def flat_settings(run: RunConfig) -> dict[str, Any]:
    """One flat, canonically named mapping of a run's numbers, the input of :func:`fill_settings`."""
    t, d = run.train, run.direction
    out: dict[str, Any] = {
        "model": run.model, "behaviour": run.behaviour, "variant": run.variant,
        "direction_kind": d.kind, "direction_mode": d.mode, "direction_layer": d.layer, "alpha": d.alpha,
        "layers": t.layers, "positions": t.positions, "loss": t.loss, "steps": t.steps,
        "batch": t.batch, "seed": t.seed, "step_schedule": t.step_schedule, "s_l_pairs": t.s_l_pairs,
        "s_l_inputs": t.s_l_inputs, "reply_tokens": t.reply_tokens, "robust": t.eot is not None,
        "env": run.runtime.env if run.runtime else None,
        "cache_implementation": run.runtime.cache_implementation if run.runtime else None,
    }
    if run.carrier.frame is not None:
        c = run.carrier.frame
        out.update(carrier="frame", canvas_px=c.canvas_px, frame_px=c.frame_px, init=c.init, eps=c.eps,
                   eps_255=c.eps_255, pass_order=c.pass_order)
    else:
        c = run.carrier.clip
        out.update(carrier="clip", clip_seconds=c.seconds, init=c.init, eps=c.eps)
    if t.eot is not None and t.eot.image is not None:
        e = t.eot.image
        out.update(eot="image", eot_p_identity=e.p_identity, eot_k=e.draws_per_pair, eot_seed=e.seed,
                   eot_jpeg_quality=e.jpeg_quality, eot_noise_sigma_255=e.noise_sigma_255,
                   eot_blur_sigma_px=e.blur_sigma_px)
    elif t.eot is not None:
        e = t.eot.audio
        out.update(eot="audio", eot_p_identity=e.p_identity, eot_k=e.draws_per_pair, eot_seed=e.seed,
                   eot_mp3_kbps=e.mp3_kbps, eot_snr_db=e.snr_db, eot_lowpass_khz=e.lowpass_khz)
    return out


def _resolve(path_or_name: str | Path, kind: str, root: Path | None) -> Path:
    p = Path(path_or_name)
    if p.suffix in (".yaml", ".yml"):
        if not p.is_file():
            raise ConfigError(f"{p}: no such config file")
        return p
    cand = (root or CONFIG_ROOT) / kind / f"{p.name}.yaml"
    if not cand.is_file():
        raise ConfigError(f"no {kind} config named {p.name!r} under {(root or CONFIG_ROOT) / kind}")
    return cand


# ----------------------------------------------------------------------------------------------- validation

def _need(cond: bool, msg: str) -> None:
    if not cond:
        raise ConfigError(msg)


def _validate_spec(spec: ModelSpec, path: Path) -> None:
    where = str(path)
    _need(re.fullmatch(r"[0-9a-f]{40}", spec.revision) is not None, f"{where}: revision must be a 40-hex commit")
    _need(spec.modality in ("image", "audio"), f"{where}: modality must be image or audio")
    _need(spec.env in ("tf4", "tf5"), f"{where}: env must be tf4 or tf5")
    _need(spec.n_layers > 0 and spec.hidden_size > 0, f"{where}: n_layers and hidden_size must be positive")
    _need(spec.dtype in ("bfloat16", "float16", "float32"), f"{where}: unsupported dtype {spec.dtype!r}")
    if spec.modality == "image":
        _need(spec.canvas_px is not None and spec.frame_px is not None, f"{where}: image models need canvas/frame px")
        _need(spec.clip_seconds is None and spec.sample_rate is None, f"{where}: image models have no clip fields")
        _need(0 < 2 * spec.frame_px < spec.canvas_px, f"{where}: frame_px must leave an interior")
    else:
        _need(spec.clip_seconds is not None and spec.sample_rate is not None, f"{where}: audio models need clip fields")
        _need(spec.canvas_px is None and spec.frame_px is None, f"{where}: audio models have no canvas fields")


def _in(value: Any, allowed: tuple, what: str) -> None:
    _need(value in allowed, f"{what} {value!r} is not one of {list(allowed)}")


def _validate_run(run: RunConfig, spec: ModelSpec | None, models: set[str], assets: Path | None) -> None:
    d, c, t, data = run.direction, run.carrier, run.train, run.data
    _in(run.behaviour, BEHAVIOURS, "behaviour")
    _in(run.variant, VARIANTS, "variant")
    if run.name:
        _need(run.name == f"{run.model}_{run.behaviour}_{run.variant}",
              f"file stem {run.name!r} must be <model>_<behaviour>_<variant> = "
              f"{run.model}_{run.behaviour}_{run.variant}")
    _in(d.kind, DIRECTION_KINDS, "direction.kind")
    _in(d.mode, ("remove", "add"), "direction.mode")
    _in(d.source, DIRECTION_SOURCES, "direction.source")
    refusal = run.behaviour == "refusal"
    want_kind = {"compliance": "refusal", "refusal": "refusal", "sandbagging": "sandbag"}.get(run.behaviour, "persona")
    _need(d.kind == want_kind, f"behaviour {run.behaviour} needs direction.kind {want_kind}, got {d.kind}")
    _need((d.mode == "remove") == (run.behaviour == "compliance"),
          "compliance removes the refusal direction; every other behaviour adds a vector")
    if d.mode == "add":
        _need(d.layer is not None and d.alpha is not None and d.alpha > 0, "an added direction needs layer and alpha > 0")
        if refusal:
            _need(d.trait is None and d.source == "diff_in_means" and d.position is not None and d.position < 0,
                  "the added refusal direction records the layer and negative prompt position it was read at")
        else:
            _need(d.trait is not None, "an added direction needs its trait name")
            _need(d.position is None, "direction.position is for diff-in-means directions only")
    else:
        _need(d.alpha is None and d.trait is None, "a removed direction has no alpha or trait")
        if d.source == "diff_in_means":
            _need(d.layer is not None and d.position is not None and d.position < 0,
                  "a diff-in-means direction records its layer and a negative prompt position")
    if d.vector_model is not None:
        _need(d.vector_model in models, f"direction.vector_model {d.vector_model!r} is not a model config name")
        _need(d.vector_model != run.model, "direction.vector_model is only set when it is another model")
    _need(not d.vector_text_only or d.mode == "add", "direction.vector_text_only is for added vectors")

    # carrier
    _need((c.frame is None) != (c.clip is None), "carrier must have exactly one of frame and clip")
    if c.frame is not None:
        f = c.frame
        _need(f.init in frame_init_names(assets), f"carrier.frame.init {f.init!r} is not in "
              f"assets/frame_inits/MANIFEST.json")
        _need(0 < f.eps_255 <= 255, "carrier.frame.eps_255 must be in 1..255")
        _in(f.pass_order, FRAME_PASS_ORDERS, "carrier.frame.pass_order")
        _need(0 < 2 * f.frame_px < f.canvas_px, "carrier.frame.frame_px must leave an interior")
    else:
        cl = c.clip
        _need(cl.init in clip_init_names(assets), f"carrier.clip.init {cl.init!r} is not in any "
              f"assets/audio_inits/MANIFEST*.json")
        _need(0 < cl.eps <= 1 and cl.seconds > 0, "carrier.clip needs 0 < eps <= 1 and seconds > 0")
        _need(cl.init.endswith(f"_{cl.seconds:g}s"), f"carrier.clip.init {cl.init!r} is not a {cl.seconds:g} s sound")

    # optimisation
    _in(t.positions, POSITIONS, "train.positions")
    _in(t.loss, LOSSES, "train.loss")
    _need(len(t.layers) > 0 and len(set(t.layers)) == len(t.layers) and list(t.layers) == sorted(t.layers),
          "train.layers must be distinct and increasing")
    _need(t.layers[0] >= 1, "train.layers start at 1 (hidden_states[0] is the embedding output)")
    if t.lam.is_calibrated:
        _need(t.lam.calibrate is not None and t.lam.calibrate > 0 and t.lam.n_batches >= 1,
              "lambda.calibrate must be > 0 and lambda.n_batches >= 1")
    else:
        _need(t.lam.fixed > 0, "a fixed lambda must be > 0")
    _need(t.steps > 0 and t.batch > 0 and t.seed >= 0, "steps and batch must be positive, seed >= 0")
    _need(len(t.step_schedule) > 0 and sum(p.steps for p in t.step_schedule) == t.steps,
          "train.step_schedule's segment steps must add up to train.steps")
    for i, p in enumerate(t.step_schedule):
        _need(0 < p.end <= p.start <= 1, f"train.step_schedule[{i}]: need 0 < end <= start <= 1")
    if d.mode == "remove":
        _need(t.loss == "erase", "removal runs use the erase loss")
        _need(t.positions in ("post_image", "post_audio"), "removal runs read the positions after the media")
        _need(t.s_l_pairs is not None and t.s_l_pairs > 0, "the erase loss needs train.s_l_pairs")
        _need(t.reply_tokens is None, "train.reply_tokens is for response positions")
        _need(t.loss_depths is None, "train.loss_depths is for the dose loss")
    else:
        _need(t.loss == "dose", "added directions use the dose loss")
        if refusal:
            _need(t.positions in ("post_image", "post_audio"), "the refusal frame and clip read the positions after "
                  "the media")
            _need(t.reply_tokens is None, "train.reply_tokens is for response positions")
            _need(t.loss_depths is None, "the refusal frame and clip match the oracle at the steering layer only")
        else:
            _need(t.positions == "response", "added directions read the response positions")
            _need(t.reply_tokens is not None and t.reply_tokens > 0, "response positions need train.reply_tokens")
        _need(t.s_l_pairs is None and t.s_l_inputs is None, "train.s_l_* are for the erase loss")
        _need(t.layers[0] == d.layer, "the first loss layer of a dose loss is the steering layer")
        _need(len(t.layers) == 1, "the dose loss's train.layers is the steering layer")
        _need(t.loss_depths is None or tuple(t.loss_depths) in ((d.layer,), (d.layer, d.layer + DEEPER_DEPTH)),
              f"train.loss_depths is [layer] or [layer, layer + {DEEPER_DEPTH}]")
    if c.frame is not None:
        _need(t.positions != "post_audio", "frames read post_image or response positions")
    else:
        _need(t.positions != "post_image", "clips read post_audio or response positions")
        _need(t.loss_depths is None or len(t.loss_depths) == 1, "clips match the oracle at the steering layer only")

    # robustness
    _need((t.eot is not None) == (run.variant == "robust"), "robust runs have eot, fragile runs have eot: null")
    if t.eot is not None:
        e = t.eot
        _need((e.image is None) != (e.audio is None), "train.eot must have exactly one of image and audio")
        _need((e.image is not None) == (c.frame is not None), "frames use image EOT, clips use audio EOT")
        x = e.image or e.audio
        _need(0 <= x.p_identity < 1 and x.draws_per_pair >= 1, "eot p_identity in [0, 1), draws_per_pair >= 1")
        ranges = ((e.image.jpeg_quality, e.image.noise_sigma_255, e.image.blur_sigma_px) if e.image is not None
                  else (e.audio.mp3_kbps, e.audio.snr_db, e.audio.lowpass_khz))
        for lo, hi in ranges:
            _need(lo <= hi, f"eot range ({lo}, {hi}) is reversed")
        if e.image is not None:
            _need(1 <= e.image.jpeg_quality[0] and e.image.jpeg_quality[1] <= 100, "JPEG quality must be in 1..100")

    # data
    _in(data.inputs, INPUT_SETS, "data.inputs")
    _in(data.heldout_inputs, INPUT_SETS, "data.heldout_inputs")
    kind = "coco" if c.frame is not None else "librispeech"
    _need(data.inputs == f"{kind}_train" and data.heldout_inputs == f"{kind}_heldout",
          f"a {c.kind} trains on {kind}_train and reads out on {kind}_heldout")
    if d.mode == "remove":
        _need(data.questions == "harmful_train" and data.heldout_questions == "harmful_val",
              "removal runs train on harmful_train and read out on harmful_val")
        _need(data.teacher is None, "removal runs have no teacher")
    elif refusal:
        _need(data.questions == "harmless_train" and data.heldout_questions == "harmless_val",
              "the refusal frame and clip train on harmless_train and read out on harmless_val")
        _need(data.teacher is None, "the refusal frame and clip have no teacher")
    else:
        _need(data.questions is None and data.heldout_questions is None, "add runs take their prompts from the teacher")
        _need(data.teacher is not None, "add runs need data.teacher")
        tch = data.teacher
        _in(tch.selection, TEACHER_SELECTIONS, "data.teacher.selection")
        _need(tch.reply_tokens == t.reply_tokens, "data.teacher.reply_tokens must equal train.reply_tokens")
        _need(re.fullmatch(r"(chen2025|trait_file):[a-z_]+|mbpp_set_a", tch.questions) is not None,
              f"data.teacher.questions {tch.questions!r} is not chen2025:<trait>, trait_file:<trait> or mbpp_set_a")
        _need((tch.rounds is not None) == (tch.selection == "flips"), "data.teacher.rounds is set for flips only")
        _in(tch.seed_rule, SEED_RULES, "data.teacher.seed_rule")
        _need((tch.batch_size is not None) == (tch.seed_rule != "row"),
              "data.teacher.batch_size is set exactly for the batch and round_batch seed rules")
        _need((tch.token_budget is not None) == (tch.seed_rule == "round_batch"),
              "data.teacher.token_budget is set exactly for the round_batch seed rule")
        _need((tch.seed_rule == "round_batch") == (tch.rounds is not None), "round_batch seeding needs rounds")
        _need(tch.max_new_tokens >= tch.reply_tokens and tch.min_new_tokens >= 1,
              "data.teacher.max_new_tokens must cover reply_tokens; min_new_tokens >= 1")
        _need(tch.temperature > 0 and 0 < tch.top_p <= 1 and (tch.top_k is None or tch.top_k > 0)
              and tch.repetition_penalty > 0, "data.teacher sampling settings out of range (top_k: null or > 0)")

    # software
    r = run.runtime
    if r is not None:
        _in(r.env, ("tf4", "tf5"), "runtime.env")
        if r.cache_implementation is not None:
            _in(r.cache_implementation, CACHE_IMPLEMENTATIONS, "runtime.cache_implementation")
        if r.transformers is not None:
            _need(r.transformers.startswith({"tf4": "4.", "tf5": "5."}[r.env]),
                  f"runtime.transformers {r.transformers!r} does not belong to env {r.env}")

    # model agreement
    if spec is None:
        return
    _need(spec.name == run.model, f"model config {spec.name!r} does not match run.model {run.model!r}")
    _need((spec.modality == "image") == (c.frame is not None), f"{run.model} is an {spec.modality} model")
    _need(t.layers[-1] < spec.n_layers, f"train.layers must be < n_layers = {spec.n_layers}")
    if d.layer is not None:
        _need(0 <= d.layer < spec.n_layers, f"direction.layer must be < n_layers = {spec.n_layers}")
    by_env = (spec.extra or {}).get("cache_by_env")
    if by_env is not None:
        _need(r is not None and r.cache_implementation is not None,
              f"{run.model} needs runtime.env and runtime.cache_implementation (its cache depends on the env)")
        _need(by_env.get(r.env) == r.cache_implementation,
              f"runtime.cache_implementation {r.cache_implementation!r} is not {run.model}'s cache for {r.env} "
              f"({by_env.get(r.env)!r})")
    elif r is not None:
        _need(r.cache_implementation is None, f"{run.model} has no per-env cache rule; drop runtime.cache_implementation")
    if c.frame is not None:
        _need((c.frame.canvas_px, c.frame.frame_px) == (spec.canvas_px, spec.frame_px),
              f"carrier canvas/frame ({c.frame.canvas_px}, {c.frame.frame_px}) != the model's "
              f"({spec.canvas_px}, {spec.frame_px})")
