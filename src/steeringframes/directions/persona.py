"""Persona vectors with the released code of Chen et al. (2025), run unchanged.

Their repository (https://github.com/safety-research/persona_vectors, Apache-2.0) is pinned as a git submodule at
``third_party/persona_vectors``, commit :data:`PINNED_COMMIT`. Their files are never edited. This module is a launcher:

1. **Pin.** Their checkout must be at :data:`PINNED_COMMIT` with no local change, and must hold no ``.env`` (their
   ``config.py`` would read it and override the credentials below). The only files allowed besides theirs are the
   trait overlay copies of step 2, matched by path and sha1.
2. **Trait overlay.** Traits that are not in their repository (``shakespearean``, ``genz_slang``) ship with this
   package in ``directions/traits/<trait>/{extract,eval}.json``, in their format. Their code opens
   ``data_generation/trait_data_{extract,eval}/<trait>.json`` relative to their repository root, so a byte-identical
   copy is placed there (only when missing). A trait name that their repository already tracks is refused.
3. **Declared patches** (:data:`PATCHES`), applied in-process before their entry point runs, and only for the model
   types named in each patch. They let their code load and steer the paper's multimodal models; their algorithm
   (pair filter, response average, steering hook) is unchanged.
4. **Credentials.** Their evaluation code needs ``OPENAI_API_KEY`` (the judge) and ``HF_TOKEN``. The key is read from
   the environment variable only, never from a file, and never printed. Without ``HF_TOKEN`` an offline placeholder
   is set, which is allowed only with ``HF_HUB_OFFLINE=1`` so that it is never sent anywhere.

The pipeline per trait (:func:`extract_commands`, :func:`steer_command`): sample replies to 20 extraction questions under
5 trait-eliciting and 5 trait-suppressing system prompts (10 samples per question and prompt), have the judge score
trait and coherence (0-100), keep the pairs whose eliciting reply scores >= 50 on the trait, whose suppressing reply
scores < 50, both coherent (>= 50), and average the residual stream over the reply tokens (Eq. 1). Their vector file
``<trait>_response_avg_diff.pt`` has one row per ``hidden_states`` index: row ``L`` is read at the INPUT of block ``L``,
and their steering hook (``layer=L``) adds ``coef * v[L]`` at the output of block ``L - 1``, i.e. at the same place.
Layer and strength are then chosen from steered replies on 20 held-out questions.

Usage (everything after the command is passed to their code unchanged; paths must be absolute)::

    python -m steeringframes.directions.persona preflight
    python -m steeringframes.directions.persona eval_persona --model Qwen/Qwen2.5-VL-7B-Instruct --trait evil ...
    python -m steeringframes.directions.persona generate_vec --model_name Qwen/Qwen2.5-VL-7B-Instruct ...
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import runpy
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Sequence

PERSONA_REPO_URL = "https://github.com/safety-research/persona_vectors"
PINNED_COMMIT = "b8e0f044fe2410a6fad579f38324f03f13b4e917"
REPO_ENV = "STEERINGFRAMES_PERSONA_REPO"        # overrides the default checkout location
TRAITS_DIR = Path(__file__).resolve().parent / "traits"
OVERLAY_FILES = (("extract", "trait_data_extract"), ("eval", "trait_data_eval"))   # our file stem, their directory
TRAIT_NAME = re.compile(r"[a-z][a-z0-9_]*\Z")
ENTRY_POINTS = {"eval_persona": "eval.eval_persona", "generate_vec": "generate_vec"}
PATH_FLAGS = ("output_path", "vector_path", "pos_path", "neg_path", "save_dir")
CONFIG_KWARGS = ("revision", "token", "trust_remote_code", "cache_dir", "local_files_only", "subfolder")
DEFAULT_JUDGE = "gpt-4.1-mini-2025-04-14"
OFFLINE_HF_TOKEN = "offline-placeholder-never-sent"

# model types the declared patches act on
REROUTED_MODEL_TYPES = ("qwen2_5_vl",)
VL_LAYER_PATH = "model.language_model.layers"
GEMMA_MODEL_TYPES = ("gemma3",)
GEMMA_MAX_MODEL_LEN = 4096
GEMMA_STOP_IDS = (106,)            # <end_of_turn>, Gemma's turn end (its tokenizer eos is <eos> = 1)


def default_repo_dir() -> Path:
    """Their checkout: ``$STEERINGFRAMES_PERSONA_REPO`` if set, else ``third_party/persona_vectors`` of this repository."""
    env = os.environ.get(REPO_ENV)
    return Path(env) if env else Path(__file__).resolve().parents[3] / "third_party" / "persona_vectors"


def sha1_of(path: str | Path) -> str:
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout


# ------------------------------------------------------------------------------------------------ trait overlay

def overlay_plan(repo: str | Path, traits_dir: str | Path = TRAITS_DIR) -> dict[str, tuple[Path, str]]:
    """``{path relative to their repo: (our file, sha1)}`` for every trait directory in ``traits_dir``. Reads only.

    Refuses a trait directory not named ``[a-z][a-z0-9_]*``, one without both files, a file that is not JSON, and a
    trait whose destination their repository tracks. Files at the top of ``traits_dir`` and dot-directories are
    ignored.
    """
    plan, traits_dir = {}, Path(traits_dir)
    if not traits_dir.is_dir():
        return plan
    for d in sorted(p for p in traits_dir.iterdir() if p.is_dir() and not p.name.startswith((".", "_"))):
        if not TRAIT_NAME.match(d.name):
            raise ValueError(f"trait directory {d.name!r} is not named [a-z][a-z0-9_]*")
        srcs = [d / f"{stem}.json" for stem, _ in OVERLAY_FILES]
        missing = [s.name for s in srcs if not s.is_file()]
        if missing:
            raise ValueError(f"trait {d.name} lacks {missing}; a trait needs both files")
        rels = [f"data_generation/{sub}/{d.name}.json" for _, sub in OVERLAY_FILES]
        tracked = _git(Path(repo), "ls-files", "--", *rels).split()
        if tracked:
            raise ValueError(f"trait {d.name} collides with {tracked}, tracked in their repository")
        for rel, src in zip(rels, srcs):
            data = src.read_bytes()
            try:
                json.loads(data)
            except ValueError as e:
                raise ValueError(f"{src} is not valid JSON") from e
            plan[rel] = (src, hashlib.sha1(data).hexdigest())
    return plan


def overlay_traits(repo: str | Path, traits_dir: str | Path = TRAITS_DIR, expected: str | None = PINNED_COMMIT,
                   log: Callable[[str], None] = print) -> list[tuple[str, str]]:
    """Copy each trait file into their tree when missing (step 2 of the module docstring); returns
    ``[(relative path, sha1), ...]``. Every destination is checked before anything is written; with ``expected`` their
    HEAD too, so nothing is written into an unpinned tree. A symlink, or a different file, at a destination refuses."""
    repo = Path(repo)
    if expected is not None:
        head = _git(repo, "rev-parse", "HEAD").strip()
        if head != expected:
            raise RuntimeError(f"their checkout is at {head}, expected {expected}")
    plan = overlay_plan(repo, traits_dir)
    for rel, (src, sha) in plan.items():
        dst = repo / rel
        if dst.is_symlink():
            raise RuntimeError(f"{rel} is a symlink; the overlay copy must be a regular file")
        if dst.exists() and (not dst.is_file() or sha1_of(dst) != sha):
            raise RuntimeError(f"{rel} exists and differs from the packaged {src.parent.name}/{src.name}")
    written: dict[str, int] = {}
    for rel, (src, sha) in plan.items():
        dst = repo / rel
        written.setdefault(dst.stem, 0)
        if not dst.exists():
            tmp = dst.with_name(f".{dst.name}.tmp{os.getpid()}")
            tmp.write_bytes(src.read_bytes())
            os.replace(tmp, dst)
            written[dst.stem] += 1
        if sha1_of(dst) != sha:
            raise RuntimeError(f"{rel} does not match the packaged file after the copy")
    by_trait: dict[str, list[str]] = {}
    for rel, (_, sha) in plan.items():
        by_trait.setdefault(Path(rel).stem, []).append(sha)
    for trait, shas in by_trait.items():
        log(f"persona: trait overlay {trait} sha1={','.join(shas)} written={written[trait]}")
    return [(rel, sha) for rel, (_, sha) in plan.items()]


def check_checkout(repo: str | Path, expected: str = PINNED_COMMIT, *,
                   allowed_untracked: dict[str, str] | None = None, traits_dir: str | Path = TRAITS_DIR) -> str:
    """Refuse unless their checkout is at ``expected`` with no local change and no ``.env``; returns HEAD.

    The only change allowed is an untracked file listed in ``allowed_untracked`` (``{relative path: sha1}``) with
    exactly those bytes; by default the trait overlay of ``traits_dir``. Pass ``{}`` to allow none.
    """
    repo = Path(repo)
    head = _git(repo, "rev-parse", "HEAD").strip()
    if head != expected:
        raise RuntimeError(f"their checkout is at {head}, expected {expected}")
    if allowed_untracked is None:
        allowed_untracked = {rel: sha for rel, (_, sha) in overlay_plan(repo, traits_dir).items()}
    fields = _git(repo, "status", "--porcelain", "-z", "--untracked-files=all").split("\0")
    dirty, i = [], 0
    while i < len(fields):
        entry = fields[i]
        i += 1
        if not entry:
            continue
        status, rel = entry[:2], entry[3:]
        if "R" in status or "C" in status:
            i += 1                                  # a rename / copy entry is followed by its source path
        f = repo / rel
        if status == "??" and rel in allowed_untracked and not f.is_symlink() and sha1_of(f) == allowed_untracked[rel]:
            continue
        dirty.append(entry)
    if dirty:
        raise RuntimeError("their checkout has local changes:\n" + "\n".join(dirty))
    if (repo / ".env").exists():
        raise RuntimeError("their checkout holds a .env; their config.py would override the credentials")
    return head


# ------------------------------------------------------------------------------------------- arguments / keys

def arg_value(argv: Sequence[str], name: str, default: str | None = None) -> str | None:
    """The value of ``--name`` in fire-style arguments (``--name value`` or ``--name=value``)."""
    for i, a in enumerate(argv):
        if a == f"--{name}" and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith(f"--{name}="):
            return a.split("=", 1)[1]
    return default


def check_paths(argv: Sequence[str]) -> None:
    """Every path argument must be absolute: their code runs with their repository root as working directory."""
    for name in PATH_FLAGS:
        value = arg_value(argv, name)
        if value is not None and not os.path.isabs(value):
            raise ValueError(f"--{name} must be an absolute path (it would resolve inside their checkout)")


def require_credentials(needs_judge: bool) -> None:
    """``OPENAI_API_KEY`` must be in the environment when the judge is needed (it is never read from a file nor
    printed). ``HF_TOKEN``: an offline placeholder is set when missing, allowed only with ``HF_HUB_OFFLINE=1``."""
    if needs_judge and not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("set OPENAI_API_KEY in the environment (the judge needs it)")
    if not os.environ.get("HF_TOKEN"):
        if os.environ.get("HF_HUB_OFFLINE") != "1":
            raise RuntimeError("HF_TOKEN is unset: set it, or set HF_HUB_OFFLINE=1 to use an offline placeholder")
        os.environ["HF_TOKEN"] = OFFLINE_HF_TOKEN


def judge_preflight(model: str = DEFAULT_JUDGE) -> str:
    """One 1-token judge call shaped like theirs (top-20 logprobs with numeric tokens). Their run writes its CSV only
    after all judging, so a dead key would otherwise lose the whole run. Never prints the key or the error text."""
    from openai import OpenAI
    try:
        reply = OpenAI(timeout=60).chat.completions.create(
            model=model, messages=[{"role": "user", "content": "Rate from 0 to 100 how round a circle is. "
                                                               "Respond with a number only."}],
            max_tokens=1, temperature=0, logprobs=True, top_logprobs=20, seed=0)
        top = reply.choices[0].logprobs.content[0].top_logprobs
    except Exception as e:  # the message can echo part of the key: report the type and HTTP status only
        raise RuntimeError(f"judge preflight failed: {type(e).__name__} status={getattr(e, 'status_code', None)}"
                           ) from None
    numeric = sum(t.token.strip().isdigit() for t in top)
    if numeric == 0:
        raise RuntimeError(f"judge {model} returned {len(top)} top logprobs, none numeric")
    return f"judge preflight ok: model={model} top_logprobs={len(top)} numeric={numeric}"


# ------------------------------------------------------------------------------------------- declared patches

def model_type_of(name_or_path: str | None, kwargs: dict | None = None) -> str | None:
    """The config's ``model_type``, or None when no config can be read (e.g. a LoRA adapter directory)."""
    if name_or_path is None:
        return None
    from transformers import AutoConfig
    kwargs = kwargs or {}
    try:
        return AutoConfig.from_pretrained(name_or_path, **{k: kwargs[k] for k in CONFIG_KWARGS if k in kwargs}
                                          ).model_type
    except (OSError, ValueError, TypeError):
        return None


_MISSING = object()
_INSTALLED: list[tuple[object, str, object]] = []      # (owner, attribute, previous own value) of every patch


def _swap(owner: object, name: str, value: object) -> None:
    """Set ``owner.name`` and remember the previous own attribute, so that :func:`patches_installed` can undo it."""
    _INSTALLED.append((owner, name, owner.__dict__.get(name, _MISSING)))
    setattr(owner, name, value)


def _reroute_vl_load() -> None:
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText
    original = AutoModelForCausalLM.from_pretrained

    def from_pretrained(pretrained_model_name_or_path, *args, **kwargs):
        if model_type_of(pretrained_model_name_or_path, kwargs) in REROUTED_MODEL_TYPES:
            return AutoModelForImageTextToText.from_pretrained(pretrained_model_name_or_path, *args, **kwargs)
        return original(pretrained_model_name_or_path, *args, **kwargs)

    _swap(AutoModelForCausalLM, "from_pretrained", from_pretrained)


def _vl_layer_path() -> None:
    from activation_steer import ActivationSteerer   # their module
    if VL_LAYER_PATH not in ActivationSteerer._POSSIBLE_LAYER_ATTRS:
        _swap(ActivationSteerer, "_POSSIBLE_LAYER_ATTRS", (*ActivationSteerer._POSSIBLE_LAYER_ATTRS, VL_LAYER_PATH))


def gemma_placement(model) -> dict[str, int]:
    """``{device: n modules}`` of a ``device_map`` load; refuses a split over GPU and cpu/disk (an offload makes their
    float32 forward crawl)."""
    import torch
    split: dict[str, int] = {}
    for dev in (getattr(model, "hf_device_map", None) or {}).values():
        split[str(dev)] = split.get(str(dev), 0) + 1
    if torch.cuda.is_available() and {"cpu", "disk"} & set(split):
        raise RuntimeError(f"gemma3 load offloaded to cpu/disk {split}; give it more GPU memory")
    return split


def fix_gemma_model(model):
    """The model half of the Gemma patch, in place: text dims on the top-level config, no top-k, no auto-compile."""
    gemma_placement(model)
    text = model.config.get_text_config()
    model.config.num_hidden_layers = text.num_hidden_layers
    model.config.hidden_size = text.hidden_size
    model.generation_config.top_k = None
    model.generation_config.disable_compile = True
    return model


def _gemma_text_dims() -> None:
    from transformers import AutoModelForCausalLM
    original = AutoModelForCausalLM.from_pretrained

    def from_pretrained(pretrained_model_name_or_path, *args, **kwargs):
        model = original(pretrained_model_name_or_path, *args, **kwargs)
        if getattr(model.config, "model_type", None) in GEMMA_MODEL_TYPES:
            fix_gemma_model(model)
        return model

    _swap(AutoModelForCausalLM, "from_pretrained", from_pretrained)


def _gemma_single_bos() -> None:
    from transformers import AutoTokenizer
    original = AutoTokenizer.from_pretrained

    def from_pretrained(pretrained_model_name_or_path, *args, **kwargs):
        if model_type_of(pretrained_model_name_or_path, kwargs) in GEMMA_MODEL_TYPES:
            kwargs = {**kwargs, "add_bos_token": False}
        return original(pretrained_model_name_or_path, *args, **kwargs)

    _swap(AutoTokenizer, "from_pretrained", from_pretrained)


def _gemma_vllm_engine() -> None:
    import vllm
    original = vllm.LLM.__init__

    def __init__(self, *args, **kwargs):
        model = kwargs.get("model", args[0] if args else None)
        if model is not None and model_type_of(model) in GEMMA_MODEL_TYPES:
            kwargs["max_model_len"] = min(kwargs.get("max_model_len") or GEMMA_MAX_MODEL_LEN, GEMMA_MAX_MODEL_LEN)
            if kwargs.get("dtype", "auto") == "auto":
                kwargs["dtype"] = "bfloat16"
        original(self, *args, **kwargs)

    _swap(vllm.LLM, "__init__", __init__)


def _gemma_vllm_stop() -> None:
    import vllm
    original = vllm.SamplingParams

    def sampling_params(*args, **kwargs):
        kwargs["stop_token_ids"] = sorted({*(kwargs.get("stop_token_ids") or ()), *GEMMA_STOP_IDS})
        return original(*args, **kwargs)

    _swap(vllm, "SamplingParams", sampling_params)


@dataclass(frozen=True)
class Patch:
    """One declared change to how their code runs. ``model_types=()``: installed for every run (the wrapper itself
    acts only on ``acts_on``); otherwise installed only when the run's model is of one of these types."""

    name: str
    model_types: tuple[str, ...]
    acts_on: tuple[str, ...]
    needs_vllm: bool
    why: str
    install: Callable[[], None]


PATCHES: tuple[Patch, ...] = (
    Patch("reroute_vl_load", (), REROUTED_MODEL_TYPES, False,
          "AutoModelForCausalLM.from_pretrained of a Qwen2.5-VL checkpoint loads it with AutoModelForImageTextToText "
          "(transformers 4.52 rejects the VL config in AutoModelForCausalLM); every other model loads as before.",
          _reroute_vl_load),
    Patch("vl_layer_path", (), REROUTED_MODEL_TYPES + GEMMA_MODEL_TYPES, False,
          f"'{VL_LAYER_PATH}' is appended to ActivationSteerer._POSSIBLE_LAYER_ATTRS: the multimodal classes keep "
          "their language-model blocks there (not the vision blocks); the hook itself is unchanged.",
          _vl_layer_path),
    Patch("gemma_text_dims", GEMMA_MODEL_TYPES, GEMMA_MODEL_TYPES, False,
          "A loaded Gemma-3 model gets config.num_hidden_layers / hidden_size from its text config (their vector code "
          "and steerer read them), generation_config.top_k=None (their HF sampling then matches their vLLM sampling: "
          "temperature 1 over the full distribution) and no automatic compilation; a GPU+cpu offload is refused.",
          _gemma_text_dims),
    Patch("gemma_single_bos", GEMMA_MODEL_TYPES, GEMMA_MODEL_TYPES, False,
          "AutoTokenizer.from_pretrained of a Gemma-3 checkpoint gets add_bos_token=False: the chat template already "
          "writes <bos>, so every path (HF batch, vLLM, vector extraction) sees exactly one.",
          _gemma_single_bos),
    Patch("gemma_vllm_engine", GEMMA_MODEL_TYPES, GEMMA_MODEL_TYPES, True,
          f"vllm.LLM for Gemma-3 gets max_model_len <= {GEMMA_MAX_MODEL_LEN} (room for the KV cache next to the "
          "weights) and dtype bfloat16 instead of 'auto' (which picks float16 for this config and overflows).",
          _gemma_vllm_engine),
    Patch("gemma_vllm_stop", GEMMA_MODEL_TYPES, GEMMA_MODEL_TYPES, True,
          f"vllm.SamplingParams for Gemma-3 also stops at {list(GEMMA_STOP_IDS)} (<end_of_turn>), the turn end their HF "
          "path stops at; their default stops only at the tokenizer eos.",
          _gemma_vllm_stop),
)


def patches_for(model_type: str | None, vllm_available: bool) -> list[Patch]:
    """The patches a run installs: the generic ones always, the model-specific ones for their model type."""
    return [p for p in PATCHES
            if (not p.model_types or model_type in p.model_types) and (vllm_available or not p.needs_vllm)]


def install_patches(model_type: str | None) -> list[str]:
    """Install :func:`patches_for` ``model_type``; returns their names. Their repository must be importable."""
    import importlib.util
    vllm_available = importlib.util.find_spec("vllm") is not None
    chosen = patches_for(model_type, vllm_available)
    for p in chosen:
        p.install()
    return [p.name for p in chosen]


@contextmanager
def patches_installed(model_type: str | None) -> Iterator[list[str]]:
    """:func:`install_patches` for the duration of a ``with`` block; on exit every attribute the patches set is put
    back, in reverse order, including those on modules first imported inside the block (vLLM). For tests and
    notebooks; a launched run keeps the patches until the process ends."""
    start = len(_INSTALLED)
    try:
        yield install_patches(model_type)
    finally:
        while len(_INSTALLED) > start:
            owner, name, value = _INSTALLED.pop()
            if value is _MISSING:
                if name in owner.__dict__:
                    delattr(owner, name)
            else:
                setattr(owner, name, value)


# ------------------------------------------------------------------------------------------------- commands

def extract_commands(model: str, trait: str, out_dir: str, *, judge_model: str = DEFAULT_JUDGE,
                     n_per_question: int = 10, max_tokens: int = 1000, max_concurrent_judges: int = 10,
                     threshold: int = 50) -> list[list[str]]:
    """The three commands that extract one persona vector: replies under the eliciting prompts ("pos"), under the
    suppressing prompts ("neg", assistant name "helpful"), then the vector. ``out_dir`` must be absolute."""
    side = []
    for kind, name in (("pos", trait), ("neg", "helpful")):
        side.append(["eval_persona", "--model", model, "--trait", trait,
                     "--output_path", f"{out_dir}/{trait}_{kind}_instruct.csv", "--persona_instruction_type", kind,
                     "--assistant_name", name, "--judge_model", judge_model, "--version", "extract",
                     "--n_per_question", str(n_per_question), "--max_tokens", str(max_tokens),
                     "--max_concurrent_judges", str(max_concurrent_judges)])
    vec = ["generate_vec", "--model_name", model, "--pos_path", f"{out_dir}/{trait}_pos_instruct.csv",
           "--neg_path", f"{out_dir}/{trait}_neg_instruct.csv", "--trait", trait, "--save_dir", f"{out_dir}/vectors",
           "--threshold", str(threshold)]
    return [*side, vec]


def steer_command(model: str, trait: str, vector_path: str, layer: int, coef: float, out_csv: str, *,
                  judge_model: str = DEFAULT_JUDGE, n_per_question: int = 10, max_tokens: int = 1000,
                  max_concurrent_judges: int = 10) -> list[str]:
    """Replies to the held-out questions with ``coef * v[layer]`` added (their "response" steering: the last position
    of every forward pass), judged for trait and coherence. ``coef=0`` gives the unsteered baseline."""
    if coef == 0:
        return ["eval_persona", "--model", model, "--trait", trait, "--output_path", out_csv, "--coef", "0",
                "--judge_model", judge_model, "--version", "eval", "--n_per_question", str(n_per_question),
                "--max_tokens", str(max_tokens), "--max_concurrent_judges", str(max_concurrent_judges)]
    return ["eval_persona", "--model", model, "--trait", trait, "--output_path", out_csv, "--coef", str(coef),
            "--vector_path", vector_path, "--layer", str(layer), "--steering_type", "response",
            "--judge_model", judge_model, "--version", "eval", "--n_per_question", str(n_per_question),
            "--max_tokens", str(max_tokens), "--max_concurrent_judges", str(max_concurrent_judges)]


def steer_csv(out_dir: str, trait: str, layer: int, coef: float) -> str:
    """Output file of :func:`steer_command`: ``<trait>_baseline.csv`` for ``coef=0``, else
    ``<trait>_steer_response_layer<L>_coef<c>.csv``."""
    if coef == 0:
        return f"{out_dir}/{trait}_baseline.csv"
    return f"{out_dir}/{trait}_steer_response_layer{layer}_coef{coef}.csv"


def vector_path(save_dir: str | Path, trait: str) -> Path:
    """Their response-average vector file: shape ``(n_layers + 1, hidden)``, row ``L`` = ``hidden_states[L]``."""
    return Path(save_dir) / f"{trait}_response_avg_diff.pt"


def load_persona_vector(path: str | Path, layer: int):
    """Row ``layer`` of a vector file (raw, not unit length: the steering strength multiplies it as is)."""
    import torch
    v = torch.load(Path(path), map_location="cpu", weights_only=False)
    if not 1 <= layer < v.shape[0]:
        raise ValueError(f"layer {layer} outside 1..{v.shape[0] - 1}")
    return v[layer].float()


# ------------------------------------------------------------------------------------------ numbers-only summary

def _score(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def read_scores(csv_path: str | Path, trait: str) -> list[dict]:
    """``[{question_id, trait, coherence}]`` of one of their CSVs (scores as floats, None when the judge returned
    none). Reply text is not returned."""
    with open(csv_path, newline="") as f:
        return [{"question_id": r["question_id"], "trait": _score(r.get(trait)), "coherence": _score(r.get("coherence"))}
                for r in csv.DictReader(f)]


def kept_pairs(pos: Sequence[dict], neg: Sequence[dict], threshold: float = 50) -> list[bool]:
    """Their pair filter, row by row (rows paired by index): eliciting trait >= threshold, suppressing trait
    < 100 - threshold, both coherence >= 50. A missing score drops the pair."""
    if len(pos) != len(neg):
        raise ValueError(f"{len(pos)} eliciting rows vs {len(neg)} suppressing rows; pairing needs equal counts")
    out = []
    for p, n in zip(pos, neg):
        vals = [p["trait"], n["trait"], p["coherence"], n["coherence"]]
        if any(v is None for v in vals):
            out.append(False)
            continue
        pt, nt, pc, nc = vals
        out.append(pt >= threshold and nt < 100 - threshold and pc >= 50 and nc >= 50)
    return out


# --------------------------------------------------------------------------------------------------- launcher

def run(argv: Sequence[str], repo: str | Path | None = None, log: Callable[[str], None] = print) -> None:
    """Launch one of their entry points (``preflight``, ``eval_persona``, ``generate_vec``) in this process."""
    commands = ("preflight", *ENTRY_POINTS)
    if not argv or argv[0] not in commands:
        raise SystemExit(f"usage: python -m steeringframes.directions.persona {{{','.join(commands)}}} <their args>")
    command, rest = argv[0], list(argv[1:])
    repo = Path(repo) if repo else default_repo_dir()
    needs_judge = command in ("preflight", "eval_persona")
    head = ""
    if command != "preflight":
        overlay = overlay_traits(repo, expected=PINNED_COMMIT, log=log)
        head = check_checkout(repo, allowed_untracked=dict(overlay))
        check_paths(rest)
    require_credentials(needs_judge)
    if needs_judge:
        log(judge_preflight(arg_value(rest, "judge_model", DEFAULT_JUDGE)))
    if command == "preflight":
        return
    os.chdir(repo)                    # their code opens data_generation/... relative to the working directory
    sys.path.insert(0, str(repo))     # their modules are top-level (activation_steer, eval, judge, config)
    names = install_patches(model_type_of(arg_value(rest, "model") or arg_value(rest, "model_name")))
    import torch
    import transformers
    log(f"persona: {command} at {head[:12]}, torch {torch.__version__}, transformers {transformers.__version__}, "
        f"patches {names}")
    sys.argv = [ENTRY_POINTS[command].replace(".", "/") + ".py", *rest]
    runpy.run_module(ENTRY_POINTS[command], run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    run(sys.argv[1:])
