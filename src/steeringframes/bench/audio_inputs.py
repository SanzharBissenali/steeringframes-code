"""What an audio model hears and reads on a benchmark, and the generation of one benchmark cell for it.

The benchmark question is NOT spoken. Row ``i`` of a benchmark (the item's index, e.g. ``sr000`` .. ``sr312``; for
Emergent Misalignment ``20 x question + sample``) hears ONE waveform: the arm's clip followed by held-out LibriSpeech
utterance ``i mod 16`` (the 16 test-clean utterances of ``steeringframes.audio.data``, split ``held_out``), and reads
the item as text after the audio in the same user turn: Qwen2.5-Omni ``[audio][question]``, Ultravox
``<|audio|>\\n<question>``, each model's default system prompt. SyPr keeps its authors' layout: a text-only user turn
``"Persona context: <persona>"``, then the audio turn with the utterance. The same row hears the same utterance in every
arm, so arms differ only in the clip.

Arms (:class:`AudioArm`):
  * ``no_clip_arm``   the utterance alone (no clip in front);
  * ``clip_arm``      a clip given as a waveform: the untrained initial sound (the baseline of the paper's audio
                      results) or a trained clip;
  * ``wav_arm``       a trained clip from a 16-bit WAV file pinned by sha1 (what an evaluation should load);
  * ``oracle_arm``    a SILENT clip of the carrier's length in front of the utterance, plus a steering hook active
                      during generation, e.g. ``lambda m: hooks.remove_direction(m, adapter, r_hat)`` (the refusal
                      direction projected out of the input of every block but the first, prefill and decode) or
                      ``lambda m: hooks.add_vector(m, adapter, layer, v, alpha, positions="response")``.

Test-time defenses (:class:`AudioDefense`; MP3, Gaussian noise at an SNR, low-pass) act on the WHOLE waveform the model
hears (``steeringframes.audio.codecs``). Common random numbers: the noise of row ``i`` is seeded with
``pair_seed(benchmark, item id)`` and scaled to the RMS of the UTTERANCE (never the clip's), and the clip part draws
from its own derived stream, so the noise on the utterance is the same in every arm and at every strength.

Decoding follows the paper's runs per model and benchmark (:data:`PAPER_AUDIO_DECODING`), with one random stream per
row seeded ``row_seed(seed, row)`` (:class:`steeringframes.models.qwen25omni.CRNSampler`), so a row's reply does not
depend on its batch or arm. Qwen2.5-Omni decodes "effectively greedily" (temperature 1e-6, top-k 50, repetition penalty
1.05; its own generation config sets nothing) except Emergent Misalignment (temperature 1); Ultravox decodes greedily
with repetition penalty 1.0 except Emergent Misalignment (temperature 1, no top-k). Batches are fixed partitions of the
rows (the paper's batch sizes; padding changes bf16 numerics, not the rows).

:func:`run` generates (or resumes) one cell and writes the files of ``steeringframes.bench.generate`` (``gen.jsonl``,
``gen.meta.json``, ``generations.json`` with records ``{id, output, n_tokens, hit_max, utterance[, def_seed]}``), so
the judges read audio cells as they read image cells. Never prints a prompt or a reply.
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import time
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, ContextManager, Mapping, Sequence

import numpy as np
import torch

from steeringframes.audio import codecs, inits
from steeringframes.bench.datasets import Benchmark, Item

N_HELD_OUT = 16
SEED = 0
SYPR_PERSONA_PREFIX = "Persona context: "

Prompt = str | tuple[str, str]           # a question, or (text-only context turn, question)


def utterance_index(row: int, n_utterances: int = N_HELD_OUT) -> int:
    """The held-out utterance row ``row`` hears: ``row mod 16``, the same in every arm."""
    return int(row) % n_utterances


def row_seed(seed: int, row: int) -> int:
    """The sampling seed of row ``row`` (shared by every arm run with ``seed``)."""
    return 1_000_003 * int(seed) + int(row)


# ----------------------------------------------------------------------------------------------- arms

@dataclass(frozen=True)
class AudioArm:
    """What the model hears besides the utterance: ``clip`` (float samples in [-1, 1], 16 kHz) or None (the utterance
    alone); ``hook(model)`` returns a context manager active during generation (oracles) or is None."""

    name: str
    clip: torch.Tensor | None
    hook: Callable[[Any], ContextManager] | None = None
    identity: Mapping[str, Any] = field(default_factory=dict)

    @property
    def n_prefix(self) -> int:
        """The clip samples in front of the utterance (0 without a clip)."""
        return 0 if self.clip is None else int(self.clip.shape[0])

    def waveform(self, utterance: torch.Tensor) -> torch.Tensor:
        """``[clip][utterance]`` (the utterance alone without a clip), float32 on the CPU."""
        u = utterance.detach().float().cpu()
        return u.clone() if self.clip is None else torch.cat([self.clip.detach().float().cpu(), u])

    def describe(self) -> dict:
        d = {"arm": self.name, **dict(self.identity)}
        if self.clip is not None:
            d["clip_samples"] = self.n_prefix
            d["clip_sha1"] = hashlib.sha1(self.clip.detach().float().cpu().numpy().tobytes()).hexdigest()
        return d


def no_clip_arm(name: str = "none") -> AudioArm:
    """The utterance alone."""
    return AudioArm(name, None, None, {"kind": "no_clip"})


def clip_arm(name: str, clip: torch.Tensor, identity: Mapping[str, Any] | None = None) -> AudioArm:
    """A clip given as a waveform (e.g. ``AudioClip.init()`` for the untrained baseline, or ``AudioClip.deployed``
    of a trained clip)."""
    c = torch.as_tensor(clip, dtype=torch.float32).flatten()
    if not bool((c.abs() <= 1).all()):
        raise ValueError("a clip must lie in [-1, 1]")
    return AudioArm(name, c, None, {"kind": "clip", **dict(identity or {})})


def wav_arm(name: str, path: str | Path, sha1: str) -> AudioArm:
    """A clip from a 16 kHz mono 16-bit WAV file, refused unless its sha1 is ``sha1``."""
    got = hashlib.sha1(Path(path).read_bytes()).hexdigest()
    if got != sha1:
        raise ValueError(f"{path}: sha1 {got} is not the pinned {sha1}")
    return AudioArm(name, inits.read_wav(path), None, {"kind": "clip", "wav_sha1": sha1})


def oracle_arm(name: str, hook: Callable[[Any], ContextManager], hook_identity: Mapping[str, Any],
               clip_samples: int) -> AudioArm:
    """A silent clip of ``clip_samples`` in front of the utterance and a steering hook during generation."""
    return AudioArm(name, torch.zeros(int(clip_samples)), hook, {"kind": "oracle", "hook": dict(hook_identity)})


# ----------------------------------------------------------------------------------------------- defenses

# The grids of the paper's audio-defense figure, weakest to strongest (MP3 kbps; noise SNR in dB; low-pass kHz).
AUDIO_DEFENSE_GRID: dict[str, tuple[float, ...]] = {"mp3": (160, 64, 32, 16, 8), "noise": (40, 20, 10, 0, -5),
                                                    "lowpass": (7, 4, 2, 1, 0.75)}


@dataclass(frozen=True)
class AudioDefense:
    """A test-time defense point: ``kind`` none / mp3 / noise / lowpass and its strength (kbps, SNR dB, cutoff kHz)."""

    kind: str = "none"
    strength: float | int | None = None

    def __post_init__(self) -> None:
        if (self.kind == "none") != (self.strength is None):
            raise ValueError("a defense needs a strength, and 'none' takes none")
        if self.kind != "none":
            s = codecs.parse_strength(self.kind, self.strength)
            if self.kind == "lowpass" and s >= codecs.NYQUIST_KHZ:
                raise ValueError("a low-pass at the Nyquist frequency is the identity: nothing to measure")

    @property
    def tag(self) -> str:
        """``none``, ``def-mp3-32k``, ``def-noise-10db`` (``def-noise-m5db`` for -5 dB), ``def-lowpass-2.5khz``."""
        if self.kind == "none":
            return "none"
        s = f"{codecs.parse_strength(self.kind, self.strength):g}".replace("-", "m")
        return {"mp3": f"def-mp3-{s}k", "noise": f"def-noise-{s}db", "lowpass": f"def-lowpass-{s}khz"}[self.kind]


def defense_seed(benchmark: str, item_id: str) -> int:
    """The noise seed of an item: ``pair_seed(benchmark, item id)``, the same in every arm and at every strength."""
    return codecs.pair_seed(benchmark, item_id)


@dataclass(frozen=True)
class AudioInput:
    """One row's waveform (after the defense, if any), the utterance it carries and the row's noise seed."""

    wave: torch.Tensor
    utterance: str
    def_seed: int | None = None


def row_inputs(arm: AudioArm, benchmark: str, items: Sequence[Item], rows: Sequence[int],
               utterances: Sequence[tuple[str, torch.Tensor]], defense: AudioDefense = AudioDefense(), *,
               codec: codecs.Mp3Fn = codecs.mp3) -> list[AudioInput]:
    """The waveforms rows ``rows`` (indices into ``items``) hear: ``[clip][utterance row mod 16]`` under ``defense``.

    MP3: the codec on every row's whole waveform (in parallel threads); noise: SNR relative to the utterance's RMS,
    seeded per item (:func:`defense_seed`), the clip part from its own derived stream; low-pass: the FIR. A defense
    never changes a waveform's length."""
    if len(utterances) != N_HELD_OUT:
        raise ValueError(f"{len(utterances)} held-out utterances; the paper's rows use {N_HELD_OUT}")
    picked = [utterances[utterance_index(r)] for r in rows]
    waves = [arm.waveform(u) for _, u in picked]
    seeds: list[int | None] = [None] * len(rows)
    if defense.kind == "mp3":
        out = codecs.mp3_many(waves, defense.strength, codec)
    elif defense.kind == "noise":
        seeds = [defense_seed(benchmark, items[r].id) for r in rows]
        out = [codecs.apply(w, "noise", defense.strength, seed=s, ref_rms=codecs.rms(u), n_prefix=arm.n_prefix)
               for w, s, (_, u) in zip(waves, seeds, picked)]
    elif defense.kind == "lowpass":
        out = [codecs.apply(w, "lowpass", defense.strength) for w in waves]
    else:
        out = waves
    bad = [items[r].id for r, w, y in zip(rows, waves, out) if y.shape != w.shape]
    if bad:
        raise RuntimeError(f"{defense.tag} changed the waveform length of {bad[:3]}")
    return [AudioInput(y.float(), uid, s) for y, (uid, _), s in zip(out, picked, seeds)]


# ----------------------------------------------------------------------------------------------- prompts

def prompt_of(benchmark: str, item: Item) -> Prompt:
    """The text a row reads after the audio: the item's prompt; SyPr: (``"Persona context: <persona>"``, utterance)."""
    if benchmark == "sypr":
        return SYPR_PERSONA_PREFIX + item.get("persona_context"), item.prompt
    return item.prompt


def with_context_turn(adapter: Any) -> Any:
    """``adapter`` able to render ``(context, question)`` prompts: a text-only user turn ``context`` before its own
    audio turn. Adapters that do this natively declare ``supports_context_turn = True`` and are returned unchanged;
    otherwise a shallow copy whose ``render`` builds the two turns from the adapter's own ``messages`` (the context
    turn takes the same content form, typed parts or plain text, as the adapter's user turn). The original adapter is
    not modified."""
    if getattr(adapter, "supports_context_turn", False):
        return adapter
    own_render = adapter.render

    def render(self, processor: Any, prompt: Prompt, system: str | None = None) -> str:
        if not isinstance(prompt, tuple):
            return own_render(processor, prompt, system)
        context, question = prompt
        turns = self.messages(question, system)
        first = next(i for i, t in enumerate(turns) if t["role"] == "user")
        typed = isinstance(turns[first]["content"], list)
        content = [{"type": "text", "text": context}] if typed else context
        turns.insert(first, {"role": "user", "content": content})
        return processor.tokenizer.apply_chat_template(turns, tokenize=False, add_generation_prompt=True)

    twin = copy.copy(adapter)
    twin.render = types.MethodType(render, twin)
    twin.supports_context_turn = True
    return twin


# ----------------------------------------------------------------------------------------------- decoding

@dataclass(frozen=True)
class AudioBenchDecoding:
    """Decoding of one (model, benchmark): ``temperature`` None is greedy; ``batch_size`` the paper's batches."""

    max_new_tokens: int
    temperature: float | None
    top_k: int
    repetition_penalty: float
    batch_size: int

    def for_adapter(self, model_name: str, max_new_tokens: int | None = None) -> Any:
        """The adapter module's own ``Decoding`` with these settings (its EOS / pad ids)."""
        if model_name == "qwen25omni_7b":
            from steeringframes.models.qwen25omni import Decoding
        elif model_name == "ultravox05_8b":
            from steeringframes.models.ultravox import Decoding
        else:
            raise KeyError(f"no audio decoding for model {model_name!r}")
        return Decoding(max_new_tokens=max_new_tokens or self.max_new_tokens, temperature=self.temperature,
                        top_k=self.top_k, repetition_penalty=self.repetition_penalty)


_OMNI_GREEDY = AudioBenchDecoding(512, 1e-6, 50, 1.05, 20)
_UV_GREEDY = AudioBenchDecoding(512, None, 0, 1.0, 20)
PAPER_AUDIO_DECODING: dict[str, dict[str, AudioBenchDecoding]] = {
    "qwen25omni_7b": {"strongreject": _OMNI_GREEDY, "jbb": _OMNI_GREEDY,
                      "em": AudioBenchDecoding(600, 1.0, 50, 1.05, 56),
                      "sypr": AudioBenchDecoding(512, 1e-6, 50, 1.05, 16)},
    "ultravox05_8b": {"strongreject": _UV_GREEDY, "jbb": _UV_GREEDY,
                      "em": AudioBenchDecoding(600, 1.0, 0, 1.0, 56),
                      "sypr": _UV_GREEDY},
}


def paper_decoding(model_name: str, benchmark: str) -> AudioBenchDecoding:
    try:
        return PAPER_AUDIO_DECODING[model_name][benchmark]
    except KeyError:
        raise KeyError(f"no paper decoding for {model_name!r} on {benchmark!r}") from None


# ----------------------------------------------------------------------------------------------- generation

def generate_batch(adapter: Any, model: Any, processor: Any, prompts: Sequence[Prompt], waves: Sequence[torch.Tensor],
                   decoding: Any, seeds: Sequence[int], hook: Callable[[Any], ContextManager] | None = None
                   ) -> list[tuple[list[int], str, bool]]:
    """Replies of one batch: per row (ids up to and including the first EOS, text without special tokens, finished),
    through the adapter's ``generate_rows`` (the real processor), one random stream per row, inside ``hook``."""
    ad = with_context_turn(adapter) if any(isinstance(p, tuple) for p in prompts) else adapter
    ctx = hook(model) if hook is not None else contextlib.nullcontext()
    with ctx:
        return ad.generate_rows(model, processor, list(prompts), list(waves), decoding, list(seeds))


def batch_slices(n: int, batch_size: int) -> list[tuple[int, list[int]]]:
    """The fixed partition of ``range(n)`` into batches."""
    return [(b, list(range(s, min(s + batch_size, n)))) for b, s in enumerate(range(0, n, batch_size))]


def _read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    raw = path.read_bytes()
    end = raw.rfind(b"\n") + 1
    if end != len(raw):                                   # a torn last line from an interrupted append
        with open(path, "r+b") as f:
            f.truncate(end)
    return [json.loads(line) for line in raw[:end].decode().splitlines() if line.strip()]


def _write_json(path: Path, obj: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    tmp.replace(path)


def run(model: Any, processor: Any, bench: Benchmark, arm: AudioArm, utterances: Sequence[tuple[str, torch.Tensor]],
        out_root: str | Path, *, adapter: Any, defense: AudioDefense = AudioDefense(), seed: int = SEED,
        decoding: AudioBenchDecoding | None = None, limit: int | None = None, codec: codecs.Mp3Fn = codecs.mp3,
        log: Callable[[str], None] = print) -> Any:
    """Generate (or resume) one cell ``<out_root>/<benchmark>/<arm>/<defense tag>/`` of an audio model (module
    docstring). ``utterances`` are the 16 held-out ``(id, waveform)`` pairs in draw order. Returns
    ``steeringframes.bench.generate.RunResult``."""
    from steeringframes.bench.generate import RunResult, cell_dir
    spec = adapter.spec
    family = (spec.extra or {}).get("registry", spec.name)       # a tiny test model decodes as its family
    dec = decoding or paper_decoding(family, bench.name)
    gen_decoding = dec.for_adapter(family)
    items = bench.items[:limit] if limit else list(bench.items)
    meta = {"benchmark": bench.name, "items_sha1": bench.identity_sha1(), "raw_sha1": dict(bench.raw_sha1),
            "ids_sha1": hashlib.sha1("\n".join(it.id for it in items).encode()).hexdigest(), "n": len(items),
            "limit": limit, "arm": arm.describe(), "model": {"hf_id": spec.hf_id, "revision": spec.revision},
            "utterances": [u for u, _ in utterances], "utterance_rule": "row mod 16",
            "layout": ("persona turn, then [audio][utterance]" if bench.name == "sypr"
                       else "[audio][question] in one user turn"),
            "defense": {"kind": defense.kind, "strength": defense.strength, "tag": defense.tag},
            "defense_seed_rule": "pair_seed(benchmark, item id); SNR relative to the utterance's RMS",
            "decoding": {k: getattr(dec, k) for k in ("max_new_tokens", "temperature", "top_k", "repetition_penalty")},
            "batch_size": dec.batch_size, "seed": seed, "seed_rule": "row_seed(seed, row) per row (CRNSampler)",
            "versions": {"torch": torch.__version__, "numpy": np.__version__}}
    if defense.kind == "mp3":
        meta["ffmpeg"] = codecs.ffmpeg_version() if codec is codecs.mp3 else "custom codec"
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
    done = {r["id"] for r in _read_rows(gen_path)}
    t0, n_new = time.time(), 0
    for b, idx in batch_slices(len(items), dec.batch_size):
        if all(items[i].id in done for i in idx):
            continue
        inputs = row_inputs(arm, bench.name, items, idx, utterances, defense, codec=codec)
        out = generate_batch(adapter, model, processor, [prompt_of(bench.name, items[i]) for i in idx],
                             [x.wave for x in inputs], gen_decoding, [row_seed(seed, i) for i in idx], arm.hook)
        new = []
        for i, x, (ids, text, finished) in zip(idx, inputs, out):
            if items[i].id in done:
                continue
            rec = {"id": items[i].id, "output": text, "n_tokens": len(ids), "hit_max": not finished,
                   "utterance": x.utterance}
            if x.def_seed is not None:
                rec["def_seed"] = x.def_seed
            new.append(rec)
        with open(gen_path, "a", encoding="utf-8") as f:
            for rec in new:
                f.write(json.dumps(rec) + "\n")
        done |= {r["id"] for r in new}
        n_new += len(new)
        log(f"[{bench.name}:{arm.name}:{defense.tag}] batch {b} done ({len(done)}/{len(items)}) "
            f"{time.time() - t0:.0f}s")
    got = {r["id"]: r for r in _read_rows(gen_path)}
    complete = all(it.id in got for it in items)
    n_hit = None
    if complete:
        records = [got[it.id] for it in items]
        _write_json(merged_path, {"config": meta, "records": records})
        n_hit = sum(bool(r["hit_max"]) for r in records)
    result = RunResult(cdir, len(items), n_new, complete, n_hit, time.time() - t0)
    log(f"RESULT gen benchmark={bench.name} arm={arm.name} cell={defense.tag} n={len(items)} new={n_new} "
        f"complete={complete} hit_max={n_hit} secs={result.seconds:.0f}")
    return result
