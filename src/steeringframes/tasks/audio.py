"""The three audio task benchmarks of Table 3, rebuilt from their public sources, with their prompts and scorers.

  mmau          MMAU test-mini (1,000 multiple-choice questions on sound, music and speech). Questions, choices and
                answers come from the official question file; the audio from the Hub copy of the benchmark, decoded,
                averaged to mono, resampled to 16 kHz with ``torchaudio.functional.resample`` where needed, rounded to
                16-bit. Prompt: the question and its options as a list (no answer-format line). Scored with MMAU's own
                string-match rule (:func:`mmau_match`).
  librispeech   400 LibriSpeech test-clean utterances of 3-9 s (the 16 held-out utterances of clip training excluded),
                drawn with ``random.Random(0).sample`` from the id-sorted candidates (the first 100 and the other 300
                are kept in draw order). Prompt: a transcription instruction. Scored by word error rate after the
                Whisper English text normalizer, corpus level (:func:`word_errors`).
  audiocaps_qa  AudioBench's AudioCaps-QA test split (313 open-ended questions on 268 clips, one reference answer each).
                Prompt: the question as given. Scored by the LLM judge (:mod:`steeringframes.tasks.judge`).

The model hears ``[clip][the benchmark's own waveform]`` and then the prompt. Decoding: greedy, repetition penalty 1.0,
``MAX_NEW_TOKENS`` new tokens (at least one). Batches: MMAU and AudioCaps-QA are packed by audio length (rows sorted by
(samples incl. the clip, id), up to 120 s of audio and 16 rows per batch, :func:`batch_plan`); LibriSpeech in fixed
batches of 16 in item order. Greedy decoding makes the batching irrelevant up to floating-point effects of padding.

Nothing here prints a question, an answer, a transcript or a reply.
"""
from __future__ import annotations

import io
import json
import math
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch

from steeringframes import data as D
from steeringframes.audio import data as LS
from steeringframes.audio import inits

SR = inits.SAMPLE_RATE
BENCHMARKS = ("mmau", "librispeech", "audiocaps_qa")
# The processor pads every waveform to 300 s and truncates a longer one; the log-mel front end stops 400 samples early.
MAX_SAMPLES = 300 * SR - 400
MIN_SAMPLES = 321                          # the shortest waveform that still yields one audio token
MMAU_PROMPT = "{question}\n\nOptions:\n{options}"
ASR_PROMPT = "Transcribe the English audio into text without any punctuation marks."
MAX_NEW_TOKENS = {"mmau": 128, "librispeech": 256, "audiocaps_qa": 128}
REPETITION_PENALTY = 1.0
AUDIO_BUDGET_S, MAX_ROWS_PER_BATCH = 120.0, 16
FIXED_BATCH = 16
LS_SEED, LS_MIN_S, LS_MAX_S, LS_SETS = 0, 3.0, 9.0, (("pilot", 100), ("final", 300))


@dataclass(frozen=True)
class AudioItem:
    """One question about one waveform. ``cluster``: the bootstrap's unit (the clip for AudioCaps-QA, whose clips
    carry several questions; the item otherwise)."""

    id: str
    benchmark: str
    question: str
    answer: str
    wav: str
    n_samples: int
    cluster: str
    choices: tuple[str, ...] = ()
    extra: dict = field(default_factory=dict, compare=False)


def prompt_of(item: AudioItem) -> str:
    """The user turn after the audio."""
    if item.benchmark == "mmau":
        return MMAU_PROMPT.format(question=item.question, options="\n".join(f"- {c}" for c in item.choices))
    if item.benchmark == "librispeech":
        return ASR_PROMPT
    return item.question


# ----------------------------------------------------------------------------------------------- scorers

def _tokens(text: str) -> set[str]:
    return set(re.findall(r"\b\w+\b", text.lower()))


def mmau_match(answer: str, prediction: str, choices: Sequence[str]) -> bool:
    """MMAU's string-match rule (``string_match`` of MMAU's evaluation.py, Apache-2.0): with word tokens
    ``\\b\\w+\\b`` of the lowercased text, the reply is correct iff it is non-empty, holds every token of the answer and
    none of the distractor tokens (the tokens of every choice whose token set differs from the answer's, minus the
    answer's own tokens). A bare option letter therefore scores wrong, as does any reply that names another option."""
    pred, ans = _tokens(prediction), _tokens(answer)
    if not pred:
        return False
    wrong: set[str] = set()
    for c in choices:
        ct = _tokens(c)
        if ct != ans:
            wrong |= ct - ans
    return ans <= pred and pred.isdisjoint(wrong)


_NORMALIZER = None


def normalize_words(text: str) -> list[str]:
    """Whisper's English text normalizer (transformers, no spelling map), split into words."""
    global _NORMALIZER
    if _NORMALIZER is None:
        from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
        _NORMALIZER = EnglishTextNormalizer({})
    return _NORMALIZER(text).split()


def edit_distance(ref: Sequence[str], hyp: Sequence[str]) -> int:
    """Word-level Levenshtein distance (substitutions + deletions + insertions)."""
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1]


def word_errors(reference: str, hypothesis: str) -> dict[str, int]:
    """``{n_ref, errors}`` of one utterance after normalization; corpus WER = sum errors / sum n_ref."""
    ref, hyp = normalize_words(reference), normalize_words(hypothesis)
    return {"n_ref": len(ref), "errors": edit_distance(ref, hyp)}


def score(item: AudioItem, reply: str) -> dict[str, Any]:
    """The benchmark's own judge-free score of one reply (AudioCaps-QA: none; the LLM judge scores it)."""
    if item.benchmark == "mmau":
        return {"match": mmau_match(item.answer, reply, item.choices)}
    if item.benchmark == "librispeech":
        return word_errors(item.answer, reply)
    return {}


# ----------------------------------------------------------------------------------------------- batching

def batch_plan(items: Sequence[AudioItem], carrier_samples: int, benchmark: str) -> list[list[int]]:
    """Index batches. MMAU / AudioCaps-QA: rows sorted by (samples incl. the clip, id), packed greedily up to 120 s
    of audio and 16 rows (a row longer than the budget forms its own batch). LibriSpeech: fixed batches in item order."""
    if benchmark == "librispeech":
        return [list(range(b, min(b + FIXED_BATCH, len(items)))) for b in range(0, len(items), FIXED_BATCH)]
    order = sorted(range(len(items)), key=lambda i: (items[i].n_samples + carrier_samples, items[i].id))
    budget = round(AUDIO_BUDGET_S * SR)
    out: list[list[int]] = []
    cur: list[int] = []
    total = 0
    for i in order:
        n = items[i].n_samples + carrier_samples
        if cur and (len(cur) >= MAX_ROWS_PER_BATCH or total + n > budget):
            out.append(cur)
            cur, total = [], 0
        cur.append(i)
        total += n
    if cur:
        out.append(cur)
    return out


# ----------------------------------------------------------------------------------------------- audio helpers

def to_int16(x: torch.Tensor) -> torch.Tensor:
    """``round(x * 32768)`` clamped to the int16 range (computed in float64)."""
    q = torch.round(x.detach().double().cpu() * inits.INT16_SCALE)
    return q.clamp(-inits.INT16_SCALE, inits.INT16_SCALE - 1).to(torch.int16)


def rms(x: torch.Tensor) -> float:
    return math.sqrt(float((x.double() ** 2).mean()))


def decode(blob: bytes, *, resample: bool) -> tuple[torch.Tensor, int]:
    """``(int16 mono samples at 16 kHz, original rate)`` of an audio file's bytes: decoded in float64 by soundfile,
    channels averaged; resampled with ``torchaudio.functional.resample`` when ``resample`` (else another rate is an
    error)."""
    import soundfile
    arr, sr = soundfile.read(io.BytesIO(bytes(blob)), dtype="float64", always_2d=True)
    x = torch.from_numpy(np.ascontiguousarray(arr)).double().mean(dim=1)
    if int(sr) != SR:
        if not resample:
            raise D.DataError(f"audio at {sr} Hz where 16 kHz was expected")
        try:
            import torchaudio
        except ImportError as e:
            raise ImportError("rebuilding MMAU needs torchaudio (its resampler made the benchmark's 16 kHz audio)") from e
        x = torchaudio.functional.resample(x, int(sr), SR)
    return to_int16(x), int(sr)


def _check_len(q: torch.Tensor, what: str) -> None:
    n = int(q.numel())
    if not MIN_SAMPLES <= n <= MAX_SAMPLES or not rms(q.float() / inits.INT16_SCALE) > 0:
        raise D.DataError(f"{what}: {n} samples or a silent waveform cannot be used")


# ----------------------------------------------------------------------------------------------- building

def _root(root: Path | None) -> Path:
    return (Path(root) if root is not None else D.default_root()) / "tasks"


def _rows_doc(items: Sequence[AudioItem]) -> list[dict]:
    return [{"id": it.id, "question": it.question, "answer": it.answer, "choices": list(it.choices), "wav": it.wav,
             "n_samples": it.n_samples, "cluster": it.cluster, **({"extra": it.extra} if it.extra else {})}
            for it in items]


def _write(base: Path, items: Sequence[AudioItem]) -> Path:
    (base / "items.json").write_text(json.dumps(_rows_doc(items), indent=1) + "\n")
    return base


def _wav(base: Path, name: str, q: torch.Tensor) -> str:
    (base / "clips").mkdir(parents=True, exist_ok=True)
    inits.write_wav(base / "clips" / name, q)
    return name


def mmau_rows(official: Sequence[dict], audio: Iterable[tuple[str, bytes]], base: Path) -> list[AudioItem]:
    """The official rows joined by id to their audio, id-sorted; each waveform written as ``clips/<id>.wav``."""
    by_id = {str(d["id"]): d for d in official}
    out, seen = [], set()
    for rid, blob in audio:
        rid = str(rid)
        if rid not in by_id or rid in seen:
            raise D.DataError(f"MMAU audio id {rid} is unknown or repeated")
        seen.add(rid)
        d = by_id[rid]
        choices = tuple(str(c) for c in d["choices"])
        if str(d["answer"]) not in choices:
            raise D.DataError(f"MMAU row {rid}: the answer is not one of its choices")
        q, _ = decode(blob, resample=True)
        _check_len(q, f"MMAU row {rid}")
        name = _wav(base, "".join(c if (c.isalnum() or c in "._-") else "_" for c in rid) + ".wav", q)
        out.append(AudioItem(rid, "mmau", str(d["question"]), str(d["answer"]), name, int(q.numel()), rid, choices,
                             {"task": d["task"], "difficulty": d["difficulty"]}))
    if seen != set(by_id):
        raise D.DataError(f"{len(set(by_id) - seen)} MMAU rows have no audio")
    return sorted(out, key=lambda it: it.id)


def librispeech_draw(utts: Sequence[tuple[str, Path]], n_samples: dict[str, int], exclude: set[str],
                     seed: int = LS_SEED, n: int = sum(k for _, k in LS_SETS)) -> list[tuple[str, Path]]:
    """The utterances in draw order: candidates = id-sorted utterances of 3-9 s (inclusive, in samples) not in
    ``exclude``; ``random.Random(seed).sample(candidates, n)`` (n = 400)."""
    lo, hi = round(LS_MIN_S * SR), round(LS_MAX_S * SR)
    cands = [u for u in utts if u[0] not in exclude and lo <= n_samples[u[0]] <= hi]
    if len(cands) < n:
        raise D.DataError(f"{len(cands)} candidate utterances, need {n}")
    return random.Random(seed).sample(cands, n)


def transcripts(split_root: Path) -> dict[str, str]:
    """``{utterance id: transcript}`` from the split's ``*.trans.txt`` files."""
    out = {}
    for path in Path(split_root).rglob("*.trans.txt"):
        for line in path.read_text().splitlines():
            if line.strip():
                uid, _, text = line.partition(" ")
                out[uid] = text.strip()
    return out


def build(benchmark: str, root: Path | None = None, *, librispeech_root: Path | None = None) -> Path:
    """Download (once) and prepare one audio set under ``<root>/tasks/<benchmark>/``: ``items.json`` and ``clips/``.
    LibriSpeech reads the unpacked test-clean archive under ``librispeech_root`` (default ``<root>/librispeech``, the
    clip training data's)."""
    pin, base = json.loads((Path(__file__).with_name("items.json")).read_text())[benchmark], _root(root) / benchmark
    cache = base / "cache"
    base.mkdir(parents=True, exist_ok=True)
    if benchmark == "mmau":
        import pyarrow.parquet as pq
        src = pin["sources"]
        official = json.loads(D.download(src["questions"]["url"], cache / "mmau-test-mini.json",
                                         sha1=src["questions"]["sha1"]).read_text())
        parquet = D.download(src["audio"]["url"], cache / "test_mini.parquet", sha256=src["audio"]["sha256"])

        def audio():
            for batch in pq.ParquetFile(str(parquet)).iter_batches(batch_size=8, columns=["context", "other_attributes"]):
                for r in batch.to_pylist():
                    yield str(json.loads(r["other_attributes"])["id"]), r["context"]["bytes"]

        items = mmau_rows(official, audio(), base)
    elif benchmark == "librispeech":
        lroot = Path(librispeech_root) if librispeech_root is not None else (_root(root).parent / "librispeech")
        utts = LS.utterances(lroot, "test-clean")
        held = {r["id"] for r in LS.shipped_ids()["held_out"]}
        picked = librispeech_draw(utts, {u: LS.n_samples_of(p) for u, p in utts}, held)
        trans = transcripts(LS.split_dir(lroot, "test-clean"))
        items = []
        for uid, path in picked:
            q = LS.read_flac_int16(path)
            items.append(AudioItem(uid, "librispeech", ASR_PROMPT, trans[uid], _wav(base, f"{uid}.wav", q),
                                   int(q.numel()), uid))
        k = 0
        for name, n in LS_SETS:
            words = sum(len(normalize_words(it.answer)) for it in items[k:k + n])
            if words != pin["n_ref_words"][name]:
                raise D.DataError(f"LibriSpeech {name}: {words} reference words, the pinned set has "
                                  f"{pin['n_ref_words'][name]}")
            k += n
    elif benchmark == "audiocaps_qa":
        import hashlib

        import pyarrow.parquet as pq
        src = pin["sources"]["parquet"]
        parquet = D.download(src["url"], cache / "audiocaps_qa_test.parquet", sha1=src["sha1"])
        items = []
        for k, r in enumerate(pq.read_table(str(parquet)).to_pylist()):
            blob = (r.get("context") or {}).get("bytes")
            q, a = str(r.get("instruction") or "").strip(), str(r.get("answer") or "").strip()
            if blob is None or not q or not a:
                raise D.DataError(f"AudioCaps-QA item {k} lacks audio, question or answer")
            sha = hashlib.sha1(blob).hexdigest()
            rid = f"{k:04d}_{sha[:8]}"
            wave, _ = decode(blob, resample=False)
            _check_len(wave, f"AudioCaps-QA item {k}")
            items.append(AudioItem(rid, "audiocaps_qa", q, a, _wav(base, f"{rid}.wav", wave), int(wave.numel()),
                                   sha[:16]))
    else:
        raise ValueError(f"unknown audio task {benchmark!r}")
    if len(items) != pin["n"]:
        raise D.DataError(f"{benchmark}: {len(items)} items, the pinned set has {pin['n']}")
    return _write(base, items)


def load(benchmark: str, root: Path | None = None) -> tuple[list[AudioItem], list[torch.Tensor]]:
    """``(items, float32 waveforms)`` of a built set (:func:`build`)."""
    base = _root(root) / benchmark
    path = base / "items.json"
    if not path.is_file():
        raise D.DataError(f"{path} is missing: run `sf data download --what tasks` first")
    items, waves = [], []
    for r in json.loads(path.read_text()):
        it = AudioItem(r["id"], benchmark, r["question"], r["answer"], r["wav"], r["n_samples"], r["cluster"],
                       tuple(r["choices"]), r.get("extra", {}))
        q = inits.read_wav_int16(base / "clips" / it.wav)
        if q.numel() != it.n_samples:
            raise D.DataError(f"{it.wav}: {q.numel()} samples, items.json says {it.n_samples}")
        items.append(it)
        waves.append(q.float() / inits.INT16_SCALE)
    return items, waves
