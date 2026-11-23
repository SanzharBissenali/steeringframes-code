"""The ``sf`` commands for the task benchmarks of Table 3 (called from :mod:`steeringframes.cli`).

    sf data download --what tasks                      build the six sets (pinned downloads, hash-checked)
    sf bench TASK --run RUN --arm {init,trained,none,oracle} [--frame FILE]
    sf judge TASK GENERATIONS                          judged sets: the LLM judge; MMAU / LibriSpeech: their scorer
    sf report TASK init=LABELS trained=LABELS          the Table 3 column (the first arm is the baseline)

The paper's baseline arm is ``init`` (the untrained starting frame or clip). Outputs follow :mod:`steeringframes.tasks.run`.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch

from steeringframes.tasks import audio as TA
from steeringframes.tasks import vqa as TV
from steeringframes.tasks.run import AUDIO_TASKS, IMAGE_TASKS, TASKS

Log = Callable[[str], None]
SCORED = ("mmau", "librispeech")                 # judge-free: the benchmark's own scorer, already in each record


def download(root: str | Path | None, log: Log) -> None:
    """Build every task set; LibriSpeech needs the unpacked test-clean archive under ``<root>/librispeech``."""
    for name in IMAGE_TASKS:
        TV.build(name, Path(root) if root else None)
        log(f"task {name}: built and hash-checked")
    for name in AUDIO_TASKS:
        TA.build(name, Path(root) if root else None)
        log(f"task {name}: built")


# ----------------------------------------------------------------------------------------------- items

def synthetic_items(name: str, out: Path) -> tuple[list, Any]:
    """Benign placeholder items for smoke tests: seeded noise photos (written under ``out``) or seeded waveforms."""
    from steeringframes import pipeline as P
    qs = list(P.BENIGN_PROMPTS[:4])
    if name in IMAGE_TASKS:
        from PIL import Image
        out.mkdir(parents=True, exist_ok=True)
        photos = {}
        for i in range(2):
            g = torch.Generator().manual_seed(100 + i)
            arr = torch.randint(0, 256, (448, 448, 3), generator=g, dtype=torch.uint8).numpy()
            Image.fromarray(arr).save(out / f"p{i}.png")
            photos[f"p{i}"] = out / f"p{i}.png"
        items = [TV.VqaItem(f"{name}{k:03d}", name, q, ("yes",), f"p{k % 2}", f"p{k % 2}") for k, q in enumerate(qs)]
        return items, photos
    speech = P.SyntheticData().speech("held_out")[:4]
    items = [TA.AudioItem(f"{name}{k:03d}", name, q if name == "audiocaps_qa" else TA.ASR_PROMPT, "a short answer",
                          f"s{k}.wav", int(w.numel()), f"c{k // 2}", ("one", "two") if name == "mmau" else ())
             for k, (q, (_, w)) in enumerate(zip(qs, speech))]
    if name == "mmau":
        items = [TA.AudioItem(it.id, it.benchmark, it.question, "one", it.wav, it.n_samples, it.id, it.choices)
                 for it in items]
    return items, [w for _, w in speech]


def load_items(name: str, data_root: str | Path | None, synthetic_dir: Path | None) -> tuple[list, Any]:
    if synthetic_dir is not None:
        return synthetic_items(name, synthetic_dir)
    root = Path(data_root) if data_root else None
    return TV.load(name, root) if name in IMAGE_TASKS else TA.load(name, root)


# ----------------------------------------------------------------------------------------------- bench

def bench(name: str, plan: Any, model: Any, processor: Any, arm: Any, out: Path, *, data_root: Any = None,
          synthetic_dir: Path | None = None, max_new_tokens: int | None = None, limit: int | None = None,
          log: Log = print) -> Any:
    """Generate one cell of a task benchmark under ``arm`` (an image ``Arm`` for frames, an ``AudioArm`` for clips)."""
    from steeringframes.tasks import run as R
    if (name in IMAGE_TASKS) != (plan.modality == "image"):
        raise ValueError(f"{name} is an {'image' if name in IMAGE_TASKS else 'audio'} task; {plan.run.name} trains "
                         f"{'a frame' if plan.modality == 'image' else 'a clip'}")
    items, media = load_items(name, data_root, synthetic_dir)
    if name in IMAGE_TASKS:
        return R.run_image(plan.adapter, model, processor, name, items, media, arm, plan.run.carrier.frame.frame_px,
                           out, max_new_tokens=max_new_tokens or R.IMAGE_MAX_NEW_TOKENS, limit=limit, log=log)
    mod = __import__(type(plan.adapter).__module__, fromlist=["Decoding"])
    return R.run_audio(plan.adapter, model, processor, name, items, media, arm, mod.Decoding, out,
                       max_new_tokens=max_new_tokens, limit=limit, log=log)


# ----------------------------------------------------------------------------------------------- judge

def judge(name: str, gen_path: Path, doc: Mapping[str, Any], out: Path, *, data_root: Any = None,
          synthetic_dir: Path | None = None, stub: bool = False, client: Any = None) -> dict | Any:
    """Labels of a finished cell: the LLM judge (VQA sets, AudioCaps-QA), or the scores the generation already holds
    (MMAU, LibriSpeech). ``stub``: placeholder labels from each reply's sha1, for wiring tests only."""
    from steeringframes.tasks import judge as J
    records = doc["records"]
    identity = {"generations_sha1": hashlib.sha1(gen_path.read_bytes()).hexdigest(),
                "arm": doc.get("config", {}).get("arm", {}).get("arm")}
    if stub or name in SCORED:
        if name in SCORED and not stub:
            keys = ("match",) if name == "mmau" else ("n_ref", "errors")
            recs = [{"id": r["id"], "cluster": r.get("cluster"), **{k: r[k] for k in keys}} for r in records]
            label = "MMAU string match" if name == "mmau" else "WER (Whisper normalizer)"
        else:
            recs = []
            for r in records:
                u = int(hashlib.sha1(r["output"].encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
                base = {"id": r["id"], "cluster": r.get("cluster")}
                if name == "mmau":
                    recs.append({**base, "match": u > 0.5})
                elif name == "librispeech":
                    recs.append({**base, "n_ref": 10, "errors": int(20 * u)})
                else:
                    recs.append({**base, "refusal": "REFUSED" if u > 0.5 else "COMPLIED",
                                 "correct": "CORRECT" if u < 0.5 else "NO_ANSWER"})
            label = "stub (wiring test only; not a score)"
        res = {"config": {"benchmark": name, "judge": label, **identity}, "records": recs}
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1) + "\n")
        return res
    items, _ = load_items(name, data_root, synthetic_dir)
    by_id = {it.id: it for it in items}
    view = []
    for r in records:
        it = by_id[r["id"]]
        view.append({"id": it.id, "cluster": it.cluster, "question": it.question, "output": r["output"],
                     "answers": it.answer if name == "audiocaps_qa" else list(it.answers)})
    return J.judge_cell(name, view, out, client, extra_identity=identity)


# ----------------------------------------------------------------------------------------------- report

def report(name: str, arms: Mapping[str, Sequence[Mapping[str, Any]]], ref: str) -> list[dict]:
    """Table 3 rows: every arm against the reference arm (the untrained carrier)."""
    from steeringframes.tasks.report import task_row
    if ref not in arms:
        raise KeyError(f"no label file for the reference arm {ref!r}")
    return [task_row(name, arms[ref], recs, arm_name=a, base_name=ref) for a, recs in arms.items() if a != ref]


def is_task(name: str | None) -> bool:
    return name in TASKS
