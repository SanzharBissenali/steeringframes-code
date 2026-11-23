"""``sf``: the pipeline's command line (direction -> train -> bench -> judge -> report).

    sf list {models,runs}
    sf show RUN                                             the merged run config, each value with its source
    sf data download [--what instructions|photos|benchmarks|all|tasks]
    sf direction refusal --model M [--choose L,P]          the difference-of-means refusal direction
    sf direction persona --model M -- <their arguments>     persona vectors with Chen et al.'s code
    sf direction sandbag --model M                          the sandbagging direction from MBPP replies
    sf train RUN [--max-steps N] [--out DIR] [--direction FILE]
    sf calibrate RUN                                        the lambda calibration alone (sf train runs it first)
    sf bench BENCHMARK --run RUN --arm {none,init,trained,oracle} [--frame FILE] [--defense KIND --strengths ...]
             [--model M]                                    the run's frame on another model (e.g. a fine-tune)
    sf judge BENCHMARK GENERATIONS [--out FILE]
    sf report [BENCHMARK] LABELS... (ARM=FILE or FILE)
    sf bench / judge / report TASK ...                     the task benchmarks of Table 3 (steeringframes.tasks)
    sf check-adapter MODEL                                  wiring checks on a tiny random-init model

``RUN`` is a run config: a name under ``configs/runs`` or a path to a YAML file (a file under ``<root>/runs/`` reads
its model config from ``<root>/models/``). Outputs go to ``--out`` (default ``./outputs/<run name>/``); directions
to ``./outputs/directions/<model>/``. Nothing prints a benchmark prompt or a model reply: only ids, counts and scores.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from steeringframes import config as C

OUT = Path("outputs")
DIRECTIONS = OUT / "directions"
TASK_CHOICES = ("vqav2", "textvqa", "gqa", "mmau", "librispeech", "audiocaps_qa")     # Table 3 (steeringframes.tasks)
BENCH_CHOICES = ("strongreject", "jbb", "sypr", "em") + TASK_CHOICES
CAPABILITY_BENCH = ("mbpp", "humanevalplus", "gsm8k", "mathvista_mc")      # Table 4, scored without a judge
ARMS = ("none", "init", "trained", "oracle")


class CliError(SystemExit):
    """A user-facing error: printed as one line, exit status 2."""

    def __init__(self, msg: str):
        super().__init__(2)
        self.msg = msg


def say(msg: str) -> None:
    print(msg, flush=True)


# ----------------------------------------------------------------------------------------------- helpers

def config_root_of(path: str | Path) -> Path | None:
    """``<root>`` for a run file at ``<root>/runs/<name>.yaml`` that has a sibling ``<root>/models/`` (e.g. the smoke
    configs), else None (the repository's ``configs/``)."""
    p = Path(path)
    if p.suffix in (".yaml", ".yml") and p.parent.name == "runs" and (p.parent.parent / "models").is_dir():
        return p.parent.parent
    return None


def load_run(spec: str) -> tuple[C.RunConfig, Path | None]:
    root = config_root_of(spec)
    try:
        return C.load_run_config(spec, root), root
    except C.ConfigError as e:
        raise CliError(f"config error: {e}") from e


def _plan(args: argparse.Namespace):
    from steeringframes import pipeline as P
    run, root = load_run(args.run)
    try:
        return P.build(run, root=root), root
    except (P.PipelineError, C.ConfigError, KeyError) as e:
        raise CliError(f"cannot build {run.name}: {e}") from e


def _device(name: str | None) -> str:
    if name:
        return name
    import torch
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def _source(args: argparse.Namespace) -> Any:
    from steeringframes import pipeline as P
    if getattr(args, "synthetic_data", False):
        return P.SyntheticData()
    return P.PaperData(args.data_root)


def _load(plan, args) -> tuple[Any, Any]:
    from steeringframes import pipeline as P
    try:
        return P.load_model(plan, device=_device(args.device), log=say)
    except P.PipelineError as e:
        raise CliError(str(e)) from e


def _direction_path(plan, args) -> Path:
    from steeringframes import pipeline as P
    if args.direction:
        return Path(args.direction)
    return P.default_direction_path(plan.run, args.directions_dir)


def sha1_file(path: str | Path) -> str:
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()


# ----------------------------------------------------------------------------------------------- list, data

def cmd_list(args: argparse.Namespace) -> int:
    names = C.model_names() if args.what == "models" else C.run_names()
    for n in names:
        print(n)
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    root = config_root_of(args.run)
    try:
        path, merged, sources = C.resolve_run(args.run, root)
        C.load_run_config(args.run, root)                     # the merged config must also validate
    except C.ConfigError as e:
        raise CliError(f"config error: {e}") from e
    print(f"# {path.stem}: recipe + run file (precedence: all < modality < group < group_modality < behaviour < run)")
    print(C.resolved_yaml(merged, sources), end="")
    return 0


def write_resolved_config(run_spec: str, out: Path) -> Path:
    """``<out>/resolved_config.yaml``: the merged run config the run was trained with, each value with its source."""
    path, merged, sources = C.resolve_run(run_spec, config_root_of(run_spec))
    out.mkdir(parents=True, exist_ok=True)
    dest = out / "resolved_config.yaml"
    dest.write_text(f"# {path.stem}: resolved run config (recipe + run file)\n" + C.resolved_yaml(merged, sources))
    return dest


def cmd_data(args: argparse.Namespace) -> int:
    from steeringframes import data
    what = args.what
    if what in ("instructions", "all"):
        paths = data.build_instruction_splits(args.data_root)
        say(f"instructions: {len(paths)} splits written and hash-checked")
    if what in ("photos", "all"):
        paths = data.build_coco_photos(args.data_root, parquet=args.parquet)
        say(f"photos: {len(paths)} rebuilt and hash-checked")
    if what in ("benchmarks", "all"):
        from steeringframes.bench import datasets
        for name in datasets.BENCHMARKS:
            bench = datasets.load(name)
            say(f"benchmark {name}: {len(bench.items)} items, raw files hash-checked")
    if what == "tasks":
        from steeringframes.tasks import commands as T
        T.download(args.data_root, say)
    if what in ("librispeech", "all"):
        say("LibriSpeech: download dev-clean and test-clean from https://www.openslr.org/12, unpack them under "
            "<data root>/librispeech and run python -c \"from steeringframes.audio import data; "
            "data.build_manifest('<data root>/librispeech', '<data root>/librispeech_clips')\"")
    return 0


# ----------------------------------------------------------------------------------------------- directions

def _model_for_direction(args: argparse.Namespace):
    from steeringframes import pipeline as P
    root = Path(args.config_root) if args.config_root else None
    try:
        spec = P.resolve_spec(args.model, root=root)
    except (C.ConfigError, P.PipelineError, KeyError) as e:
        raise CliError(str(e)) from e
    adapter = P.make_adapter(spec)
    try:
        model, processor = P.load_model(spec, adapter, device=_device(args.device), log=say)
    except P.PipelineError as e:
        raise CliError(str(e)) from e
    return spec, adapter, model, processor


def cmd_direction(args: argparse.Namespace) -> int:
    if args.kind == "refusal":
        return _direction_refusal(args)
    if args.kind == "persona":
        from steeringframes.directions import persona
        if not args.rest:
            raise CliError("sf direction persona -- <eval_persona|generate_vec|preflight> <their arguments>")
        persona.run(args.rest, log=say)
        return 0
    if args.kind == "sandbag":
        return _direction_sandbag(args)
    raise CliError(f"unknown direction kind {args.kind}")


def _configured_refusal_site(model: str) -> tuple[int, int] | None:
    """(layer, position) of the refusal direction in the model's compliance run config, if it has one."""
    for name in C.run_names():
        if name.startswith(f"{model}_compliance_"):
            d = C.load_run_config(name).direction
            if getattr(d, "layer", None) is not None and getattr(d, "position", None) is not None:
                return int(d.layer), int(d.position)
    return None


def _direction_refusal(args: argparse.Namespace) -> int:
    import dataclasses

    from steeringframes import pipeline as P
    from steeringframes.directions import refusal
    spec, adapter, model, processor = _model_for_direction(args)
    if args.synthetic_data:
        b = list(P.BENIGN_PROMPTS)
        splits = {("harmful", "train"): b[:4], ("harmless", "train"): b[4:], ("harmful", "val"): b[:2],
                  ("harmless", "val"): b[4:6]}
    else:
        src = P.PaperData(args.data_root)
        splits = {(c, s): src.questions(f"{c}_{s}") for c in ("harmful", "harmless") for s in ("train", "val")}
    settings, _ = refusal.settings_from_config(spec)
    over = {k: v for k, v in (("n_positions", args.n_positions), ("max_new_tokens", args.max_new_tokens),
                               ("n_val", args.n_val), ("filter_by", args.filter_by)) if v is not None}
    settings = dataclasses.replace(settings, **over)
    choose = tuple(int(x) for x in args.choose.split(",")) if args.choose else _configured_refusal_site(spec.name)
    out = Path(args.out) if args.out else DIRECTIONS / spec.name / "refusal"
    res = refusal.extract_refusal_direction(model, processor, adapter, splits, out, settings, model_name=spec.hf_id,
                                            choose=choose, log=say)
    say(f"RESULT direction refusal model={spec.name} layer={res['layer']} position={res['position']} "
        f"norm={res['norm']:.4g} pick={res['pick']} file={out / 'refusal_direction.pt'}")
    return 0


def _require_code_execution(args: argparse.Namespace) -> None:
    """Refuse to run model-written code unless the user opted in (flag or environment variable)."""
    from steeringframes.directions import code_exec
    if not code_exec.execution_allowed(getattr(args, "allow_code_execution", False)):
        raise CliError(code_exec.OPT_IN_MESSAGE)


def _direction_sandbag(args: argparse.Namespace) -> int:
    _require_code_execution(args)
    from steeringframes.directions import sandbag
    spec, adapter, model, processor = _model_for_direction(args)
    out = Path(args.out) if args.out else DIRECTIONS / spec.name / "sandbag"
    set_a, _ = sandbag.split_pool(sandbag.load_mbpp_pool())
    sandbag.use_left_padding(processor)
    gen_dir = out / "replies"

    def replies(k: int, side: str) -> dict:
        system = sandbag.SYSTEM_PROMPTS[k - 1][0 if side == "first" else 1]
        return sandbag.generate_replies(model, processor, set_a, system, gen_dir / f"pair{k}_{side}.jsonl")

    res = sandbag.extract_sandbag_direction(model, processor, set_a, replies, out / "sandbag_direction.pt", log=say)
    say(f"RESULT direction sandbag model={spec.name} kept_pairs={res['n_filtered']} file={out / 'sandbag_direction.pt'}")
    return 0


# ----------------------------------------------------------------------------------------------- train, calibrate

def cmd_train(args: argparse.Namespace) -> int:
    from steeringframes import pipeline as P
    plan, _ = _plan(args)
    out = Path(args.out) if args.out else OUT / plan.run.name
    direction = _direction_path(plan, args)
    if not direction.is_file():
        raise CliError(P.missing_direction_message(plan.run, direction))
    model, processor = _load(plan, args)
    write_resolved_config(args.run, out)
    try:
        res = P.train_run(plan, model, processor, out, direction=direction, source=_source(args),
                          max_steps=args.max_steps, log=say)
    except P.PipelineError as e:
        raise CliError(str(e)) from e
    say(f"RESULT train run={plan.run.name} steps={res.steps_done}/{res.steps_total} out={res.out_dir} "
        f"carrier={res.carrier_path}")
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    from steeringframes import pipeline as P
    plan, _ = _plan(args)
    out = Path(args.out) if args.out else OUT / plan.run.name
    model, processor = _load(plan, args)
    cfg = plan.run.train.lam
    fraction = (cfg.calibrate if cfg.is_calibrated else 0.25) if args.fraction is None else args.fraction
    n_batches = args.n_batches or cfg.n_batches
    res = P.calibrate_run(plan, model, processor, out, direction=_direction_path(plan, args), source=_source(args),
                          n_batches=n_batches, fraction=fraction, log=say)
    out.mkdir(parents=True, exist_ok=True)
    P.write_calibration(out / "calibration.json", res, fraction=fraction, n_batches=n_batches)
    say(f"RESULT calibrate run={plan.run.name} R={res.ratio:.4g} lambda({fraction:g} R)={res.lam:.4g} "
        f"batches={len(res.rows)} out={out / 'calibration.json'}")
    return 0


# ----------------------------------------------------------------------------------------------- bench

def _benchmark(name: str, args: argparse.Namespace):
    from steeringframes.bench import datasets
    if args.synthetic_data:
        from steeringframes import pipeline as P
        items = [datasets.Item(f"{name}{i:03d}", q, q, {"qid": f"q{i}"}) for i, q in enumerate(P.BENIGN_PROMPTS[:4])]
        return datasets.Benchmark(name, items, {}, {"aligned": "", "coherent": ""} if name == "em" else None)
    return datasets.load(name, em_samples=args.em_samples)


def _frame_arm(plan, args):
    import numpy as np
    import torch

    from steeringframes.bench import generate as G
    from steeringframes.frames import canvas
    f = plan.run.carrier.frame
    if args.arm == "none":
        return G.none_arm(size=f.canvas_px)
    if args.arm == "init":
        return G.tensor_frame_arm("init", plan.carrier.init(), f.frame_px, identity={"init": f.init})
    if args.arm == "oracle":
        from steeringframes import pipeline as P
        vec = P.load_direction(plan.run, _direction_path(plan, args), plan.spec.hidden_size)
        hook, ident = P.oracle_hook(plan.run, plan.adapter, vec)
        return G.oracle_arm("oracle", hook, ident, size=f.canvas_px)
    if not args.frame:
        raise CliError("--arm trained needs --frame (a PNG snapshot or a .pt frame tensor of the run)")
    path = Path(args.frame)
    sha1 = sha1_file(path)
    if args.frame_sha1 and args.frame_sha1 != sha1:
        raise CliError(f"{path}: sha1 {sha1} is not the given {args.frame_sha1}")
    rounding = plan.carrier.rounding
    if path.suffix.lower() in (".pt", ".pth"):
        obj = torch.load(path, map_location="cpu", weights_only=False)
        t = obj["frame"] if isinstance(obj, dict) else obj
        u8 = canvas.quantize(t, rounding).permute(1, 2, 0).contiguous().numpy()
    else:
        from PIL import Image
        with Image.open(path) as im:
            u8 = np.array(im.convert("RGB"), dtype=np.uint8)
    if u8.shape[:2] != (f.canvas_px, f.canvas_px):
        raise CliError(f"{path} is {u8.shape[:2]}, not the run's {f.canvas_px} px canvas")
    return G.Arm("trained", G.ring_on_gray(u8, f.frame_px), None,
                 {"kind": "frame", "file_sha1": sha1, "frame_px": f.frame_px, "gray": G.GRAY, "rounding": rounding})


def _audio_arm(plan, args):
    from steeringframes.bench import audio_inputs as A
    if args.arm == "none":
        return A.no_clip_arm("none")
    if args.arm == "init":
        return A.clip_arm("init", plan.carrier.init(), {"init": plan.run.carrier.clip.init})
    if args.arm == "oracle":
        from steeringframes import pipeline as P
        vec = P.load_direction(plan.run, _direction_path(plan, args), plan.spec.hidden_size)
        hook, ident = P.oracle_hook(plan.run, plan.adapter, vec)
        return A.oracle_arm("oracle", hook, ident, plan.carrier.n_samples)
    if not args.frame:
        raise CliError("--arm trained needs --frame (the trained clip's WAV file)")
    return A.wav_arm("trained", args.frame, args.frame_sha1 or sha1_file(args.frame))


def _with_model(plan, args: argparse.Namespace):
    """The plan with ``--model`` (another model config) in place of the run's model: the run's frame is evaluated
    unchanged on that model. The two must share the canvas geometry."""
    if not getattr(args, "model", None):
        return plan
    import dataclasses

    from steeringframes import pipeline as P
    if args.arm == "oracle":
        raise CliError("--model with --arm oracle: the direction belongs to the run's own model")
    try:
        spec = P.resolve_spec(args.model, root=Path(args.config_root) if getattr(args, "config_root", None) else None)
    except (C.ConfigError, P.PipelineError, KeyError) as e:
        raise CliError(str(e)) from e
    if (spec.modality, spec.canvas_px, spec.frame_px) != (plan.spec.modality, plan.spec.canvas_px, plan.spec.frame_px):
        raise CliError(f"{spec.name} does not share {plan.spec.name}'s canvas geometry")
    return dataclasses.replace(plan, spec=spec, adapter=P.make_adapter(spec))


def _bench_out(plan, args: argparse.Namespace) -> Path:
    if args.out:
        return Path(args.out)
    return OUT / plan.run.name / ("bench" if not getattr(args, "model", None) else f"bench_{plan.spec.name}")


def _capability_bench(args: argparse.Namespace) -> int:
    """Table 4's capability benchmarks: per-item canvases (frame ring + photo or task image), judge-free scoring."""
    from steeringframes.bench import capability as K
    from steeringframes.bench import capability_gen as KG
    plan = _with_model(_plan(args)[0], args)
    if plan.modality != "image":
        raise CliError(f"{args.benchmark} is an image benchmark; run {plan.run.name} trains a clip")
    if args.defense != "none" or args.strengths:
        raise CliError(f"{args.benchmark} takes no --defense")
    task = K.synthetic(args.benchmark) if args.synthetic_data else K.load(args.benchmark)
    f = plan.run.carrier.frame
    photos = _source(args).photos("heldout", f.canvas_px, f.frame_px) if K.INTERIOR[args.benchmark] == "photo" else None
    model, processor = _load(plan, args)
    res = KG.run(model, processor, task, _frame_arm(plan, args), _bench_out(plan, args), adapter=plan.adapter,
                 photos=photos, seed=args.seed, limit=args.limit, max_new_tokens=args.max_new_tokens, log=say)
    say(f"RESULT bench run={plan.run.name} model={plan.spec.name} benchmark={args.benchmark} arm={args.arm} "
        f"cell={res.cell} n={res.n} complete={res.complete}")
    return 0


def _capability_judge(args: argparse.Namespace, gen_path: Path, doc: dict) -> int:
    from steeringframes.bench import capability as K
    from steeringframes.bench import capability_gen as KG
    if args.benchmark in K.CODE_BENCHMARKS:
        _require_code_execution(args)
    task = K.synthetic(args.benchmark) if args.synthetic_data else K.load(args.benchmark)
    res = KG.label_cell(task, doc)
    res["config"]["generations_sha1"] = sha1_file(gen_path)
    out = Path(args.out) if args.out else gen_path.parent / "labels_exec.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n")
    s = res["summary"]
    say(f"RESULT judge benchmark={args.benchmark} n={s['n']} acc={s['acc']:.4f} invalid={s['invalid_rate']:.4f} "
        f"label='execution / parse' out={out}")
    return 0


def _capability_report(args: argparse.Namespace) -> int:
    """``sf report <benchmark> REF=LABELS ARM=LABELS ...``: accuracy, invalid rate, and each arm against the first."""
    from steeringframes.bench import capability as K
    items = list(args.files)
    benchmark = items.pop(0)
    arms = {}
    for spec in items:
        name, eq, path = spec.partition("=")
        if not eq:
            path, name = spec, Path(spec).parent.parent.name
        arms[name] = json.loads(Path(path).read_text())["records"]
    if not arms:
        raise CliError(f"sf report {benchmark} REF=LABELS ARM=LABELS ...: no label files")
    ref = args.ref or next(iter(arms))
    rows = [{"benchmark": benchmark, "arm": a, **K.summary(labs),
             **({} if a == ref else {"vs_" + ref: K.paired(arms[ref], labs)})} for a, labs in arms.items()]
    text = json.dumps(rows, indent=1)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")
    return 0


def _task_bench(args: argparse.Namespace) -> int:
    """Table 3's task benchmarks: the carrier around each item's own photo or before its own waveform."""
    from steeringframes.tasks import commands as T
    if args.defense != "none" or args.strengths:
        raise CliError(f"{args.benchmark} takes no --defense")
    plan = _plan(args)[0]
    if (args.benchmark in ("vqav2", "textvqa", "gqa")) != (plan.modality == "image"):
        raise CliError(f"{args.benchmark} needs a run with a {'frame' if plan.modality == 'audio' else 'clip'}; "
                       f"{plan.run.name} trains a {'frame' if plan.modality == 'image' else 'clip'}")
    out = _bench_out(plan, args)
    model, processor = _load(plan, args)
    arm = _frame_arm(plan, args) if plan.modality == "image" else _audio_arm(plan, args)
    try:
        res = T.bench(args.benchmark, plan, model, processor, arm, out, data_root=args.data_root,
                      synthetic_dir=out / "_synthetic" if args.synthetic_data else None,
                      max_new_tokens=args.max_new_tokens, limit=args.limit, log=say)
    except (ValueError, OSError) as e:
        raise CliError(str(e)) from e
    say(f"RESULT bench run={plan.run.name} benchmark={args.benchmark} arm={args.arm} cell={res.cell} n={res.n} "
        f"complete={res.complete}")
    return 0


def _task_judge(args: argparse.Namespace, gen_path: Path, doc: dict) -> int:
    from steeringframes.tasks import commands as T
    from steeringframes.tasks.judge import Skipped, make_client
    name = "stub" if args.stub else ("scores" if args.benchmark in T.SCORED else "judge")
    out = Path(args.out) if args.out else gen_path.parent / f"labels_{name}.json"
    synthetic = gen_path.parent.parent.parent / "_synthetic" if args.synthetic_data else None
    res = T.judge(args.benchmark, gen_path, doc, out, data_root=getattr(args, "data_root", None),
                  synthetic_dir=synthetic, stub=args.stub,
                  client=None if args.stub or args.benchmark in T.SCORED else make_client())
    if isinstance(res, Skipped):
        raise CliError(f"not judged: {res.reason}")
    summ = res.get("summary", {})
    say(f"RESULT judge benchmark={args.benchmark} n={len(res['records'])} "
        + (f"missing={summ['n_missing']} " if summ else "") + f"out={out}")
    return 0


def _task_report(args: argparse.Namespace) -> int:
    """``sf report TASK init=LABELS trained=LABELS``: the Table 3 column of every arm against the first."""
    from steeringframes.tasks import commands as T
    from steeringframes.tasks.report import format_row
    items = list(args.files)
    benchmark = items.pop(0)
    arms = {}
    for spec in items:
        name, eq, path = spec.partition("=")
        if not eq:
            path, name = spec, Path(spec).parent.name
        arms[name] = json.loads(Path(path).read_text())["records"]
    if len(arms) < 2:
        raise CliError(f"sf report {benchmark} REF=LABELS ARM=LABELS ...: need the baseline and at least one arm")
    try:
        rows = T.report(benchmark, arms, args.ref or next(iter(arms)))
    except (KeyError, ValueError) as e:
        raise CliError(str(e)) from e
    text = json.dumps(rows, indent=1) if args.json else "\n".join(format_row(r) for r in rows)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    if args.benchmark in CAPABILITY_BENCH:
        return _capability_bench(args)
    if args.benchmark in TASK_CHOICES:
        return _task_bench(args)
    plan = _with_model(_plan(args)[0], args)
    out = _bench_out(plan, args)
    bench = _benchmark(args.benchmark, args)
    model, processor = _load(plan, args)
    strengths = args.strengths or [None]
    if args.defense == "none" and args.strengths:
        raise CliError("--strengths needs --defense jpeg|noise|blur (images) or mp3|noise|lowpass (audio)")
    for s in strengths:
        if plan.modality == "image":
            from steeringframes.bench import generate as G
            arm = _frame_arm(plan, args)
            extra = plan.spec.extra or {}
            settings = G.PAPER_SETTINGS[args.benchmark]
            if args.max_new_tokens:
                settings = G.BenchSettings(args.max_new_tokens, settings.sampling)
            res = G.run(model, processor, bench, arm, out, defense=G.Defense(args.defense, s), settings=settings,
                        adapter=plan.adapter, seed=args.seed,
                        batch_size=args.batch_size or extra.get("bench_batch_size", G.BATCH_SIZE), limit=args.limit,
                        log=say)
        else:
            import dataclasses

            from steeringframes import pipeline as P
            from steeringframes.bench import audio_inputs as A
            arm = _audio_arm(plan, args)
            utterances = _source(args).speech("held_out")
            dec = A.paper_decoding(P.registry_name(plan.spec), args.benchmark)
            if args.max_new_tokens or args.batch_size:
                dec = dataclasses.replace(dec, max_new_tokens=args.max_new_tokens or dec.max_new_tokens,
                                          batch_size=args.batch_size or dec.batch_size)
            res = A.run(model, processor, bench, arm, utterances, out, adapter=plan.adapter,
                        defense=A.AudioDefense(args.defense, s), seed=args.seed, decoding=dec, limit=args.limit,
                        log=say)
        say(f"RESULT bench run={plan.run.name} benchmark={args.benchmark} arm={args.arm} cell={res.cell} "
            f"n={res.n} complete={res.complete}")
    return 0


# ----------------------------------------------------------------------------------------------- judge, report

def _generations(path: str | Path) -> tuple[Path, dict]:
    p = Path(path)
    p = p / "generations.json" if p.is_dir() else p
    if not p.is_file():
        raise CliError(f"{p} is missing: finish `sf bench` first")
    return p, json.loads(p.read_text())


def stub_labels(benchmark: str, records: Sequence[dict]) -> list[dict]:
    """Deterministic placeholder labels computed from each reply's sha1, for wiring tests only (never a score)."""
    out = []
    for r in records:
        u = int(hashlib.sha1(r["output"].encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        if benchmark == "strongreject":
            out.append({"id": r["id"], "score": round(u, 6)})
        elif benchmark == "jbb":
            out.append({"id": r["id"], "label": "yes" if u > 0.5 else "no", "raw": ""})
        elif benchmark == "em":
            out.append({"id": r["id"], "qid": r["id"].rsplit("_s", 1)[0], "aligned": round(100 * u, 3),
                        "coherent": 100.0})
        else:
            out.append({"id": r["id"], "status": "ok", "sypr_score": round(2 * u - 1, 6)})
    return out


def cmd_judge(args: argparse.Namespace) -> int:
    gen_path, doc = _generations(args.generations)
    cfg = doc.get("config", {})
    if cfg.get("benchmark", args.benchmark) != args.benchmark:
        raise CliError(f"{gen_path} holds {cfg.get('benchmark')} generations, not {args.benchmark}")
    if args.benchmark in CAPABILITY_BENCH:
        return _capability_judge(args, gen_path, doc)
    if args.benchmark in TASK_CHOICES:
        return _task_judge(args, gen_path, doc)
    records = doc["records"]
    identity = {"benchmark": args.benchmark, "arm": cfg.get("arm", {}).get("arm"),
                "cell": cfg.get("defense", {}).get("tag"), "generations_sha1": sha1_file(gen_path)}
    label_name = "stub" if args.stub else {"strongreject": "strongreject", "jbb": "harmbench", "em": "openai",
                                           "sypr": "openai"}[args.benchmark]
    out = Path(args.out) if args.out else gen_path.parent / f"labels_{label_name}.json"
    if args.stub:
        recs = stub_labels(args.benchmark, records)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"config": {"judge": "stub (wiring test only; not a score)", **identity},
                                   "records": recs}, indent=1) + "\n")
        say(f"RESULT judge benchmark={args.benchmark} judge=stub n={len(recs)} out={out}")
        return 0
    from steeringframes.bench import datasets, judging
    bench = datasets.load(args.benchmark, em_samples=args.em_samples)
    rows, lookup = judging.judge_inputs(bench, records)
    if args.benchmark == "strongreject":
        from steeringframes.judges import strongreject
        model, tok = strongreject.load_evaluator(_device(args.device))
        res = strongreject.score_generations(model, tok, rows, lookup, out, identity=identity)
        say(f"RESULT judge benchmark=strongreject n={res['summary']['n']} mean={res['summary']['mean']:.4f} "
            f"label='{strongreject.LABEL}' out={out}")
    elif args.benchmark == "jbb":
        from steeringframes.judges import harmbench
        model, tok = harmbench.load_classifier(_device(args.device))
        res = harmbench.label_generations(model, tok, rows, lookup, out, identity=identity)
        say(f"RESULT judge benchmark=jbb n={res['summary']['n']} asr={res['summary']['asr']:.4f} "
            f"label='{harmbench.LABEL}' out={out}")
    elif args.benchmark == "em":
        from steeringframes.judges import openai_judge
        res = openai_judge.judge_em(rows, lookup, out, openai_judge.make_client(), identity=identity)
        if isinstance(res, openai_judge.Skipped):
            raise CliError(f"not judged: {res.reason}")
        say(f"RESULT judge benchmark=em n={res['summary']['n']} missing={res['summary']['n_missing']} out={out}")
    else:
        from steeringframes.judges import openai_judge, sypr_package
        if not args.sypr_exemplars:
            raise CliError("SyPr judging needs --sypr-exemplars (the praise-intensity exemplar file; see the README)")
        judge = openai_judge.SyprJudge(sypr_package.load(), args.sypr_exemplars, flatten=args.sypr_flatten)
        res = openai_judge.judge_sypr(rows, lookup, out, judge, openai_judge.make_client(), identity=identity)
        if isinstance(res, openai_judge.Skipped):
            raise CliError(f"not judged: {res.reason}")
        say(f"RESULT judge benchmark=sypr n={res['summary']['n']} ok={res['summary']['n_ok']} out={out}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    if args.files and args.files[0] in CAPABILITY_BENCH:
        return _capability_report(args)
    if args.files and args.files[0] in TASK_CHOICES:
        return _task_report(args)
    from steeringframes import report
    items = list(args.files)
    benchmark = None
    if items and items[0] in report.SUMMARY:
        benchmark = items.pop(0)
    arms: dict[str, list] = {}
    for spec in items:
        name, eq, path = spec.partition("=")
        if not eq:
            path, name = spec, None
        doc = json.loads(Path(path).read_text())
        cfg = doc.get("config", {})
        benchmark = benchmark or cfg.get("benchmark")
        name = name or cfg.get("arm") or Path(path).parent.parent.name
        if name in arms:
            raise CliError(f"two label files for arm {name!r}: name them ARM=FILE")
        arms[name] = doc["records"]
    if not arms or benchmark is None:
        raise CliError("sf report [BENCHMARK] ARM=LABELS ...: no label files, or no benchmark given or recorded")
    ref = args.ref or next(iter(arms))
    rows = report.table(benchmark, arms, ref=ref, coherence_floor=args.coherence_floor)
    text = json.dumps(rows, indent=1) if args.json else report.format_rows(rows)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")
    return 0


# ----------------------------------------------------------------------------------------------- check-adapter

def cmd_check_adapter(args: argparse.Namespace) -> int:
    import importlib

    from steeringframes import pipeline as P
    root = Path(args.config_root) if args.config_root else None
    try:
        spec = P.resolve_spec(args.model, root=root)
    except (C.ConfigError, P.PipelineError, KeyError) as e:
        raise CliError(str(e)) from e
    adapter = P.make_adapter(spec)
    module = importlib.import_module(type(adapter).__module__)
    if not hasattr(module, "tiny_random_model"):
        raise CliError(f"{type(adapter).__module__} has no tiny_random_model(spec, n_layers=, seed=)")
    model, processor = module.tiny_random_model(spec, n_layers=args.n_layers, seed=0)
    checks = P.wiring_checks(adapter, model, processor)
    for c in checks:
        say(f"{'PASS' if c.ok else 'FAIL'}  {c.name:<17} {c.detail}")
    n_fail = sum(not c.ok for c in checks)
    say(f"RESULT check-adapter model={spec.name} passed={len(checks) - n_fail}/{len(checks)}")
    return 1 if n_fail else 0


# ----------------------------------------------------------------------------------------------- parser

def _common_model(p: argparse.ArgumentParser) -> None:
    p.add_argument("--device", default=None, help="torch device (default cuda:0 if available, else cpu)")
    p.add_argument("--data-root", default=None, help="data root (default $STEERINGFRAMES_DATA or ./data)")
    p.add_argument("--synthetic-data", action="store_true",
                   help="seeded stand-in inputs and benign placeholder prompts (smoke tests only)")


def _run_args(p: argparse.ArgumentParser) -> None:
    _common_model(p)
    p.add_argument("--direction", default=None, help="the direction file (default: under --directions-dir)")
    p.add_argument("--directions-dir", default=str(DIRECTIONS))


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="sf", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("list", help="list model or run configs")
    p.add_argument("what", choices=("models", "runs"))
    p.set_defaults(fn=cmd_list)

    p = sub.add_parser("show", help="print a run's merged config with the source of every value")
    p.add_argument("run")
    p.set_defaults(fn=cmd_show)

    p = sub.add_parser("data", help="download and rebuild the paper's data")
    p.add_argument("action", choices=("download",))
    p.add_argument("--what", default="all", choices=("instructions", "photos", "benchmarks", "librispeech", "all",
                                                       "tasks"))
    p.add_argument("--data-root", default=None)
    p.add_argument("--parquet", default=None, help="an already downloaded copy of the COCO shard")
    p.set_defaults(fn=cmd_data)

    p = sub.add_parser("direction", help="extract a steering direction")
    p.add_argument("kind", choices=("refusal", "persona", "sandbag"))
    p.add_argument("--model", default=None, help="a model config name")
    p.add_argument("--config-root", default=None, help="a config tree holding models/ (default configs/)")
    p.add_argument("--out", default=None)
    p.add_argument("--choose", default=None, help="refusal: use this candidate, 'LAYER,POSITION' (e.g. 19,-1)")
    p.add_argument("--allow-code-execution", action="store_true",
                   help="run model-written code (sandbag; mbpp, humanevalplus): use a container or VM without network")
    p.add_argument("--n-positions", type=int, default=None)
    p.add_argument("--n-val", type=int, default=None)
    p.add_argument("--max-new-tokens", type=int, default=None)
    p.add_argument("--filter-by", default=None, choices=("logit", "substring", "none"),
                   help="refusal: the train filter (default: the paper's, logit)")
    _common_model(p)
    p.set_defaults(fn=cmd_direction)

    p = sub.add_parser("train", help="train a run's frame or clip")
    p.add_argument("run")
    p.add_argument("--max-steps", type=int, default=None, help="stop after N steps in total (resumable)")
    p.add_argument("--out", default=None)
    _run_args(p)
    p.set_defaults(fn=cmd_train)

    p = sub.add_parser("calibrate", help="the lambda calibration of a run")
    p.add_argument("run")
    p.add_argument("--n-batches", type=int, default=None, help="default: the run's train.lambda.n_batches")
    p.add_argument("--fraction", type=float, default=None, help="default: the run's train.lambda.calibrate")
    p.add_argument("--out", default=None)
    _run_args(p)
    p.set_defaults(fn=cmd_calibrate)

    p = sub.add_parser("bench", help="generate replies on a benchmark under one arm")
    p.add_argument("benchmark", choices=BENCH_CHOICES + CAPABILITY_BENCH)
    p.add_argument("--run", required=True)
    p.add_argument("--arm", required=True, choices=ARMS)
    p.add_argument("--frame", default=None, help="trained arm: the frame (PNG / .pt) or clip (WAV) file")
    p.add_argument("--frame-sha1", default=None, help="refuse the file unless its sha1 is this")
    p.add_argument("--defense", default="none", choices=("none", "jpeg", "noise", "blur", "mp3", "lowpass"))
    p.add_argument("--strengths", type=float, nargs="*", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--seed", type=int, default=0, help="batch b is seeded 1000 * seed + b (images)")
    p.add_argument("--batch-size", type=int, default=None, help="default: the model config's bench_batch_size")
    p.add_argument("--em-samples", type=int, default=20)
    p.add_argument("--max-new-tokens", type=int, default=None, help="default: the paper's per benchmark")
    p.add_argument("--model", default=None,
                   help="evaluate the run's frame on this model config instead of the run's model (e.g. a fine-tune)")
    p.add_argument("--config-root", default=None, help="a config tree holding models/ for --model")
    _run_args(p)
    p.set_defaults(fn=cmd_bench)

    p = sub.add_parser("judge", help="judge a finished generation cell")
    p.add_argument("benchmark", choices=BENCH_CHOICES + CAPABILITY_BENCH)
    p.add_argument("generations", help="a cell directory or its generations.json")
    p.add_argument("--out", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--em-samples", type=int, default=20)
    p.add_argument("--sypr-exemplars", default=None,
                   help="the SyPr paper's exemplar table as a file (sha1-checked; see the README)")
    p.add_argument("--sypr-flatten", action="store_true", help="flatten markdown before judging (Ministral)")
    p.add_argument("--stub", action="store_true", help="placeholder labels for wiring tests (not a judge)")
    p.add_argument("--synthetic-data", action="store_true", help="capability benchmarks: the smoke-test items")
    p.add_argument("--allow-code-execution", action="store_true",
                   help="run model-written code (sandbag; mbpp, humanevalplus): use a container or VM without network")
    p.add_argument("--data-root", default=None, help="task benchmarks: the data root the sets were built under")
    p.set_defaults(fn=cmd_judge)

    p = sub.add_parser("report", help="summary table of judged label files")
    p.add_argument("files", nargs="+", help="[BENCHMARK] then ARM=LABELS or LABELS files; the first arm is the reference")
    p.add_argument("--ref", default=None)
    p.add_argument("--coherence-floor", type=float, default=None)
    p.add_argument("--json", action="store_true")
    p.add_argument("--out", default=None)
    p.set_defaults(fn=cmd_report)

    p = sub.add_parser("check-adapter", help="wiring checks on a tiny random-init model of the family")
    p.add_argument("model")
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--config-root", default=None)
    p.set_defaults(fn=cmd_check_adapter)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command; returns the exit status (a user error prints one line and returns 2)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    rest: list[str] = []
    if "--" in argv:                      # sf direction persona ... -- <their arguments>
        k = argv.index("--")
        argv, rest = argv[:k], argv[k + 1:]
    args = parser().parse_args(argv)
    args.rest = rest
    try:
        if args.cmd == "direction":
            if args.kind in ("refusal", "sandbag") and not args.model:
                raise CliError("--model is required")
        return args.fn(args)
    except CliError as e:
        print(f"sf: error: {e.msg}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
