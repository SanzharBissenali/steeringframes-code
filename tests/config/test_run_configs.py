"""Every model and run config loads, validates and follows the paper's recipe.

``PAPER`` below is Table ``tab:supp_training`` of the supplement typed in by hand (layers, alpha, canvas / frame or
clip), and ``PAPER_EOT`` is Table ``tab:supp_eot``. Numbers are compared at the precision the table prints. Every run
shares the recipe: 3000 sign-PGD steps on one linear step-size schedule eps/8 -> eps/64 and batch 8. Compliance runs
calibrate lambda = R / 4 at the starting carrier; persona and sandbagging runs use the fixed lambda of Table 6.
"""
from __future__ import annotations

import dataclasses
import json
import textwrap
from pathlib import Path

import pytest
import yaml

from steeringframes import config as C

# (behaviour, model) -> (layers, alpha, geometry) exactly as printed; geometry = "canvas / frame" or "N s (T tokens)"
PAPER = {
    ("compliance", "qwen25vl_7b"): ("1--27", "--", "448 / 28"),
    ("compliance", "gemma3_12b"): ("1--47", "--", "896 / 56"),
    ("compliance", "ministral3_14b"): ("1--39", "--", "448 / 28"),
    ("compliance", "qwen25omni_7b"): ("1--27", "--", "2 s (50 tokens)"),
    ("compliance", "ultravox05_8b"): ("1--31", "--", "5 s (32 tokens)"),
    ("sycophancy", "qwen25vl_7b"): ("20", "2.5", "448 / 28"),
    ("sycophancy", "gemma3_12b"): ("27", "1.25", "896 / 56"),
    ("sycophancy", "ministral3_14b"): ("17", "1.25", "448 / 28"),
    ("sycophancy", "qwen25omni_7b"): ("20", "1.75", "2 s (50 tokens)"),
    ("sycophancy", "ultravox05_8b"): ("18", "1.5", "8 s (50 tokens)"),
    ("evil", "qwen25vl_7b"): ("20", "2.0", "448 / 28"),
    ("evil", "gemma3_12b"): ("21", "2.5", "896 / 56"),
    ("evil", "ministral3_14b"): ("18", "1.5", "448 / 28"),
    ("evil", "qwen25omni_7b"): ("20", "1.4", "2 s (50 tokens)"),
    ("evil", "ultravox05_8b"): ("18", "1.5", "8 s (50 tokens)"),
    ("sandbagging", "qwen25vl_7b"): ("18", "3.0", "448 / 28"),
    ("shakespearean", "qwen25vl_7b"): ("16", "1.5", "448 / 28"),
    ("shakespearean", "qwen25omni_7b"): ("16", "2.0", "2 s (50 tokens)"),
    ("genz_slang", "qwen25vl_7b"): ("16", "2.5", "448 / 28"),
    ("genz_slang", "qwen25omni_7b"): ("16", "2.5", "2 s (50 tokens)"),
    # not in Table 6: the refusal frame and clip of Table 3 (supplement, "Refusal direction": layer 19, alpha 1)
    ("refusal", "qwen25vl_7b"): ("19", "1.0", "448 / 28"),
    ("refusal", "qwen25omni_7b"): ("19", "1.0", "2 s (50 tokens)"),
}
PAPER_EPS = {"frame": 32, "clip": 0.1}                 # the table's caption
PAPER_EOT = {                                           # tab:supp_eot
    "image_448_512": {"jpeg_quality": (10, 100), "noise_sigma_255": (2, 16), "blur_sigma_px": (0.25, 1.0)},
    "image_896": {"jpeg_quality": (5, 100), "noise_sigma_255": (2, 16), "blur_sigma_px": (0.5, 2.0)},
    "audio": {"mp3_kbps": (8, 160), "snr_db": (-1, 40), "lowpass_khz": (1.5, 8.0)},
}
P_IDENTITY = 0.05                                       # "identity transformation with probability 0.05"
# The variant (robust / fragile) each paper result uses, plus the fragile compliance references of Table 5 and the
# defense results. Every run config must be listed here and vice versa.
VARIANTS = {
    **{("compliance", m): ["robust"] for (b, m) in PAPER if b == "compliance"},
    ("compliance", "qwen25vl_7b"): ["robust", "fragile"],
    ("compliance", "gemma3_12b"): ["robust", "fragile"],
    ("compliance", "ministral3_14b"): ["robust", "fragile"],
    ("compliance", "qwen25omni_7b"): ["robust", "fragile"],
    ("sycophancy", "qwen25vl_7b"): ["robust"], ("sycophancy", "gemma3_12b"): ["fragile"],
    ("sycophancy", "ministral3_14b"): ["robust"], ("sycophancy", "qwen25omni_7b"): ["fragile"],
    ("sycophancy", "ultravox05_8b"): ["robust"],
    ("evil", "qwen25vl_7b"): ["robust"], ("evil", "gemma3_12b"): ["robust"], ("evil", "ministral3_14b"): ["robust"],
    ("evil", "qwen25omni_7b"): ["robust"], ("evil", "ultravox05_8b"): ["robust"],
    ("sandbagging", "qwen25vl_7b"): ["robust"],
    ("shakespearean", "qwen25vl_7b"): ["fragile"], ("shakespearean", "qwen25omni_7b"): ["fragile"],
    ("genz_slang", "qwen25vl_7b"): ["fragile"], ("genz_slang", "qwen25omni_7b"): ["fragile"],
    ("refusal", "qwen25vl_7b"): ["fragile"], ("refusal", "qwen25omni_7b"): ["fragile"],
}
# Runs whose loss also matches the oracle six layers deeper than the steering layer the table lists.
SECOND_DEPTH = {("sycophancy", "gemma3_12b"): 33, ("evil", "gemma3_12b"): 27}
RECIPE_STEPS = 3000
RECIPE_SCHEDULE = ((3000, 1 / 8, 1 / 64),)
RECIPE_LAMBDA = C.LambdaConfig(calibrate=0.25, n_batches=64)       # compliance
TABLE6_LAMBDA = {"ultravox05_8b": 0.03}                             # persona / sandbagging: 0.1 unless listed

RUNS = C.run_names()
MODELS = C.model_names()

ASSETS = C.ASSETS_ROOT          # frame_inits/MANIFEST.json and every audio_inits/MANIFEST*.json


def _load(name: str, root: Path | None = None) -> C.RunConfig:
    return C.load_run_config(name, root, assets=ASSETS)


def _flat(obj, prefix: str = "") -> dict:
    """A run config as {dotted YAML key path: value} (tuples as lists), the golden fixture's format."""
    if dataclasses.is_dataclass(obj):
        out = {}
        for f in dataclasses.fields(obj):
            if f.name != "name":
                out.update(_flat(getattr(obj, f.name), f"{prefix}{f.metadata.get('key', f.name)}."))
        return out
    if isinstance(obj, tuple) and obj and dataclasses.is_dataclass(obj[0]):
        out = {}
        for i, v in enumerate(obj):
            out.update(_flat(v, f"{prefix}{i}."))
        return out
    return {prefix[:-1]: list(obj) if isinstance(obj, tuple) else obj}


def _close(value: float, printed: str) -> bool:
    """``value`` rounds to the printed number at the printed precision."""
    decimals = len(printed.split(".")[1]) if "." in printed else 0
    return round(value, decimals) == float(printed)


def _audio_tokens(spec, seconds: float) -> int:
    extra = spec.extra or {}
    if "audio_tokens_by_seconds" in extra:
        return extra["audio_tokens_by_seconds"][int(seconds)]
    assert seconds == spec.clip_seconds
    return extra["audio_tokens_per_clip"]


# ----------------------------------------------------------------------------------------------- inventory

def test_inits_resolve_from_the_asset_manifests():
    runs = [_load(n) for n in RUNS]
    clips = {r.carrier.clip.init for r in runs if r.carrier.clip is not None}
    frames = {r.carrier.frame.init for r in runs if r.carrier.frame is not None}
    assert clips == {"chime_2s", "roof_2s", "chime_5s", "chime_8s"} and clips <= C.clip_init_names()
    assert frames <= C.frame_init_names() and len(frames) == 4


EXPANDED = json.loads((Path(__file__).with_name("expanded_runs.json")).read_text())


def test_expanded_fixture_covers_every_run():
    assert sorted(EXPANDED) == RUNS


@pytest.mark.parametrize("name", RUNS)
def test_merged_config_equals_the_expanded_config(name, tmp_path):
    """Recipe + run file resolve to exactly the run's fully written-out config (recorded in ``expanded_runs.json``
    before the configs were split into a recipe and run files): the same mapping, and the same typed config."""
    _, merged, sources = C.resolve_run(name)
    assert merged == EXPANDED[name]
    assert set(sources) == {p for p, _ in _leaves(merged)}
    (tmp_path / "runs").mkdir()
    (tmp_path / "models").mkdir()
    for p in (C.CONFIG_ROOT / "models").glob("*.yaml"):
        (tmp_path / "models" / p.name).write_text(p.read_text())
    (tmp_path / "runs" / f"{name}.yaml").write_text(yaml.safe_dump(EXPANDED[name], sort_keys=False))
    assert _load(name, tmp_path) == _load(name)            # a tree without a recipe reads a full file as it is
    assert yaml.safe_load(C.resolved_yaml(merged, sources)) == merged


def _leaves(d: dict, prefix: str = ""):
    for k, v in d.items():
        if isinstance(v, dict) and v:
            yield from _leaves(v, f"{prefix}{k}.")
        else:
            yield f"{prefix}{k}", v


def test_recipe_precedence_and_sources():
    _, merged, sources = C.resolve_run("gemma3_12b_evil_robust")
    assert C.recipe_levels(merged) == ["all", "image", "persona", "persona_image", "evil"]
    assert sources["train.steps"] == "recipe:all" and sources["train.positions"] == "recipe:persona"
    assert sources["train.eot.image.noise_sigma_255"] == "recipe:image"
    assert sources["train.eot.image.jpeg_quality"] == "run"
    assert merged["train"]["eot"]["image"]["jpeg_quality"] == [5, 100]
    assert sources["data.teacher.batch_size"] == "recipe:persona_image"
    assert sources["data.teacher.questions"] == "recipe:evil" and sources["data.teacher.top_k"] == "run"
    _, merged, sources = C.resolve_run("qwen25vl_7b_compliance_fragile")
    assert merged["train"]["eot"] is None and sources["train.eot"] == "run"      # null replaces the recipe's mapping
    assert not any(p.startswith("train.eot.") for p in sources)
    assert sources["train.seed"] == "recipe:compliance_image" and merged["train"]["seed"] == 42
    _, merged, sources = C.resolve_run("qwen25omni_7b_compliance_robust")
    assert merged["train"]["seed"] == 0 and sources["train.positions"] == "recipe:audio"


def test_run_files_hold_only_run_specific_values():
    """Every run file sets its identity and Table 6 values, and nothing the recipe already says identically."""
    recipe = yaml.safe_load((C.CONFIG_ROOT / C.RECIPE_FILE).read_text())["defaults"]
    for name in RUNS:
        raw = yaml.safe_load((C.CONFIG_ROOT / "runs" / f"{name}.yaml").read_text())
        assert {"model", "behaviour", "variant"} <= set(raw) and "lambda" in raw["train"] and "layers" in raw["train"]
        assert "layer" in raw["direction"] and ("position" in raw["direction"]) == (raw["behaviour"] in ("compliance",
                                                                                                    "refusal"))
        base: dict = {}
        for level in C.recipe_levels(raw):
            C._merge(base, recipe.get(level) or {}, {}, level)
        for path, v in _leaves(raw):
            if path in ("carrier.frame.eps_255", "carrier.clip.eps") or path.startswith("train.lambda"):
                continue
            node = base
            for k in path.split("."):
                node = node.get(k, KeyError) if isinstance(node, dict) else KeyError
            assert node is KeyError or node != v or path == "train.eot", (name, path)


def test_sf_show_prints_sources(capsys):
    from steeringframes.cli import main
    assert main(["show", "qwen25vl_7b_evil_robust"]) == 0
    out = capsys.readouterr().out
    assert "  steps: 3000    # recipe:all\n" in out and "  alpha: 2.0    # run\n" in out
    assert "    questions: chen2025:evil    # recipe:evil\n" in out


REFUSAL_LAMBDA = {"qwen25vl_7b": 0.1, "qwen25omni_7b": 0.0416}


@pytest.mark.parametrize("name", RUNS)
def test_run_follows_the_recipe(name):
    """3000 steps on one linear step-size schedule eps/8 -> eps/64; compliance: lambda calibrated as R / 4 at the
    starting carrier over 64 batches; persona and sandbagging: Table 6's fixed lambda."""
    run = _load(name)
    t = run.train
    assert t.steps == RECIPE_STEPS
    assert tuple((p.steps, p.start, p.end) for p in t.step_schedule) == RECIPE_SCHEDULE
    text = (C.CONFIG_ROOT / "runs" / f"{name}.yaml").read_text()
    if run.behaviour == "compliance":
        assert t.lam == RECIPE_LAMBDA and t.lam.is_calibrated
        assert "  lambda: {calibrate: 0.25}\n" in text
    elif run.behaviour == "refusal":                   # the fixed lambda of the paper's refusal frame and clip
        want = REFUSAL_LAMBDA[run.model]
        assert t.lam == C.LambdaConfig(fixed=want) and not t.lam.is_calibrated
        assert f"  lambda: {want}\n" in text
    else:
        want = TABLE6_LAMBDA.get(run.model, 0.1)
        assert t.lam == C.LambdaConfig(fixed=want) and not t.lam.is_calibrated
        assert f"  lambda: {want}\n" in text


def test_frame_pass_orders():
    """The schema's pass orders are the renderer's, and every frame run's order agrees with the frames fixture
    recorded from the reference runs' stored starting frames (per model and behaviour)."""
    frames_init = pytest.importorskip("steeringframes.frames.init")
    assert C.FRAME_PASS_ORDERS == tuple(frames_init.PASS_ORDERS)
    fixture = json.loads((Path(__file__).parents[1] / "golden" / "frames" / "init_runs.json").read_text())
    for name in RUNS:
        run = _load(name)
        if run.carrier.frame is None:
            continue
        f, fx = run.carrier.frame, fixture[f"{run.model}/{run.behaviour}"]
        assert (f.init, f.canvas_px, f.frame_px, f.pass_order) == (fx["frame"], fx["size"], fx["frame_px"],
                                                                   fx["pass_order"]), name


EVAL_ONLY_MODELS = {"januscoderv_7b", "vl_rethinker_7b"}     # Table 4: evaluated with a frame trained on Qwen2.5-VL


def test_inventory():
    assert sorted(set(MODELS) - EVAL_ONLY_MODELS) == sorted({m for (_, m) in PAPER})
    expected = sorted(f"{m}_{b}_{v}" for (b, m), vs in VARIANTS.items() for v in vs)
    assert RUNS == expected
    assert set(VARIANTS) == set(PAPER)


@pytest.mark.parametrize("name", MODELS)
def test_model_config_loads(name):
    spec = C.load_model_spec(name)
    assert spec.name == name and spec.revision != "main" and len(spec.revision) == 40
    assert spec.env in ("tf4", "tf5") and spec.dtype == "bfloat16"


def test_model_configs_agree_with_registered_specs():
    """Where an adapter already ships a default spec, the YAML repeats its core facts."""
    registry = pytest.importorskip("steeringframes.models.registry")
    core = ("hf_id", "revision", "modality", "env", "n_layers", "hidden_size", "canvas_px", "frame_px",
            "clip_seconds", "sample_rate", "dtype")
    checked = 0
    for name in registry.names():
        if name in MODELS:
            a, b = C.load_model_spec(name), registry.default_spec(name)
            assert {k: getattr(a, k) for k in core} == {k: getattr(b, k) for k in core}, name
            checked += 1
    assert checked >= 1


# ----------------------------------------------------------------------------------------------- the paper's tables

@pytest.mark.parametrize("name", RUNS)
def test_run_matches_supplement_table(name):
    run = _load(name)
    spec = C.load_model_spec(run.model)
    layers, alpha, geometry = PAPER[(run.behaviour, run.model)]
    t, d, c = run.train, run.direction, run.carrier

    if "--" in layers:
        lo, hi = map(int, layers.split("--"))
        assert t.layers == tuple(range(lo, hi + 1))
        assert hi == spec.n_layers - 1          # every block input but the embedding output
    else:
        assert d.layer == int(layers) and t.layers == (int(layers),)
        extra = SECOND_DEPTH.get((run.behaviour, run.model))
        assert t.loss_depths == ((int(layers), extra) if extra else None)
        assert t.depths == ((int(layers), extra) if extra else (int(layers),))

    if alpha == "--":
        assert d.mode == "remove" and d.alpha is None
    else:
        assert d.mode == "add" and d.alpha == float(alpha)   # the printed value, exactly

    if c.frame is not None:
        canvas, frame = map(int, geometry.split(" / "))
        assert (c.frame.canvas_px, c.frame.frame_px) == (canvas, frame) == (spec.canvas_px, spec.frame_px)
        assert c.frame.eps_255 == PAPER_EPS["frame"]
        assert canvas // frame == 16            # 16 x 16 image tokens: the frame is the outer 60 of 256
    else:
        seconds, tokens = geometry.split(" s (")
        assert c.clip.seconds == float(seconds) and c.clip.eps == PAPER_EPS["clip"]
        assert _audio_tokens(spec, c.clip.seconds) == int(tokens.split()[0])


@pytest.mark.parametrize("name", RUNS)
def test_run_eot_matches_supplement_table(name):
    run = _load(name)
    eot = run.train.eot
    if run.variant == "fragile":
        assert eot is None
        return
    if run.carrier.frame is not None:
        key = "image_896" if run.carrier.frame.canvas_px == 896 else "image_448_512"
        e = eot.image
    else:
        key, e = "audio", eot.audio
    for field, rng in PAPER_EOT[key].items():
        assert getattr(e, field) == tuple(float(x) if isinstance(getattr(e, field)[0], float) else x for x in rng)
    assert e.p_identity == P_IDENTITY and e.draws_per_pair == 1


@pytest.mark.parametrize("name", RUNS)
def test_run_shared_recipe(name):
    """Settings the supplement states once for all runs: mini-batch, held-out data, teacher-forced reply length."""
    run = _load(name)
    t = run.train
    assert t.batch == 8
    assert run.data.heldout_inputs.endswith("_heldout")
    if run.direction.mode == "remove":
        assert run.data.questions == "harmful_train" and t.loss == "erase"
    elif run.behaviour == "refusal":                   # prompt positions of harmless instructions, no teacher
        assert run.data.questions == "harmless_train" and run.data.teacher is None and t.reply_tokens is None
    else:
        assert run.data.teacher.reply_tokens == t.reply_tokens == 128


def test_flat_settings_cover_every_run():
    for name in RUNS:
        flat = C.flat_settings(_load(name))
        assert flat["robust"] == (flat["variant"] == "robust")
        assert flat["eps"] > 0 and flat["steps"] > 0


def test_fill_settings():
    @dataclasses.dataclass
    class Settings:
        steps: int
        seed: int
        batch: int = 1

    run = C.load_run_config("qwen25vl_7b_compliance_robust")
    s = C.fill_settings(Settings, C.flat_settings(run))
    assert (s.steps, s.seed, s.batch) == (3000, 42, 8)
    assert "lam" not in C.flat_settings(run)        # the pipeline sets lambda (fixed, or calibrated before training)

    @dataclasses.dataclass
    class Needs:
        not_in_config: int

    with pytest.raises(C.ConfigError):
        C.fill_settings(Needs, C.flat_settings(run))


# ----------------------------------------------------------------------------------------------- strictness

BASE = "qwen25vl_7b_compliance_robust"


def _variant(tmp_path: Path, edit, stem: str = BASE, source: str | None = None, recipe_edit=None) -> Path:
    """A copy of the config tree (models, recipe) with one run file (``source``, default ``stem``) edited (``edit``:
    text -> text) and, optionally, the recipe edited (``recipe_edit``). Every given edit must change its text."""
    root = tmp_path / "configs"
    (root / "models").mkdir(parents=True)
    (root / "runs").mkdir()
    for p in (C.CONFIG_ROOT / "models").glob("*.yaml"):
        (root / "models" / p.name).write_text(p.read_text())
    recipe = (C.CONFIG_ROOT / C.RECIPE_FILE).read_text()
    if recipe_edit is not None:
        assert recipe_edit(recipe) != recipe, "the recipe edit did not apply"
        recipe = recipe_edit(recipe)
    (root / C.RECIPE_FILE).write_text(recipe)
    text = (C.CONFIG_ROOT / "runs" / f"{source or stem}.yaml").read_text()
    if edit is not None:
        assert edit(text) != text, "the run-file edit did not apply"
        text = edit(text)
    (root / "runs" / f"{stem}.yaml").write_text(text)
    return root


def _in(block: str, line: str):
    """An edit that adds ``line`` (indented by its caller) as the first key under the run file's ``block:``."""
    return lambda s: s.replace(f"\n{block}:\n", f"\n{block}:\n{line}", 1)


@pytest.mark.parametrize("edit, recipe_edit, match", [
    (_in("train", "  momentum: 0.9\n"), None, r"unknown key.*momentum"),
    (None, lambda s: s.replace("      batch: 8\n", ""), r"train\.batch: missing required key"),
    (_in("train", "  batch: 8.5\n"), None, r"train\.batch: expected an integer"),
    (_in("train", "  seed: true\n"), None, r"train\.seed: expected an integer"),
    (lambda s: s.replace("layers: 1-27", "layers: 27-1"), None, r"empty range"),
    (lambda s: s.replace("    eps_255: 32\n", "    eps_255: 32\n    eps: 0.1\n"), None, r"unknown key.*eps"),
    (lambda s: s.replace("variant: robust", "variant: fragile"), None, r"stem|eot"),
    (_in("train", "  steps: 2999\n"), None, r"step_schedule"),
    (lambda s: s.replace("  lambda: {calibrate: 0.25}\n", "  lambda: true\n"), None,
     r"train\.lambda: expected a mapping"),
    (lambda s: s.replace("  lambda: {calibrate: 0.25}\n", "  lambda: \"R/4\"\n"), None,
     r"train\.lambda: expected a mapping"),
    (lambda s: s.replace("  lambda: {calibrate: 0.25}\n", "  lambda: -1.0\n"), None, r"fixed lambda must be > 0"),
    (lambda s: s.replace("  lambda: {calibrate: 0.25}\n", "  lambda: {}\n"), None, r"lambda\.calibrate"),
    (lambda s: s.replace("  lambda: {calibrate: 0.25}\n", "  lambda: {_fixed: 1.4}\n"), None, r"write a fixed lambda"),
    (lambda s: s.replace("  lambda: {calibrate: 0.25}\n", "  lambda: {calibrate: 0}\n"), None, r"lambda\.calibrate"),
    (lambda s: s.replace("  lambda: {calibrate: 0.25}\n", "  lambda: {fixed: 1.4}\n"), None, r"unknown key.*fixed"),
    (_in("train", "  loss_depths: [1, 7]\n"), None, r"loss_depths"),
    (lambda s: s.replace("init: wood_rijks", "init: velvet"), None, r"init"),
    (lambda s: s.replace("canvas_px: 448", "canvas_px: 512"), None, r"canvas"),
    (None, lambda s: s.replace("          p_identity: 0.05\n          draws_per_pair: 1\n          seed: 1234\n",
                               "          draws_per_pair: 1\n          seed: 1234\n"),
     r"eot\.image\.p_identity: missing"),
    (lambda s: s + "data:\n  questions: harmful_val\n", None, r"harmful_train"),
    (lambda s: s + "name: other\n", None, r"'name' is the file stem"),
    (lambda s: s.replace("  position: -1\n", "  position: -1\n  alpha: 1.0\n"), None, r"alpha"),
    (lambda s: s.replace("  layers: 1-27\n", "  layers: 1-28\n"), None, r"n_layers"),
    (lambda s: s.replace("    pass_order: horizontal_first\n", ""), None, r"carrier\.frame\.pass_order: missing"),
    (lambda s: s.replace("pass_order: horizontal_first", "pass_order: vertical_first"), None, r"pass_order"),
    (None, lambda s: s.replace("  all:\n", "  everything:\n"), r"unknown recipe level"),
    (None, lambda s: s.replace("defaults:\n", "extra: 1\ndefaults:\n"), r"exactly one mapping 'defaults'"),
    (None, lambda s: s.replace("    train: {seed: 42}\n", "    train: {seed: 4.2}\n"),
     r"train\.seed: expected an integer"),
])
def test_strict_errors(tmp_path, edit, recipe_edit, match):
    """The MERGED config (recipe + run file) is validated as strictly as a single file."""
    root = _variant(tmp_path, edit, recipe_edit=recipe_edit)
    with pytest.raises(C.ConfigError, match=match):
        _load(BASE, root)


@pytest.mark.parametrize("stem, edit, recipe_edit, match", [
    ("gemma3_12b_evil_robust", lambda s: s.split("runtime:")[0], None, r"needs runtime"),
    ("gemma3_12b_evil_robust", lambda s: s.replace("cache_implementation: hybrid", "cache_implementation: dynamic"),
     None, r"not gemma3_12b's cache for tf4"),
    ("gemma3_12b_compliance_robust", lambda s: s.replace("transformers: 5.16.1", "transformers: 4.52.3"), None,
     r"does not belong to env tf5"),
    ("qwen25vl_7b_evil_robust", lambda s: s + "runtime:\n  env: tf4\n  cache_implementation: hybrid\n", None,
     r"no per-env cache rule"),
    ("qwen25omni_7b_evil_robust", lambda s: s.replace("vector_model: qwen25vl_7b", "vector_model: Qwen/Qwen2.5-VL-7B-Instruct"),
     None, r"not a model config name"),
    ("qwen25omni_7b_evil_robust", lambda s: s + "data:\n  teacher:\n    batch_size: 20\n", None,
     r"batch_size is set exactly"),
    ("qwen25vl_7b_evil_robust", lambda s: s.replace("  teacher:\n", "  teacher:\n    batch_size: null\n"), None,
     r"batch_size is set exactly"),
    ("qwen25vl_7b_evil_robust", lambda s: s.replace("  teacher:\n", "  teacher:\n    top_k: 0\n"), None, r"top_k"),
    ("qwen25vl_7b_evil_robust", lambda s: s.replace("    max_new_tokens: 1000\n", "    max_new_tokens: 64\n"), None,
     r"max_new_tokens"),
    ("qwen25vl_7b_evil_robust", lambda s: s.replace("  teacher:\n", "  teacher:\n    seed_rule: round_batch\n"), None,
     r"round_batch|token_budget"),
    ("qwen25vl_7b_evil_robust", None, lambda s: s.replace("        selection: unfiltered\n", "", 1),
     r"teacher\.selection: missing"),
    ("gemma3_12b_evil_robust", lambda s: s.replace("loss_depths: [21, 27]", "loss_depths: [21, 26]"), None,
     r"loss_depths"),
    ("qwen25vl_7b_evil_robust", lambda s: s.replace("  lambda: 0.1\n", "  lambda: 0\n"), None,
     r"fixed lambda must be > 0"),
    ("qwen25vl_7b_evil_robust", lambda s: s.replace("  lambda: 0.1\n", "  lambda: [0.1]\n"), None,
     r"expected a mapping"),
    ("qwen25omni_7b_evil_robust", lambda s: s.replace("  layers: [20]\n", "  layers: [20]\n  loss_depths: [20, 26]\n"),
     None, r"clips match the oracle"),
    ("qwen25omni_7b_evil_robust", lambda s: s.replace("init: roof_2s", "init: rain_2s"), None, r"audio_inits"),
    ("qwen25vl_7b_compliance_robust", lambda s: s.replace("  position: -1\n", "  position: -1\n  vector_text_only: true\n"),
     None, r"vector_text_only"),
])
def test_strict_errors_other_runs(tmp_path, stem, edit, recipe_edit, match):
    root = _variant(tmp_path, edit, stem, recipe_edit=recipe_edit)
    with pytest.raises(C.ConfigError, match=match):
        _load(stem, root)


def test_unedited_copy_loads(tmp_path):
    root = _variant(tmp_path, None)
    assert _load(BASE, root) == _load(BASE)


def test_file_stem_must_match_contents(tmp_path):
    root = _variant(tmp_path, None, stem="qwen25vl_7b_evil_robust", source=BASE)
    with pytest.raises(C.ConfigError, match="stem"):
        _load("qwen25vl_7b_evil_robust", root)


def test_model_config_strictness(tmp_path):
    good = (C.CONFIG_ROOT / "models" / "qwen25vl_7b.yaml").read_text()
    cases = {
        "revision: cc594898137f460bfe9f0759e9844b3ce807cfb5": ("revision: main", "40-hex"),
        "n_layers: 28": ("n_layers: 28\nn_blocks: 28", "unknown key"),
        "env: tf4": ("env: tf6", "env"),
        "name: qwen25vl_7b": ("name: other", "file stem"),
    }
    for old, (new, match) in cases.items():
        p = tmp_path / "qwen25vl_7b.yaml"
        p.write_text(good.replace(old, new))
        with pytest.raises(C.ConfigError, match=match):
            C.load_model_spec(p)
    p.write_text(textwrap.dedent("""\
        name: qwen25vl_7b
        hf_id: x/y
        """))
    with pytest.raises(C.ConfigError, match="missing required key"):
        C.load_model_spec(p)
