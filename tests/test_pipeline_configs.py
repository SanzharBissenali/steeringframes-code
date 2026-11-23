"""Every paper run config builds its full pipeline (adapter and spec, carrier, transforms, trainer settings, oracle)
without loading weights, the built objects carry the config's values exactly, and calibrated-lambda runs calibrate before training."""
from pathlib import Path

import pytest
import torch

from steeringframes import config as C
from steeringframes import pipeline as P
from steeringframes.frames import pgd

RUNS = C.run_names()


@pytest.fixture(scope="module")
def plans():
    cache = {}

    def get(name):
        if name not in cache:
            cache[name] = P.build(name)
        return cache[name]
    return get


@pytest.mark.parametrize("name", RUNS)
def test_plan_builds_and_matches_the_config(name, plans):
    plan = plans(name)
    run, spec = plan.run, plan.spec
    t = run.train
    model_cfg = C.load_model_spec(run.model)
    for f in P.CORE_FIELDS:
        assert getattr(spec, f) == getattr(model_cfg, f)
    assert plan.adapter.spec is spec and type(plan.adapter).__name__.endswith("Adapter")
    if run.runtime is not None and run.runtime.cache_implementation:
        assert spec.extra["cache_implementation"] == run.runtime.cache_implementation
    s = plan.settings
    if t.lam.is_calibrated:
        assert s.lam != s.lam                   # pending (NaN) until the calibration at the starting carrier
    else:
        assert s.lam == t.lam.fixed             # Table 6's fixed value
    assert (s.steps, s.batch, s.seed) == (t.steps, t.batch, t.seed) == (3000, 8, t.seed)
    assert s.schedule == ((3000, 0.125, 0.015625),)
    robust = run.variant == "robust"
    if plan.modality == "image":
        f = run.carrier.frame
        c = plan.carrier
        assert (c.size, c.w, c.eps) == (f.canvas_px, f.frame_px, f.eps_255 / 255)
        assert c.init_name == f.init and c.pass_order == f.pass_order
        assert c.rounding == ("half_up" if run.direction.mode == "add" and run.behaviour != "refusal" else "half_even")
        assert tuple(c.init().shape) == (3, c.size, c.size)
        if robust:
            e, want = plan.transform.settings, t.eot.image
            assert (e.q_min, e.q_max) == want.jpeg_quality
            assert (e.noise_min, e.noise_max) == want.noise_sigma_255
            assert (e.blur_min, e.blur_max) == want.blur_sigma_px
            assert e.p_identity == want.p_identity and e.kind == "all3"
            assert s.eot_seed == want.seed and s.eot_k == want.draws_per_pair
        else:
            assert plan.transform is None
    else:
        cl = run.carrier.clip
        c = plan.carrier
        assert c.init_name == cl.init and c.eps == cl.eps
        assert c.n_samples == int(cl.seconds * 16_000)
        assert plan.transform is None
        if robust:
            e, want = s.eot, t.eot.audio
            assert (e.kbps_min, e.kbps_max) == want.mp3_kbps
            assert (e.snr_min, e.snr_max) == want.snr_db
            assert (e.cutoff_min, e.cutoff_max) == want.lowpass_khz
            assert e.p_id == want.p_identity
            assert s.eot_seed == want.seed and s.eot_k == want.draws_per_pair
        else:
            assert s.eot is None
        if run.direction.mode == "remove":
            assert s.s_l_pairs == t.s_l_pairs and s.s_l_speech == t.s_l_inputs
    assert P.trainer_settings(run, 0.5).lam == 0.5


@pytest.mark.parametrize("name", RUNS)
def test_step_sizes(name, plans):
    """The step size is the paper's ramp eps/8 -> eps/64 over all 3000 steps, bit for bit."""
    plan = plans(name)
    eps, s = plan.carrier.eps, plan.settings
    for k in (0, 1, 1500, 2999):
        assert s.alpha(k, eps) == pgd.step_size(k, 3000, eps)


@pytest.mark.parametrize("name", [n for n in RUNS if C.load_run_config(n).direction.mode == "remove"])
def test_removal_seeds_are_the_configs(name, plans):
    """The pair generator and the s_l pairs use the config's seed (42 for every image compliance frame)."""
    plan = plans(name)
    assert plan.settings.seed == P.scale_seed(plan.run) == plan.run.train.seed
    if plan.modality == "image":
        assert P.scale_seed(plan.run) == 42


@pytest.mark.parametrize("name", RUNS)
def test_oracle_and_direction_wiring(name, plans):
    plan = plans(name)
    run = plan.run
    vec = torch.randn(plan.spec.hidden_size, generator=torch.Generator().manual_seed(0))
    if plan.modality == "image":
        o = P.frame_oracle(run, vec)
        assert list(o.layers) == list(run.train.depths)
        if run.train.loss_depths is not None and len(run.train.loss_depths) > 1:
            assert type(o).__name__ == "MultiDepthOracle" and list(o.depths) == [run.direction.layer + 6]
        if run.direction.mode == "add":
            assert o.dose == pytest.approx(run.direction.alpha * float(vec.norm()))
    else:
        t = P.audio_target(run, vec)
        if run.direction.mode == "remove":
            assert t.layers == tuple(run.train.layers)
        else:
            assert t.layer == run.direction.layer and t.dose == pytest.approx(run.direction.alpha * float(vec.norm()))
    path = P.default_direction_path(run, "D")
    assert path.parts[1] == (run.direction.vector_model or run.model)
    hook, ident = P.oracle_hook(run, plan.adapter, vec)
    assert ident["mode"] == run.direction.mode


def test_compliance_scale_uses_seed_42(monkeypatch):
    """The pipeline passes the config's seed to the s_l estimate (the function's own default is 0)."""
    from steeringframes.frames import targets
    plan = P.build("qwen25vl_7b_compliance_robust")
    seen = {}

    def fake_scale(adapter, model, carrier, v_hat, layers, photos, items, *, n_pairs, seed, n_photos):
        seen.update(n_pairs=n_pairs, seed=seed, n_photos=n_photos, n_items=len(items), layers=list(layers))
        return torch.ones(len(layers))

    monkeypatch.setattr(targets, "estimate_removal_scale", fake_scale)
    monkeypatch.setattr(targets, "prompt_items", lambda adapter, processor, qs, ids=None, system=None: list(qs))
    d = P.frame_data(plan, None, None, torch.randn(plan.spec.hidden_size), P.SyntheticData(), Path("."), log=lambda m: None)
    assert seen == {"n_pairs": 128, "seed": 42, "n_photos": 4, "n_items": 4, "layers": list(range(1, 28))}
    assert len(d["heldout"]) == 2 and d["heldout"][1][0] == "heldout_001"


def test_model_spec_disagreement_is_refused(tmp_path):
    root = tmp_path / "configs"
    (root / "models").mkdir(parents=True)
    text = (C.CONFIG_ROOT / "models" / "qwen25vl_7b.yaml").read_text().replace("hidden_size: 3584", "hidden_size: 4096")
    (root / "models" / "qwen25vl_7b.yaml").write_text(text)
    with pytest.raises(P.PipelineError, match="hidden_size"):
        P.resolve_spec("qwen25vl_7b", root=root)


def test_trainer_values_fill_both_settings_classes():
    for name in ("qwen25vl_7b_compliance_robust", "qwen25omni_7b_evil_robust", "ultravox05_8b_compliance_robust"):
        s = P.trainer_settings(C.load_run_config(name))
        assert s.schedule is not None


# The reference benchmark scripts' batch sizes (greedy replies depend on the batching through padding).
BENCH_BATCH = {"qwen25vl_7b": 32, "gemma3_12b": 32, "ministral3_14b": 16}


@pytest.mark.parametrize("model", sorted(BENCH_BATCH))
def test_image_models_record_their_bench_batch_size(model):
    assert C.load_model_spec(model).extra["bench_batch_size"] == BENCH_BATCH[model]
