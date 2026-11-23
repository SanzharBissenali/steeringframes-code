"""The Ultravox adapter's pinned spec and registration (no Hub access, no weights)."""
import pytest

from steeringframes import config as C
from steeringframes.interfaces import ModelAdapter
from steeringframes.models import names
from steeringframes.models import ultravox as U

CORE = ("hf_id", "revision", "modality", "env", "n_layers", "hidden_size", "canvas_px", "frame_px", "clip_seconds",
        "sample_rate", "dtype")


def test_spec_matches_the_model_config():
    yaml_spec = C.load_model_spec("ultravox05_8b")
    assert {k: getattr(yaml_spec, k) for k in CORE} == {k: getattr(U.SPEC, k) for k in CORE}
    assert yaml_spec.extra["text_model"]["revision"] == U.LLAMA_REVISION
    assert yaml_spec.extra["feature_extractor"]["revision"] == U.WHISPER_REVISION
    assert yaml_spec.extra["audio_tokens_by_seconds"] == {5: U.tokens_for_samples(80000), 8: U.tokens_for_samples(128000)}
    assert list(yaml_spec.extra["eos_token_ids"]) == list(U.EOS_IDS) and yaml_spec.extra["pad_token_id"] == U.PAD_ID


def test_adapter_satisfies_the_protocol():
    assert isinstance(U.UltravoxAdapter(), ModelAdapter)


def test_run_configs_name_shipped_inits():
    for run in ("ultravox05_8b_compliance_robust", "ultravox05_8b_sycophancy_robust", "ultravox05_8b_evil_robust"):
        cfg = C.load_run_config(run)
        clip = U.init_clip(cfg.carrier.clip.init, cfg.carrier.clip.eps)
        assert clip.n_samples == round(cfg.carrier.clip.seconds * U.SAMPLE_RATE)


def test_registered():
    if "ultravox05_8b" not in names():
        pytest.skip("the registry entry for ultravox05_8b is not added yet")
    from steeringframes.models import default_spec, get_adapter
    assert isinstance(get_adapter("ultravox05_8b"), U.UltravoxAdapter) and default_spec("ultravox05_8b") == U.SPEC
