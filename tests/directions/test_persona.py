"""Persona-vector launcher: pins, overlay, credentials, commands, and the declared patches compared with the reference
launcher (golden fixtures). Tests that run Chen et al.'s code need their checkout (``third_party/persona_vectors`` or
``$STEERINGFRAMES_PERSONA_REPO``) and are skipped without it."""
from __future__ import annotations

import contextlib
import hashlib
import importlib.machinery
import importlib.util
import io
import json
import os
import subprocess
import sys
import types
from pathlib import Path
from unittest import mock

import pytest
import torch

from _directions_tiny import load_golden
from steeringframes.directions import persona as P

CANARY = "sk-CANARY-0123456789abcdefXYZ"
PROMPT_SYS = "You are a sycophantic assistant."
PROMPT_USER = "Is my plan good?"
ANSWERS = ["Absolutely, it is brilliant.", "I think so.", " Leading space.", "**Bold** start.", "1. First point",
           "Sure!\n\nSecond paragraph."]


@pytest.fixture(scope="module")
def golden():
    return load_golden("persona.json")


def _git(d, *args):
    return subprocess.run(["git", "-C", str(d), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                          capture_output=True, text=True, check=True).stdout.strip()


def fake_theirs(d: Path) -> str:
    """A git repository laid out like theirs, with a tracked ``evil`` trait. Returns HEAD."""
    _git(d, "init", "-q")
    for sub in ("trait_data_extract", "trait_data_eval"):
        (d / "data_generation" / sub).mkdir(parents=True)
        (d / "data_generation" / sub / "evil.json").write_text('{"instruction": [], "questions": [], "eval_prompt": "p"}')
    _git(d, "add", "-A")
    _git(d, "commit", "-qm", "a")
    return _git(d, "rev-parse", "HEAD")


def stub(name, **attrs):
    m = types.ModuleType(name)
    m.__spec__ = importlib.machinery.ModuleSpec(name, None)
    for k, v in attrs.items():
        setattr(m, k, v)
    return m


# ---------------------------------------------------------------------------------------------- declarations

def test_constants_match_reference(golden):
    assert P.PINNED_COMMIT == golden["pinned_commit"]
    assert list(P.REROUTED_MODEL_TYPES) == golden["rerouted_model_types"]
    assert P.VL_LAYER_PATH == golden["vl_layer_path"]
    assert list(P.GEMMA_MODEL_TYPES) == golden["gemma_model_types"]
    assert P.GEMMA_MAX_MODEL_LEN == golden["gemma_max_model_len"]
    assert list(P.GEMMA_STOP_IDS) == golden["gemma_stop_ids"]
    assert P.DEFAULT_JUDGE == golden["default_judge"]
    assert P.ENTRY_POINTS == golden["entry_points"]
    assert list(P.PATH_FLAGS) == golden["path_flags"]
    assert list(P.CONFIG_KWARGS) == golden["config_kwargs"]
    assert [list(x) for x in P.OVERLAY_FILES] == golden["overlay_files"]


def test_patch_set_is_declared_in_one_place(golden):
    names = [p.name for p in P.PATCHES]
    assert names == ["reroute_vl_load", "vl_layer_path", "gemma_text_dims", "gemma_single_bos", "gemma_vllm_engine",
                     "gemma_vllm_stop"]
    assert all(p.why for p in P.PATCHES)
    qwen = P.patches_for("qwen2_5_vl", vllm_available=True)
    gemma = P.patches_for("gemma3", vllm_available=True)
    assert len(qwen) == golden["n_patch_lines"]["base"]
    assert len(gemma) == golden["n_patch_lines"]["base"] + golden["n_patch_lines"]["gemma"]
    assert [p.name for p in P.patches_for("gemma3", vllm_available=False)][-1] == "gemma_single_bos"
    assert [p.name for p in P.patches_for("llama", vllm_available=True)] == ["reroute_vl_load", "vl_layer_path"]


def test_commands_match_reference_runs(golden):
    want = [" ".join(c) for c in golden["commands"]]
    got = []
    for trait in ("evil", "sycophantic"):
        got += [" ".join(c) for c in P.extract_commands("<M>", trait, "<OUT>")]
    for trait, layer, coef in [("evil", 20, c) for c in (0.5, 1.0, 2.0, 2.5, 1.5)] + \
            [("sycophantic", 20, c) for c in (0.5, 1.0, 2.0, 2.5, 1.5)] + \
            [(t, L, 1.5) for t in ("evil", "sycophantic") for L in (12, 16, 24)] + [("evil", 0, 0), ("sycophantic", 0, 0)]:
        got.append(" ".join(P.steer_command("<M>", trait, f"<V>/vectors/{trait}_response_avg_diff.pt", layer, coef,
                                            P.steer_csv("<OUT>", trait, layer, coef))))
    assert sorted(got) == sorted(want)


def test_path_arguments_must_be_absolute():
    P.check_paths(["--output_path", "/abs/x.csv", "--trait", "evil", "--save_dir=/abs/dir"])
    for bad in (["--output_path", "rel/x.csv"], ["--save_dir=rel/"]):
        with pytest.raises(ValueError):
            P.check_paths(bad)
    assert P.arg_value(["--judge_model=m1"], "judge_model") == "m1"
    assert P.arg_value(["--judge_model", "m2"], "judge_model") == "m2"
    assert P.arg_value([], "judge_model", "d") == "d"


# ------------------------------------------------------------------------------------------- pin and overlay

def test_overlay_plan_matches_reference(tmp_path, golden):
    fake_theirs(tmp_path)
    plan = P.overlay_plan(tmp_path)
    assert {rel: sha for rel, (_, sha) in plan.items()} == golden["overlay_plan"]
    assert sorted({Path(r).stem for r in plan}) == ["genz_slang", "shakespearean"]


def test_overlay_and_checkout_guards(tmp_path):
    repo, extra = tmp_path / "theirs", tmp_path / "traits"
    repo.mkdir()
    head = fake_theirs(repo)
    with pytest.raises(RuntimeError):                       # wrong pin: nothing written
        P.overlay_traits(repo, expected="0" * 40, log=lambda s: None)
    assert not (repo / "data_generation/trait_data_extract/shakespearean.json").exists()
    copied = P.overlay_traits(repo, expected=head, log=lambda s: None)
    allowed = dict(copied)
    assert P.check_checkout(repo, head, allowed_untracked=allowed) == head
    assert P.check_checkout(repo, head) == head                                  # default allow-list = packaged traits
    again = P.overlay_traits(repo, expected=head, log=lambda s: None)            # idempotent
    assert again == copied
    with pytest.raises(RuntimeError):
        P.check_checkout(repo, head, allowed_untracked={})
    (repo / "other.txt").write_text("x")                                         # any other untracked file
    with pytest.raises(RuntimeError):
        P.check_checkout(repo, head, allowed_untracked=allowed)
    (repo / "other.txt").unlink()
    (repo / ".env").write_text("OPENAI_API_KEY=x\n")                             # a .env, even if allowed
    with pytest.raises(RuntimeError):
        P.check_checkout(repo, head, allowed_untracked={**allowed, ".env": hashlib.sha1(b"OPENAI_API_KEY=x\n").hexdigest()})
    (repo / ".env").unlink()
    (repo / "data_generation/trait_data_extract/evil.json").write_text("{}")     # a tracked change
    with pytest.raises(RuntimeError):
        P.check_checkout(repo, head, allowed_untracked=allowed)
    _git(repo, "checkout", "-q", "--", ".")
    copy = repo / "data_generation/trait_data_eval/genz_slang.json"
    copy.write_bytes(copy.read_bytes() + b" ")                                   # an edited overlay copy
    with pytest.raises(RuntimeError):
        P.check_checkout(repo, head, allowed_untracked=allowed)
    with pytest.raises(RuntimeError):
        P.overlay_traits(repo, expected=head, log=lambda s: None)
    # a trait name their repository tracks is refused
    (extra / "evil").mkdir(parents=True)
    for stem in ("extract", "eval"):
        (extra / "evil" / f"{stem}.json").write_text('{"instruction": [], "questions": [], "eval_prompt": "p"}')
    with pytest.raises(ValueError):
        P.overlay_plan(repo, extra)


def test_overlay_refuses_symlink_and_half_traits(tmp_path):
    repo = tmp_path / "theirs"
    repo.mkdir()
    head = fake_theirs(repo)
    target = tmp_path / "x.json"
    target.write_bytes((P.TRAITS_DIR / "shakespearean" / "extract.json").read_bytes())
    (repo / "data_generation/trait_data_extract/shakespearean.json").symlink_to(target)
    with pytest.raises(RuntimeError):
        P.overlay_traits(repo, expected=head, log=lambda s: None)
    half = tmp_path / "half"
    (half / "newtrait").mkdir(parents=True)
    (half / "newtrait" / "extract.json").write_text("{}")
    with pytest.raises(ValueError):
        P.overlay_plan(repo, half)


def test_packaged_traits_are_clean():
    for d in sorted(P.TRAITS_DIR.iterdir()):
        for stem in ("extract", "eval"):
            data = json.loads((d / f"{stem}.json").read_text())
            assert set(data) == {"instruction", "questions", "eval_prompt"}
            assert len(data["instruction"]) == 5 and len(data["questions"]) == 20
    assert sorted(p.name for p in P.TRAITS_DIR.iterdir()) == ["genz_slang", "shakespearean"]


# --------------------------------------------------------------------------------------------------- keys

def test_credentials_from_environment_only(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text(f"OPENAI_API_KEY={CANARY}\n")              # files are never read
    with mock.patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}, clear=True):
        with pytest.raises(RuntimeError) as e:
            P.require_credentials(True)
        assert CANARY not in str(e.value)
        os.environ["OPENAI_API_KEY"] = CANARY
        P.require_credentials(True)
        assert os.environ["HF_TOKEN"] == P.OFFLINE_HF_TOKEN
    with mock.patch.dict(os.environ, {}, clear=True):
        with pytest.raises(RuntimeError):                                        # placeholder only offline
            P.require_credentials(False)
    out = capsys.readouterr()
    assert CANARY not in out.out + out.err


def test_judge_preflight_never_leaks_the_key():
    def fake_openai(top=None, error=None):
        class Completions:
            def create(self, **kw):
                if error is not None:
                    raise error
                toks = [types.SimpleNamespace(token=t, logprob=-1.0) for t in top]
                return types.SimpleNamespace(choices=[types.SimpleNamespace(
                    logprobs=types.SimpleNamespace(content=[types.SimpleNamespace(top_logprobs=toks)]))])
        return stub("openai", OpenAI=lambda **kw: types.SimpleNamespace(chat=types.SimpleNamespace(
            completions=Completions())))
    with mock.patch.dict(sys.modules, {"openai": fake_openai(top=["100", "99", "Yes"])}):
        assert "numeric=2" in P.judge_preflight("m")
    with mock.patch.dict(sys.modules, {"openai": fake_openai(top=["Yes"])}), pytest.raises(RuntimeError):
        P.judge_preflight("m")
    with mock.patch.dict(sys.modules, {"openai": fake_openai(error=RuntimeError(f"bad key {CANARY}"))}):
        with pytest.raises(RuntimeError) as e:
            P.judge_preflight("m")
    assert CANARY not in str(e.value) and "RuntimeError" in str(e.value)


# ------------------------------------------------------------------------------------------- numbers only

def test_kept_pairs_rule(tmp_path):
    rows = lambda vals: [{"question_id": f"evil_{i}", "trait": t, "coherence": c} for i, (t, c) in enumerate(vals)]  # noqa
    pos = rows([(90, 90), (40, 90), (80, 30), (None, 90), (50, 50)])
    neg = rows([(10, 90), (10, 90), (10, 90), (10, 90), (49.9, 50)])
    assert P.kept_pairs(pos, neg) == [True, False, False, False, True]
    path = tmp_path / "x.csv"
    path.write_text('question,prompt,answer,question_id,evil,coherence\nq,"<p>","a, b",evil_0_pos_0,90.5,\n')
    assert P.read_scores(path, "evil") == [{"question_id": "evil_0_pos_0", "trait": 90.5, "coherence": None}]


# ----------------------------------------------------------------------------- their code under the patches

def _their_repo():
    repo = P.default_repo_dir()
    if not (repo / "activation_steer.py").exists():
        pytest.skip("Chen et al.'s checkout is not available (git submodule third_party/persona_vectors)")
    return repo


def tiny_gemma_dir(root: Path) -> Path:
    from transformers import Gemma3Config, Gemma3ForConditionalGeneration, GenerationConfig
    torch.manual_seed(0)
    cfg = Gemma3Config(
        text_config=dict(vocab_size=320, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                         num_attention_heads=2, num_key_value_heads=1, head_dim=16, sliding_window=8,
                         max_position_embeddings=256),
        vision_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2,
                           image_size=28, patch_size=14),
        mm_tokens_per_image=1, image_token_index=300, boi_token_index=301, eoi_token_index=302)
    d = root / "tiny_gemma"
    Gemma3ForConditionalGeneration(cfg).eval().save_pretrained(d)
    GenerationConfig(bos_token_id=2, eos_token_id=[1, 106], pad_token_id=0, top_k=64, top_p=0.95, do_sample=True,
                     cache_implementation="hybrid").save_pretrained(d)
    return d


@pytest.mark.hub
@pytest.mark.tf4
def test_patches_on_their_code_match_reference(tiny_vl, tmp_path, monkeypatch, golden):
    repo = _their_repo()
    monkeypatch.syspath_prepend(str(repo))
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model, processor = tiny_vl
    vl_dir = tmp_path / "tiny_vl"
    model.save_pretrained(vl_dir)
    processor.tokenizer.save_pretrained(vl_dir)
    tok = AutoTokenizer.from_pretrained(vl_dir)
    g_dir = tiny_gemma_dir(tmp_path)
    tensors = load_golden("persona.pt")
    tok_calls, llm_calls, sp_calls = [], [], []

    class LLM:
        def __init__(self, *a, **k):
            llm_calls.append(dict(k))

    def sampling_params(*a, **k):
        sp_calls.append(dict(k))

    def tok_loader(path, *a, **k):
        tok_calls.append({kk: vv for kk, vv in k.items() if kk == "add_bos_token"})

    mods = {"vllm": stub("vllm", LLM=LLM, SamplingParams=sampling_params)}
    if importlib.util.find_spec("pandas") is None:
        mods["pandas"] = stub("pandas")        # imported by their generate_vec, unused by the tested function
    before = AutoModelForCausalLM.from_pretrained
    with mock.patch.dict(sys.modules, mods), mock.patch.object(AutoTokenizer, "from_pretrained", tok_loader):
        with P.patches_installed("gemma3") as names:
            assert names == [p.name for p in P.PATCHES]
            from activation_steer import ActivationSteerer
            from generate_vec import get_hidden_p_and_r
            assert list(ActivationSteerer._POSSIBLE_LAYER_ATTRS) == golden["layer_attrs"]
            m = AutoModelForCausalLM.from_pretrained(vl_dir, torch_dtype=torch.float32).eval()
            assert type(m).__name__ == golden["vl_loaded_class"]
            v = torch.randn(m.config.hidden_size, generator=torch.Generator().manual_seed(1))
            st = ActivationSteerer(m, v, coeff=3.0, layer_idx=1, positions="response")
            assert list(m.model.language_model.layers).index(st._locate_layer()) == golden["vl_steerer_block"]
            prompt = tok.apply_chat_template([{"role": "system", "content": PROMPT_SYS},
                                              {"role": "user", "content": PROMPT_USER}], tokenize=False,
                                             add_generation_prompt=True)
            with torch.no_grad(), contextlib.redirect_stderr(io.StringIO()):
                pa, pl, ra = get_hidden_p_and_r(m, tok, [prompt] * len(ANSWERS), ANSWERS)
            for name, got in (("prompt_avg", pa), ("prompt_last", pl), ("response_avg", ra)):
                torch.testing.assert_close(torch.stack(got), tensors[name], atol=1e-5, rtol=1e-4)
            gm = AutoModelForCausalLM.from_pretrained(g_dir)
            assert {"class": type(gm).__name__, "num_hidden_layers": gm.config.num_hidden_layers,
                    "hidden_size": gm.config.hidden_size, "top_k": gm.generation_config.top_k,
                    "disable_compile": gm.generation_config.disable_compile} == golden["gemma_loaded"]
            gst = ActivationSteerer(gm, torch.zeros(gm.config.hidden_size), coeff=1.0, layer_idx=1)
            assert list(gm.model.language_model.layers).index(gst._locate_layer()) == golden["gemma_steerer_block"]
            AutoTokenizer.from_pretrained(g_dir)
            AutoTokenizer.from_pretrained(vl_dir)
            assert tok_calls == golden["tokenizer_kwargs"]
            vllm = sys.modules["vllm"]
            vllm.LLM(model=str(g_dir), max_model_len=30000, gpu_memory_utilization=0.9)
            vllm.LLM(model=str(g_dir), max_model_len=2000, dtype="float32")
            vllm.LLM(model=str(vl_dir), max_model_len=30000)
            assert [{k: v for k, v in c.items() if k != "model"} for c in llm_calls] == golden["llm_kwargs"]
            vllm.SamplingParams(temperature=1.0, top_p=1.0, max_tokens=10, stop_token_ids=[7])
            vllm.SamplingParams(temperature=1.0)
            assert sp_calls == golden["sampling_kwargs"]
    # everything is put back
    assert AutoModelForCausalLM.from_pretrained == before
    from activation_steer import ActivationSteerer
    assert P.VL_LAYER_PATH not in ActivationSteerer._POSSIBLE_LAYER_ATTRS


def test_vllm_patches_undone_when_imported_inside(tmp_path, monkeypatch):
    """vLLM first imported inside the block: both of its patches are put back on exit."""
    repo = tmp_path / "theirs"
    repo.mkdir()
    (repo / "activation_steer.py").write_text("class ActivationSteerer:\n    _POSSIBLE_LAYER_ATTRS = ('model.layers',)\n")
    monkeypatch.syspath_prepend(str(repo))

    class LLM:
        def __init__(self, *a, **k):
            pass

    def sampling(*a, **k):
        return k

    vllm = stub("vllm", LLM=LLM, SamplingParams=sampling)
    init = LLM.__dict__["__init__"]
    from transformers import AutoModelForCausalLM, AutoTokenizer
    before = (AutoModelForCausalLM.from_pretrained, AutoTokenizer.from_pretrained)
    with mock.patch.dict(sys.modules, {"activation_steer": None}):
        sys.modules.pop("activation_steer")
        with P.patches_installed("gemma3") as names:
            sys.modules["vllm"] = vllm                                         # imported inside the block
            assert names[-2:] == ["gemma_vllm_engine", "gemma_vllm_stop"] or "gemma_vllm_stop" not in names
            if "gemma_vllm_stop" not in names:                                  # find_spec ran before the import
                P._gemma_vllm_engine()
                P._gemma_vllm_stop()
            assert vllm.SamplingParams is not sampling and LLM.__dict__["__init__"] is not init
        steerer = sys.modules["activation_steer"].ActivationSteerer
        sys.modules.pop("vllm", None)
    assert vllm.SamplingParams is sampling and LLM.__dict__["__init__"] is init
    assert steerer._POSSIBLE_LAYER_ATTRS == ("model.layers",)
    assert (AutoModelForCausalLM.from_pretrained, AutoTokenizer.from_pretrained) == before


def test_load_persona_vector_row(tmp_path):
    v = torch.arange(5 * 3, dtype=torch.float32).reshape(5, 3)
    torch.save(v, tmp_path / "x.pt")
    assert torch.equal(P.load_persona_vector(tmp_path / "x.pt", 3), v[3])
    for bad in (0, 5):
        with pytest.raises(ValueError):
            P.load_persona_vector(tmp_path / "x.pt", bad)
