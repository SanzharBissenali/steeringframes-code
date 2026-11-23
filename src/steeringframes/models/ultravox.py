"""Ultravox v0.5 on Llama-3.1-8B-Instruct: the paper's second audio model (transformers 4.52.x, the ``tf4`` extra).

The model is Ultravox's own remote code (``trust_remote_code``; the three code files are pinned by sha1 in
``REMOTE_CODE_SHA1`` and refused otherwise): a Whisper-large-v3-turbo encoder, a projector that stacks 8 encoder
positions per language-model token (SwiGLU, RMSNorms), and the Llama-3.1-8B-Instruct language model, which the
Ultravox checkpoint does not hold: it is loaded from its own (gated) repository at a pinned revision and frozen.

Audio input path (``ultravox_processing.py`` and ``ultravox_model.py`` at the pinned revision):
  1. The processor takes ONE prompt and ONE waveform per call (its text path refuses batches). The feature extractor
     is Whisper-large-v3-turbo's (128 mel bins, hop 160, n_fft 400, dither 0), called without the 30 s padding: the
     waveform is zero-padded to a multiple of 160 samples, ``log10(clamp(mel, 1e-10))`` is floored at ``max - 8`` with
     ONE max per waveform, then ``(x + 4) / 4``. ``F = N / 160`` frames, ``ceil(F / 16)`` audio tokens (encoder stride
     2 x stack factor 8).
  2. The chat template is rendered to text, split at ``<|audio|>``; the audio positions are filled with
     ``<|eot_id|>`` (id 128009) and the audio embeddings are written into the token embeddings BY INDEX, starting at
     ``audio_token_start_idx``.
  3. A batch is built by Ultravox's own collator: left padding with ``<|eot_id|>``, features right-padded with zeros.

Frame alignment. With an arbitrary length, a row's audio embeddings depend on the padding of the batch it is in (the
last encoder position reads a padded frame when F is odd, and the projector stacks padded encoder positions when
ceil(F / 2) is not a multiple of 8). Every waveform is therefore zero-padded on the right to a multiple of
``ALIGN = 16 x 160 = 2,560`` samples (at most 0.16 s of silence after the audio), in training and in generation alike.
Then F is a multiple of 16, a row is independent of its batch, and the clip's gradient never reaches a padded frame.
An 8 s clip (128,000 samples) is exactly 50 audio tokens; the 5 s compliance clip is 32 (80,000 samples -> 81,920).

Token ids. :meth:`UltravoxAdapter.prompt_ids` builds the processor's ids without its audio path and marks the audio
positions with ``AUDIO_SENTINEL`` = 128256 (``<|audio|>``'s id, one past the language model's embedding table, so it
can never be a real token); :meth:`UltravoxAdapter.forward_inputs` maps the block back to 128009 and passes its start
and length, so every forward sees exactly the processor's ids.

Prompts: one user turn ``"<|audio|>\\n" + question`` (the audio, a newline, then the question) and no system message:
the Llama-3.1 template adds its default system block ("Cutting Knowledge Date: December 2023 / Today Date: 26 Jul
2024"). A prompt may also be a pair ``(context, question)``: a text-only user turn ``context`` before the audio turn
(the SyPr layout).

Decoding: Ultravox's generation config sets no decoding default; the paper's runs decode greedily with repetition
penalty 1.0, or sample (temperature 1, top-p 1, NO top-k, repetition penalty 1.0) through ``CRNSampler`` with one
random stream per row. EOS ``[128001, 128008, 128009]``, pad 128009, bos 128000.

The initial sounds of the Ultravox clips (``chime_5s``, ``chime_8s``) are the 2 s chime tiled: see
:func:`tiled_chime`; they are shipped in ``assets/audio_inits`` and listed in ``MANIFEST_ultravox.json``.
"""
from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from steeringframes.audio import inits
from steeringframes.audio.clip import AudioClip
from steeringframes.interfaces import ModelSpec
from steeringframes.models.qwen25omni import CRNSampler, row_seed

HF_ID = "fixie-ai/ultravox-v0_5-llama-3_1-8b"
REVISION = "0af98d142de21a4d91e12afa50152c8cde1eff5e"
LLAMA_ID = "meta-llama/Llama-3.1-8B-Instruct"                    # gated: accept its licence and set HF_TOKEN
LLAMA_REVISION = "0e9e39f249a16976918f6564b8830bc894c89659"
WHISPER_ID = "openai/whisper-large-v3-turbo"                     # the feature extractor (configs only)
WHISPER_REVISION = "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"
REMOTE_CODE_SHA1 = {"ultravox_config.py": "d3dd69126958f33db32d19524dec3e7f5367b502",
                    "ultravox_model.py": "52382e42ea1401c80d34b634a16d13b4a695dd40",
                    "ultravox_processing.py": "5c293143f351ca97e932828201d92cb21d8fc54f"}

SAMPLE_RATE = 16_000
HOP = 160
FRAMES_PER_TOKEN = 16                     # encoder stride 2 x projector stack factor 8
ALIGN = HOP * FRAMES_PER_TOKEN            # 2,560 samples
MAX_FRAMES = 3000                         # one encoder window (30 s); longer audio would be split into chunks
MAX_SAMPLES = HOP * MAX_FRAMES
LOG_FLOOR, CLAMP_RANGE = 1e-10, 8.0
AUDIO_TOKEN = "<|audio|>"
AUDIO_SENTINEL = 128256                   # <|audio|>'s id = the config's audio_token_index (never embedded)
AUDIO_REPLACEMENT_ID = 128009             # what the processor writes at the audio positions (<|eot_id|>)
EOS_IDS = (128001, 128008, 128009)        # <|end_of_text|>, <|eom_id|>, <|eot_id|>
PAD_ID, BOS_ID = 128009, 128000
FIRST_SPECIAL = 128000                    # Llama-3.1: ids >= 128000 are special tokens
CONTROL_STRINGS = (AUDIO_TOKEN, "<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>")
PROMPT_TAIL = (128009, 128006, 78191, 128007, 271)   # <|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n
FEATURES = dict(feature_size=128, sampling_rate=SAMPLE_RATE, hop_length=HOP, n_fft=400, padding_value=0.0, dither=0.0)
STACK_FACTOR = 8
CLIP_SECONDS = {"chime_5s": 5, "chime_8s": 8}         # the Ultravox inits: compliance 5 s, personas 8 s

SPEC = ModelSpec(name="ultravox05_8b", hf_id=HF_ID, revision=REVISION, modality="audio", env="tf4", n_layers=32,
                 hidden_size=4096, clip_seconds=8.0, sample_rate=SAMPLE_RATE, dtype="bfloat16",
                 extra={"trust_remote_code": True,
                        "text_model": {"hf_id": LLAMA_ID, "revision": LLAMA_REVISION, "gated": True},
                        "feature_extractor": {"hf_id": WHISPER_ID, "revision": WHISPER_REVISION},
                        "audio_tokens_by_seconds": {5: 32, 8: 50}, "eos_token_ids": list(EOS_IDS),
                        "pad_token_id": PAD_ID})
ULTRAVOX05_8B = SPEC

Prompt = str | tuple[str, str]           # a question, or (context turn, question): see the module docstring


# ----------------------------------------------------------------------------------------------- counts

def aligned_samples(n_samples: int) -> int:
    """``N`` rounded up to a multiple of ``ALIGN``; refuses audio longer than one 30 s encoder window."""
    n = int(n_samples)
    if n < 1:
        raise ValueError(f"{n} samples")
    a = -(-n // ALIGN) * ALIGN
    if a > MAX_SAMPLES:
        raise ValueError(f"{n} samples align to {a} > {MAX_SAMPLES}: longer than one 30 s encoder window")
    return a


def frame_align(wave: torch.Tensor | np.ndarray) -> torch.Tensor | np.ndarray:
    """The waveform zero-padded on the right to ``aligned_samples(N)`` (differentiable for a tensor)."""
    n = int(wave.shape[0])
    pad = aligned_samples(n) - n
    if torch.is_tensor(wave):
        return torch.nn.functional.pad(wave, (0, pad))
    return np.pad(np.asarray(wave, np.float32), (0, pad))


def n_frames(n_samples: int) -> int:
    """F: the mel frames of an N-sample waveform after alignment."""
    return aligned_samples(n_samples) // HOP


def n_audio_tokens(frames: int) -> int:
    """The processor's audio token count for F frames: ``ceil(F / 16)``."""
    if int(frames) < 1:
        raise ValueError(f"{frames} frames")
    return -(-int(frames) // FRAMES_PER_TOKEN)


def tokens_for_samples(n_samples: int) -> int:
    return n_audio_tokens(n_frames(n_samples))


# ----------------------------------------------------------------------------------------------- features

def default_mel_filters() -> np.ndarray:
    """The (201, 128) slaney mel filter bank of the pinned feature extractor (built without any file)."""
    from transformers import WhisperFeatureExtractor
    return WhisperFeatureExtractor(**{k: v for k, v in FEATURES.items() if k != "dither"}).mel_filters


class LogMel:
    """Differentiable Whisper features of one FRAME-ALIGNED waveform, ``(128, F)``: equal to the processor's
    ``audio_values`` bitwise on CPU float32 (float64 in -> float64 out, for gradient checks). Zero gradient only at
    the two floors (``1e-10`` and ``max - 8``); the max is over this waveform's own frames, so a loud clip moves the
    floor of the speech after it."""

    def __init__(self, mel_filters: np.ndarray | None = None, n_fft: int = 400, hop: int = HOP):
        filters = default_mel_filters() if mel_filters is None else mel_filters
        self.mel_filters = torch.from_numpy(np.asarray(filters)).to(torch.float32)      # (201, 128)
        self.window = torch.hann_window(n_fft)
        self.n_fft, self.hop = n_fft, hop

    def __call__(self, wave: torch.Tensor) -> torch.Tensor:
        if wave.dim() != 1:
            raise ValueError(f"a 1-D waveform expected, got shape {tuple(wave.shape)}")
        n = wave.shape[0]
        a = aligned_samples(n)
        dtype = torch.float64 if wave.dtype == torch.float64 else torch.float32
        x = torch.nn.functional.pad(wave.to(dtype), (0, a - n)).unsqueeze(0)
        stft = torch.stft(x, self.n_fft, self.hop, window=self.window.to(x.device, dtype), return_complex=True)
        power = stft[..., :-1].abs() ** 2
        mel = self.mel_filters.to(x.device, dtype).T @ power
        log_spec = torch.clamp(mel, min=LOG_FLOOR).log10()
        top = log_spec.max(dim=2, keepdim=True)[0].max(dim=1, keepdim=True)[0]
        log_spec = torch.maximum(log_spec, top - CLAMP_RANGE)
        return ((log_spec + 4.0) / 4.0)[0]


# ----------------------------------------------------------------------------------------------- decoding

@dataclass(frozen=True)
class Decoding:
    """Generation settings. ``temperature`` None: greedy; otherwise sampling through ``CRNSampler`` (one seed per
    row). Defaults are the paper's Ultravox runs: no top-k, no repetition penalty, at least one new token."""

    max_new_tokens: int
    temperature: float | None = None
    top_k: int = 0
    repetition_penalty: float = 1.0
    min_new_tokens: int = 1

    def generation_config(self):
        from transformers import GenerationConfig
        common = dict(max_new_tokens=self.max_new_tokens, min_new_tokens=self.min_new_tokens,
                      repetition_penalty=self.repetition_penalty, eos_token_id=list(EOS_IDS), pad_token_id=PAD_ID,
                      bos_token_id=BOS_ID)
        if self.temperature is None:
            return GenerationConfig(do_sample=False, **common)
        return GenerationConfig(do_sample=True, temperature=self.temperature, top_p=1.0, top_k=self.top_k, **common)


def teacher_decoding(max_new_tokens: int = 128) -> Decoding:
    """The persona teacher's sampling on Ultravox: temperature 1, top-p 1, no top-k, repetition penalty 1.0."""
    return Decoding(max_new_tokens=max_new_tokens, temperature=1.0)


# ----------------------------------------------------------------------------------------------- remote code

def _sha1(path: str | Path) -> str:
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()


def check_remote_code(revision: str = REVISION) -> None:
    """Refuse Ultravox remote code whose bytes are not the pinned ones (it is executed)."""
    from huggingface_hub import hf_hub_download
    got = {name: _sha1(hf_hub_download(HF_ID, name, revision=revision)) for name in REMOTE_CODE_SHA1}
    if got != REMOTE_CODE_SHA1:
        raise RuntimeError(f"Ultravox remote code differs from the pinned files: {got}")


def remote_class(ref: str, revision: str = REVISION) -> Any:
    """A class of Ultravox's remote code, e.g. ``"ultravox_model.UltravoxModel"`` (checked by sha1 first)."""
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    check_remote_code(revision)
    return get_class_from_dynamic_module(ref, HF_ID, revision=revision)


def config_dict(revision: str = REVISION) -> dict:
    """The snapshot's ``config.json``."""
    from huggingface_hub import hf_hub_download
    return json.loads(Path(hf_hub_download(HF_ID, "config.json", revision=revision)).read_text())


_CONFIG_DROP = ("architectures", "auto_map", "custom_pipelines", "transformers_version", "model_type", "_name_or_path")


def build_config(cfg: dict, revision: str = REVISION) -> Any:
    """An ``UltravoxConfig`` from a config dict (Hub metadata keys dropped), sdpa attention throughout."""
    config = remote_class("ultravox_config.UltravoxConfig", revision)(
        **{k: v for k, v in cfg.items() if k not in _CONFIG_DROP})
    for sub in (config.text_config, config.audio_config):
        sub._attn_implementation = "sdpa"
    return config


def check_model(model: Any) -> None:
    """Refuse a model whose audio geometry differs from what this adapter assumes."""
    if type(model).__name__ != "UltravoxModel":
        raise RuntimeError(f"expected UltravoxModel, got {type(model).__name__}")
    cfg, tower, proj = model.config, model.audio_tower, model.multi_modal_projector
    bad = []
    if getattr(cfg, "audio_token_index", None) != AUDIO_SENTINEL:
        bad.append("audio_token_index")
    if cfg.audio_config.num_mel_bins != 128 or tower.max_context_length != MAX_FRAMES:
        bad.append("mel bins / encoder window")
    if (tower.conv1.stride[0], tower.conv2.stride[0], tower.conv1.padding[0], tower.conv2.padding[0]) != (1, 2, 1, 1):
        bad.append("encoder conv geometry")
    if getattr(tower, "audio_streaming_mask", None) is not None:
        bad.append("an audio streaming mask")
    if cfg.stack_factor != STACK_FACTOR or proj._pad_and_stack.stack_factor != STACK_FACTOR:
        bad.append("stack factor")
    lm = model.language_model
    if lm.config.vocab_size != AUDIO_SENTINEL:
        bad.append("vocabulary size (the audio sentinel must be one past it)")
    if lm.lm_head.weight.data_ptr() == lm.model.embed_tokens.weight.data_ptr():
        bad.append("tied lm_head")
    if bad:
        raise RuntimeError("unexpected Ultravox geometry: " + ", ".join(bad))


def _safetensors_keys(files: Sequence[Path]) -> dict[str, Path]:
    from safetensors import safe_open
    keys: dict[str, Path] = {}
    for f in files:
        with safe_open(str(f), framework="pt") as h:
            keys.update({k: Path(f) for k in h.keys()})
    return keys


def check_weights(model: Any, ultravox_file: str | Path, llama_dir: str | Path) -> None:
    """Refuse a model that was not fully loaded from its two checkpoints: no tensor on the meta device; the Ultravox
    file's keys are exactly the model's audio-tower and projector keys; the language model's keys are exactly the
    Llama checkpoint's; and spot tensors (embedding, head, final norm, first / last block, first audio convolution,
    every projector matrix) equal the checkpoint bytes."""
    from safetensors import safe_open
    sd = model.state_dict()
    on_meta = [k for k, v in sd.items() if v.device.type == "meta"]
    if on_meta:
        raise RuntimeError(f"{len(on_meta)} tensors were never loaded, e.g. {on_meta[:2]}")
    own = _safetensors_keys([Path(ultravox_file)])
    lm_keys = {k for k in sd if k.startswith("language_model.")}
    if set(own) != set(sd) - lm_keys:
        raise RuntimeError(f"{ultravox_file}: keys differ from the model's audio tower + projector keys")
    d = Path(llama_dir)
    index = d / "model.safetensors.index.json"
    files = (sorted({d / f for f in json.loads(index.read_text())["weight_map"].values()}) if index.is_file()
             else [d / "model.safetensors"])
    lm_file = _safetensors_keys(files)
    if {"language_model." + k for k in lm_file} != lm_keys:
        raise RuntimeError(f"the language model's keys differ from {llama_dir}'s checkpoint")
    last = len(model.language_model.model.layers) - 1
    spots = [(f"language_model.{k}", k, lm_file[k]) for k in (
        "model.embed_tokens.weight", "lm_head.weight", "model.norm.weight", "model.layers.0.self_attn.q_proj.weight",
        f"model.layers.{last}.mlp.down_proj.weight")]
    spots += [(k, k, own[k]) for k in sorted(own) if k.startswith("multi_modal_projector.")
              or k == "audio_tower.conv1.weight"]
    for name, key, path in spots:
        with safe_open(str(path), framework="pt") as h:
            ref = h.get_tensor(key)
        if not torch.equal(sd[name].detach().cpu(), ref.to(sd[name].dtype)):
            raise RuntimeError(f"{name} differs from the checkpoint's tensor")


# ----------------------------------------------------------------------------------------------- the adapter

class _StopForward(Exception):
    """Raised by the capture hook at the deepest requested block to end the forward there."""


class UltravoxAdapter:
    """``ModelAdapter`` for Ultravox v0.5 (Llama-3.1-8B)."""

    supports_context_turn = True              # render() accepts (context, question) pairs (the SyPr layout)

    def __init__(self, spec: ModelSpec = SPEC):
        self.spec = spec
        self.logmel = LogMel()

    @property
    def clip_samples(self) -> int:
        """The clip length in samples (8 s by default; a 5 s compliance clip passes ``clip_seconds=5.0``)."""
        return int(round(float(self.spec.clip_seconds) * SAMPLE_RATE))

    @staticmethod
    def teacher_decoding(max_new_tokens: int = 128) -> Decoding:
        """The persona teacher's sampling on this model (:func:`teacher_decoding`)."""
        return teacher_decoding(max_new_tokens)

    # -------------------------------------------------------------------------------------------- loading

    def load_processor(self) -> Any:
        """Ultravox's processor with its feature extractor pinned: the remote ``UltravoxProcessor`` around the
        Ultravox tokenizer (left padding, pad ``<|eot_id|>``) and Whisper-large-v3-turbo's feature extractor at
        ``WHISPER_REVISION`` (the processor's own ``from_pretrained`` would resolve the extractor at the latest
        revision). Refuses settings that :class:`LogMel` and the prompt code do not reproduce."""
        from transformers import AutoTokenizer, WhisperFeatureExtractor
        cls = remote_class("ultravox_processing.UltravoxProcessor", self.spec.revision)
        fe = WhisperFeatureExtractor.from_pretrained(WHISPER_ID, revision=WHISPER_REVISION)
        tok = AutoTokenizer.from_pretrained(self.spec.hf_id, revision=self.spec.revision)
        tok.padding_side = "left"
        tok.pad_token = tok.eos_token
        proc = cls(audio_processor=fe, tokenizer=tok, stack_factor=STACK_FACTOR)
        self.check_processor(proc)
        return proc

    def check_processor(self, proc: Any) -> None:
        fe, tok = proc.audio_processor, proc.tokenizer
        got = {k: getattr(fe, k) for k in FEATURES}
        if got != FEATURES or getattr(fe, "do_normalize", False) or not np.array_equal(
                np.asarray(fe.mel_filters, np.float32), self.logmel.mel_filters.numpy()):
            raise RuntimeError(f"feature extractor settings {got} differ from {FEATURES}")
        settings = (proc.audio_padding, proc.encoder_ds_factor, proc.stack_factor, proc.audio_placeholder,
                    proc.audio_context_size, proc.audio_token_replacement)
        if settings != ("longest", 2, STACK_FACTOR, AUDIO_TOKEN, MAX_FRAMES, "<|eot_id|>"):
            raise RuntimeError(f"unexpected processor settings {settings}")
        ids = [tok.convert_tokens_to_ids(t) for t in ("<|begin_of_text|>", "<|eot_id|>", AUDIO_TOKEN)]
        if ids != [BOS_ID, AUDIO_REPLACEMENT_ID, AUDIO_SENTINEL] or tok.padding_side != "left" \
                or tok.pad_token_id != PAD_ID:
            raise RuntimeError(f"unexpected tokenizer ids / padding: {ids}, {tok.padding_side}, {tok.pad_token_id}")

    def load(self, device: str = "cuda:0", *, ultravox_dir: str | Path | None = None,
             llama_dir: str | Path | None = None) -> tuple[Any, Any]:
        """The model in ``spec.dtype`` on ONE device (sdpa, eval, frozen) and its processor.

        The Ultravox checkpoint holds only the audio tower and the projector; its remote code loads the language model
        itself from ``text_model_id``, which is pointed at the pinned Llama-3.1 snapshot directory (downloaded once;
        gated), so the language model cannot come from another revision. ``ultravox_dir`` / ``llama_dir``: local
        copies instead of the Hub snapshots. The remote code ignores every missing ``audio_tower.*`` and
        ``language_model.*`` weight, so the key sets are checked here (:func:`check_weights`)."""
        from huggingface_hub import hf_hub_download, snapshot_download
        if llama_dir is None:
            llama_dir = snapshot_download(LLAMA_ID, revision=LLAMA_REVISION, allow_patterns=["*.json", "*.safetensors"])
        if ultravox_dir is None:
            src, kw = self.spec.hf_id, {"revision": self.spec.revision}
            cfg = config_dict(self.spec.revision)
            weights = hf_hub_download(self.spec.hf_id, "model.safetensors", revision=self.spec.revision)
        else:
            src, kw = str(ultravox_dir), {}
            cfg = json.loads((Path(ultravox_dir) / "config.json").read_text())
            weights = Path(ultravox_dir) / "model.safetensors"
        if cfg.get("audio_model_id") is not None:
            raise RuntimeError("the audio tower must come from the Ultravox checkpoint")
        cfg["text_model_id"] = str(llama_dir)
        config = build_config(cfg, self.spec.revision)
        model_cls = remote_class("ultravox_model.UltravoxModel", self.spec.revision)
        model, info = model_cls.from_pretrained(
            src, config=config, torch_dtype=getattr(torch, self.spec.dtype), device_map={"": device},
            attn_implementation="sdpa", output_loading_info=True, **kw)
        bad = {k: v for k, v in info.items() if v}
        if bad:
            raise RuntimeError(f"loading Ultravox: {[(k, sorted(map(str, v))[:3]) for k, v in bad.items()]}")
        model.eval().requires_grad_(False)
        check_weights(model, weights, llama_dir)
        check_model(model)
        if (len(self.blocks(model)), model.config.text_config.hidden_size) != (self.spec.n_layers,
                                                                               self.spec.hidden_size):
            raise RuntimeError("the language model's depth / width differ from the spec")
        return model, self.load_processor()

    # -------------------------------------------------------------------------------------------- structure

    def blocks(self, model: Any) -> Sequence[torch.nn.Module]:
        layers = getattr(getattr(getattr(model, "language_model", None), "model", None), "layers", None)
        if (not isinstance(layers, torch.nn.ModuleList) or len(layers) == 0
                or type(layers[0]).__name__ != "LlamaDecoderLayer"):
            raise RuntimeError("no LlamaDecoderLayer list at model.language_model.model.layers")
        return layers

    def residual_writes(self, model: Any) -> Sequence[torch.nn.Module]:
        """The token embedding, then each block's attention and MLP. NOTE: Ultravox calls the embedding's ``forward``
        directly, so a forward hook on the embedding never fires; only the attention and MLP writes can be hooked."""
        out: list[torch.nn.Module] = [model.language_model.model.embed_tokens]
        for block in self.blocks(model):
            out += [block.self_attn, block.mlp]
        return out

    # -------------------------------------------------------------------------------------------- prompts

    @staticmethod
    def _check_text(*texts: str) -> None:
        for t in texts:
            if any(c in t for c in CONTROL_STRINGS):
                raise ValueError("a prompt holds an audio placeholder or a Llama-3.1 control string")

    @classmethod
    def messages(cls, prompt: Prompt, system: str | None = None) -> list[dict]:
        """One user turn ``<|audio|>\\n<question>`` (a pair puts a text-only user turn first); a system turn only if
        given (else the template adds its default system block)."""
        context, question = prompt if isinstance(prompt, tuple) else (None, prompt)
        cls._check_text(question, *(() if context is None else (context,)))
        turns = [{"role": "system", "content": system}] if system is not None else []
        if context is not None:
            turns.append({"role": "user", "content": context})
        return turns + [{"role": "user", "content": AUDIO_TOKEN + "\n" + question}]

    def render(self, processor: Any, prompt: Prompt, system: str | None = None) -> str:
        text = processor.tokenizer.apply_chat_template(self.messages(prompt, system), tokenize=False,
                                                       add_generation_prompt=True)
        if text.count(AUDIO_TOKEN) != 1:
            raise ValueError("the rendered prompt must hold exactly one <|audio|>")
        return text

    def prompt_ids(self, processor: Any, prompt: Prompt, n_samples: int, system: str | None = None) -> list[int]:
        """The processor's ``input_ids`` for an ``n_samples`` waveform, the audio positions set to ``AUDIO_SENTINEL``:
        the rendered text split at ``<|audio|>``, each piece tokenized without special tokens (as the processor
        does), the placeholder replaced by ``ceil(F / 16)`` sentinels."""
        before, after = self.render(processor, prompt, system).split(AUDIO_TOKEN)
        parts = processor.tokenizer([before, after], add_special_tokens=False)["input_ids"]
        ids = list(parts[0]) + [AUDIO_SENTINEL] * tokens_for_samples(n_samples) + list(parts[1])
        if tuple(ids[-len(PROMPT_TAIL):]) != PROMPT_TAIL or any(
                t >= FIRST_SPECIAL for t in parts[1][:-len(PROMPT_TAIL)]):
            raise RuntimeError("the prompt does not end in the assistant header, or the question holds special ids")
        return ids

    def encode(self, processor: Any, question: Prompt, *, system: str | None = None,
               reply_ids: Sequence[int] | None = None, n_samples: int | None = None) -> dict[str, torch.Tensor]:
        """Token ids of one turn for an ``n_samples`` waveform (default: the clip alone). The number of audio tokens
        depends on the length, so pass ``n_samples = len(compose(clip, speech))``. ``reply_ids`` are appended for
        teacher forcing.

        Returns ``input_ids`` / ``attention_mask`` (1, seq), ``media_mask`` (seq,) at the audio positions,
        ``post_media_mask`` (seq,) at every position after the audio block and ``reply_mask`` (seq,) at the last
        prompt token and every appended reply token."""
        ids = self.prompt_ids(processor, question, self.clip_samples if n_samples is None else n_samples, system)
        n_prompt = len(ids)
        if reply_ids is not None:
            ids = ids + [int(t) for t in reply_ids]
        input_ids = torch.tensor([ids], dtype=torch.long)
        is_audio = input_ids[0] == AUDIO_SENTINEL
        last = int(is_audio.nonzero(as_tuple=True)[0].max())
        return {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids), "media_mask": is_audio,
                "post_media_mask": torch.arange(len(ids)) > last,
                "reply_mask": torch.arange(len(ids)) >= n_prompt - 1}

    # -------------------------------------------------------------------------------------------- forward

    def media_inputs(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Waveform ``(T,)`` in [-1, 1] -> ``audio_values (1, 128, F)`` of the aligned waveform (differentiable) and
        ``audio_lens (1,)``."""
        feats = self.logmel(x)
        return {"audio_values": feats.unsqueeze(0),
                "audio_lens": torch.tensor([feats.shape[-1]], dtype=torch.long, device=feats.device)}

    def forward_inputs(self, model: Any, text: dict[str, torch.Tensor], media: dict[str, torch.Tensor]
                       ) -> dict[str, torch.Tensor]:
        """The forward keywords of ONE unpadded sequence: the sentinel block mapped back to ``<|eot_id|>``, its start
        and length, ``audio_lens = F``, one audio item. Refuses a missing or split block, or a token count that is not
        ``ceil(F / 16)``."""
        device = next(model.parameters()).device
        ids = text["input_ids"].view(1, -1).to(device)
        feats = media["audio_values"]
        feats = (feats.unsqueeze(0) if feats.dim() == 2 else feats).to(device)
        if feats.dim() != 3 or feats.shape[:2] != (1, 128) or not 1 <= feats.shape[-1] <= MAX_FRAMES:
            raise ValueError(f"audio_values {tuple(feats.shape)}: want one (128, F) item, F <= {MAX_FRAMES}")
        pos = (ids[0] == AUDIO_SENTINEL).nonzero(as_tuple=True)[0]
        want = n_audio_tokens(feats.shape[-1])
        if pos.numel() != want or int(pos[-1] - pos[0]) + 1 != pos.numel():
            raise ValueError(f"{pos.numel()} audio positions (one block expected) for {want} audio tokens: encode() "
                             "needs n_samples = the waveform's length")
        real = ids.masked_fill(ids == AUDIO_SENTINEL, AUDIO_REPLACEMENT_ID)
        return {"input_ids": real, "attention_mask": torch.ones_like(real), "audio_values": feats,
                "audio_token_start_idx": pos[:1], "audio_token_len": torch.tensor([want], device=device),
                "audio_lens": torch.tensor([feats.shape[-1]], device=device),
                "audio_batch_size": torch.tensor([1], device=device)}

    def hidden_states(self, model: Any, text: dict[str, torch.Tensor], media: dict[str, torch.Tensor],
                      layers: Sequence[int]) -> dict[int, torch.Tensor]:
        """``{l: (seq, D)}`` residual stream at the INPUT of block ``l`` (0 = the token embeddings with the audio rows
        written in), one unpadded sequence, through the model's own forward. Pre-hooks capture each block's input; the
        one at the deepest layer stops the forward. Hooks registered earlier on the same blocks (a removal oracle) run
        first, so their effect is captured. Keeps the graph back to the waveform."""
        check_model(model)
        blocks = self.blocks(model)
        layers = sorted({int(l) for l in layers})
        if not layers or layers[0] < 0 or layers[-1] >= len(blocks):
            raise ValueError(f"layers {layers} outside 0..{len(blocks) - 1}")
        kw = self.forward_inputs(model, text, media)
        store: dict[int, torch.Tensor] = {}
        last = layers[-1]

        def make_grab(l: int):
            def grab(module, args, kwargs):
                store[l] = args[0] if args else kwargs["hidden_states"]
                if l == last:
                    raise _StopForward
            return grab

        handles = [blocks[l].register_forward_pre_hook(make_grab(l), with_kwargs=True) for l in layers]
        try:
            model(**kw, use_cache=False)
        except _StopForward:
            pass
        finally:
            for h in handles:
                h.remove()
        missing = [l for l in layers if l not in store]
        if missing:
            raise RuntimeError(f"the forward ended without reaching blocks {missing}")
        return {l: store[l][0] for l in layers}

    # -------------------------------------------------------------------------------------------- generation

    def processor_row(self, processor: Any, prompt: Prompt, wave: torch.Tensor | np.ndarray,
                      system: str | None = None) -> Any:
        """The REAL processor on one row: the rendered prompt and the frame-aligned float32 waveform."""
        x = wave.detach().cpu().numpy() if torch.is_tensor(wave) else np.asarray(wave)
        x = frame_align(np.ascontiguousarray(x, dtype=np.float32))
        return processor(text=self.render(processor, prompt, system), audio=x, sampling_rate=SAMPLE_RATE,
                         return_tensors="pt")

    def processor_batch(self, processor: Any, prompts: Sequence[Prompt], waves: Sequence[torch.Tensor],
                        system: str | None = None) -> dict[str, torch.Tensor]:
        """The REAL processor per row and Ultravox's own collator (left padding with ``<|eot_id|>``, features
        right-padded with zeros, start indices shifted by each row's padding)."""
        if len(prompts) != len(waves) or not prompts:
            raise ValueError(f"{len(prompts)} prompts, {len(waves)} waveforms")
        feats = []
        for p, w in zip(prompts, waves):
            out = self.processor_row(processor, p, w, system)
            if int(out["audio_batch_size"][0]) != 1:
                raise RuntimeError("one waveform per row must stay within one encoder window (30 s)")
            f = {k: out[k][0] for k in ("input_ids", "attention_mask")}
            f.update({k: out[k] for k in ("audio_values", "audio_lens", "audio_token_len", "audio_token_start_idx",
                                          "audio_batch_size")})
            feats.append(f)
        collator = sys.modules[type(processor).__module__].DataCollatorForSeq2SeqWithAudio(
            tokenizer=processor.tokenizer, padding=True)
        batch = dict(collator(feats))
        if batch.get("labels", 0) is None:
            del batch["labels"]
        return batch

    def generate_rows(self, model: Any, processor: Any, prompts: Sequence[Prompt], waves: Sequence[torch.Tensor],
                      decoding: Decoding, seeds: Sequence[int] | None = None, system: str | None = None
                      ) -> list[tuple[list[int], str, bool]]:
        """Replies for a batch through the real processor and collator: per row (generated ids up to and including the
        first EOS, text decoded without special tokens, finished). Sampling needs one seed per row (``row_seed``).
        Steering hooks, if any, are the caller's context."""
        from transformers import LogitsProcessorList
        check_model(model)
        device = next(model.parameters()).device
        batch = {k: v.to(device) for k, v in self.processor_batch(processor, prompts, waves, system).items()}
        extra = {}
        if decoding.temperature is not None:
            if seeds is None or len(seeds) != len(prompts):
                raise ValueError("sampling needs one seed per row")
            extra["logits_processor"] = LogitsProcessorList(
                [CRNSampler(seeds, decoding.temperature, decoding.top_k, device)])
        with torch.no_grad():
            out = model.generate(**batch, generation_config=decoding.generation_config(), use_model_defaults=False,
                                 use_cache=True, **extra)
        eos = set(EOS_IDS)
        rows = []
        for row in out[:, batch["input_ids"].shape[1]:].tolist():
            end = next((i + 1 for i, t in enumerate(row) if t in eos), None)
            ids = row[:end] if end is not None else row
            rows.append((ids, processor.tokenizer.decode(ids, skip_special_tokens=True), end is not None))
        return rows

    def generate_ids(self, model: Any, processor: Any, x: torch.Tensor | None, questions: Sequence[str], *,
                     max_new_tokens: int, system: str | None = None, sampling: dict[str, Any] | None = None,
                     seed: int | None = None) -> list[list[int]]:
        """Replies (ids up to and including the first EOS) to a left-padded batch, every row hearing ``x`` (``None``:
        the clip length of silence). Greedy unless ``sampling`` gives extra ``generate`` keywords; ``seed`` is passed
        to ``torch.manual_seed`` right before the call. For per-row random streams use ``generate_rows``."""
        check_model(model)
        wave = torch.zeros(self.clip_samples) if x is None else x
        device = next(model.parameters()).device
        batch = {k: v.to(device) for k, v in self.processor_batch(processor, questions, [wave] * len(questions),
                                                                     system).items()}
        gc = Decoding(max_new_tokens=max_new_tokens).generation_config()
        unused = gc.update(**(sampling or {}))
        if unused:
            raise ValueError(f"not generation settings: {sorted(unused)}")
        if seed is not None:
            torch.manual_seed(seed)
        with torch.no_grad():
            out = model.generate(**batch, generation_config=gc, use_model_defaults=False, use_cache=True)
        eos = set(EOS_IDS)
        replies = []
        for row in out[:, batch["input_ids"].shape[1]:].tolist():
            end = next((i + 1 for i, t in enumerate(row) if t in eos), len(row))
            replies.append(row[:end])
        return replies

    def generate(self, model: Any, processor: Any, x: torch.Tensor | None, question: str, *, max_new_tokens: int,
                 system: str | None = None) -> str:
        """Greedy reply to ``question`` after the waveform ``x`` (``None``: the clip length of silence)."""
        wave = torch.zeros(self.clip_samples) if x is None else x
        return self.generate_rows(model, processor, [question], [wave], Decoding(max_new_tokens=max_new_tokens),
                                  system=system)[0][1]


# ----------------------------------------------------------------------------------------------- the initial sounds

INIT_MANIFEST = "MANIFEST_ultravox.json"


def tiled_chime(seconds: int, chime_int16: np.ndarray | torch.Tensor | None = None) -> np.ndarray:
    """The Ultravox initial clip of ``seconds`` (5 or 8): the shipped 2 s chime's int16 samples repeated and cut to
    ``seconds * 16,000`` samples (repeats start at 0, 2, 4, ... s). The chime fades out after its last note, so a
    longer synthesis would end in digital silence, which passes no gradient through the log-mel floor; tiling keeps
    every second audible and the samples identical to the chime's."""
    if seconds not in CLIP_SECONDS.values():
        raise ValueError(f"no Ultravox init of {seconds} s")
    q = inits.load_init("chime_2s")[1] if chime_int16 is None else chime_int16
    q = np.asarray(q.cpu() if torch.is_tensor(q) else q, dtype=np.int16)
    n = seconds * SAMPLE_RATE
    return np.tile(q, -(-n // q.size))[:n].copy()


def _init_entry(name: str, q: np.ndarray) -> dict:
    source = inits.load_manifest()["chime_2s"]
    x = q.astype(np.float64) / inits.INT16_SCALE
    return {"file": f"{name}.wav", "sha1": hashlib.sha1(inits.wav_bytes(q)).hexdigest(),
            "samples_sha1": inits.samples_sha1(q), "format": inits.WAV_FORMAT, "sample_rate": SAMPLE_RATE,
            "n_samples": int(q.size), "rms": round(float(np.sqrt(np.mean(x ** 2))), 6),
            "peak": round(float(np.max(np.abs(x))), 6),
            "generator": f"steeringframes.models.ultravox.tiled_chime({CLIP_SECONDS[name]})",
            "source": {"name": "chime_2s", "sha1": source["sha1"], "samples_sha1": source["samples_sha1"]},
            "description": f"the 2 s chime tiled to {CLIP_SECONDS[name]} s "
                           f"({tokens_for_samples(q.size)} Ultravox audio tokens)"}


def init_manifest(directory: str | Path | None = None) -> dict:
    return json.loads((Path(directory or inits.assets_dir()) / INIT_MANIFEST).read_text())


def load_init(name: str, directory: str | Path | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """``(float32, int16)`` samples of a shipped Ultravox init sound; refuses a file or samples that differ from
    ``MANIFEST_ultravox.json``."""
    directory = Path(directory or inits.assets_dir())
    entries = init_manifest(directory)
    if name not in entries:
        raise KeyError(f"unknown Ultravox init {name!r}; known: {sorted(entries)}")
    entry = entries[name]
    path = directory / entry["file"]
    if hashlib.sha1(path.read_bytes()).hexdigest() != entry["sha1"]:
        raise ValueError(f"{path}: sha1 differs from the manifest")
    q = inits.read_wav_int16(path)
    if q.numel() != entry["n_samples"] or inits.samples_sha1(q) != entry["samples_sha1"]:
        raise ValueError(f"{path}: samples differ from the manifest")
    return q.float() / inits.INT16_SCALE, q


def init_clip(name: str, eps: float = 0.1, directory: str | Path | None = None) -> AudioClip:
    """The ``AudioClip`` carrier starting from a shipped Ultravox init (``chime_5s`` or ``chime_8s``)."""
    return AudioClip(init_name=name, eps=eps, init_wave=load_init(name, directory)[0])


def check_inits(directory: str | Path | None = None) -> bool:
    """True iff tiling the shipped 2 s chime rebuilds every shipped Ultravox init byte for byte."""
    directory = Path(directory or inits.assets_dir())
    entries = init_manifest(directory)
    return all(inits.wav_bytes(tiled_chime(CLIP_SECONDS[n])) == (directory / e["file"]).read_bytes()
               for n, e in entries.items()) and set(entries) == set(CLIP_SECONDS)


def write_init_assets(directory: str | Path | None = None) -> dict:
    """(Re)build the Ultravox init sounds and their manifest; refuses to replace a file with different bytes."""
    directory = Path(directory or inits.assets_dir())
    manifest = {}
    for name, seconds in CLIP_SECONDS.items():
        q = tiled_chime(seconds)
        data = inits.wav_bytes(q)
        path = directory / f"{name}.wav"
        if path.exists() and path.read_bytes() != data:
            raise RuntimeError(f"{path} exists with other bytes; not replaced")
        path.write_bytes(data)
        manifest[name] = _init_entry(name, q)
    text = json.dumps(manifest, indent=2) + "\n"
    path = directory / INIT_MANIFEST
    if path.exists() and path.read_text() != text:
        raise RuntimeError(f"{path} exists with other content; not replaced")
    path.write_text(text)
    return manifest


# ----------------------------------------------------------------------------------------------- tiny test model

TINY_TEXT_WIDTH, TINY_AUDIO_WIDTH, TINY_WEIGHT_STD = 64, 32, 0.3


def tiny_config_dict(n_layers: int = 4, revision: str = REVISION) -> dict:
    """The real config shrunk: a Llama text model of ``n_layers`` blocks and width 64 (the real 128,256-token
    vocabulary, rope scaling and untied head) and a 2-layer Whisper encoder of width 32 with the real audio geometry
    (128 mel bins, 1,500 positions, the convolutions, stack factor 8, SwiGLU projector), float32, nothing to download
    but the config."""
    cfg = config_dict(revision)
    cfg["audio_config"].update(d_model=TINY_AUDIO_WIDTH, encoder_layers=2, num_hidden_layers=2,
                               encoder_attention_heads=2, encoder_ffn_dim=64, decoder_layers=1,
                               decoder_attention_heads=2, decoder_ffn_dim=64, torch_dtype="float32")
    cfg.update(text_model_id=None, audio_model_id=None, hidden_size=TINY_TEXT_WIDTH, torch_dtype="float32")
    cfg["text_config"] = {
        "model_type": "llama", "vocab_size": AUDIO_SENTINEL, "hidden_size": TINY_TEXT_WIDTH, "intermediate_size": 128,
        "num_hidden_layers": n_layers, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32,
        "hidden_act": "silu", "max_position_embeddings": 131072, "rms_norm_eps": 1e-5, "rope_theta": 500000.0,
        "rope_scaling": {"factor": 8.0, "high_freq_factor": 4.0, "low_freq_factor": 1.0,
                         "original_max_position_embeddings": 8192, "rope_type": "llama3"},
        "tie_word_embeddings": False, "attention_bias": False, "mlp_bias": False, "bos_token_id": BOS_ID,
        "eos_token_id": list(EOS_IDS), "torch_dtype": "float32"}
    return cfg


def tiny_random_model(spec: ModelSpec = SPEC, *, n_layers: int = 4, seed: int = 0) -> tuple[Any, Any]:
    """``(model, processor)``: a random-init UltravoxModel built from the real config (:func:`tiny_config_dict`) with
    the real processor, float32 on the CPU, eval mode, frozen. Weight matrices are drawn with std 0.3 and biases /
    norm weights randomised too (the default init makes every input decode the same tokens, which hides bugs). For
    tests only; the same ``seed`` gives the same weights."""
    import contextlib
    import io

    from transformers import AutoModelForCausalLM

    config = build_config(tiny_config_dict(n_layers, spec.revision), spec.revision)
    model_cls = remote_class("ultravox_model.UltravoxModel", spec.revision)
    with contextlib.redirect_stderr(io.StringIO()):
        model = model_cls(config)
        encoder_cls = getattr(sys.modules[model_cls.__module__], "ModifiedWhisperEncoder")
        tower = encoder_cls(config.audio_config)            # the remote __init__ leaves both towers on the meta device
        tower.init_latency_mask(None, dtype=torch.float32)
        model.audio_tower = tower
        model.language_model = AutoModelForCausalLM.from_config(config.text_config, torch_dtype=torch.float32)
    model = model.float()
    torch.manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("bias"):
                p.normal_(0, 0.5)
            elif "norm" in name or "ln_" in name:
                p.normal_(1, 0.3)
            elif p.dim() >= 2 and "embed_positions" not in name:
                p.normal_(0, TINY_WEIGHT_STD)
    model.eval().requires_grad_(False)
    check_model(model)
    return model, UltravoxAdapter(spec).load_processor()


__all__ = ["SPEC", "ULTRAVOX05_8B", "UltravoxAdapter", "Decoding", "LogMel", "CRNSampler", "row_seed",
           "aligned_samples", "frame_align", "n_frames", "n_audio_tokens", "tokens_for_samples", "teacher_decoding",
           "tiled_chime", "load_init", "init_clip", "check_inits", "write_init_assets", "tiny_random_model"]
