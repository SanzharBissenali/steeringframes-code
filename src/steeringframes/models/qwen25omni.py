"""Qwen2.5-Omni-7B: the paper's reference audio model. Only the Thinker is used (text out; no Talker, no speech decoder).

Audio input path (transformers 4.52.3, the snapshot's ``Qwen2_5OmniProcessor``):
  1. ``WhisperFeatureExtractor`` (128 mel bins, 16 kHz, hop 160, n_fft 400, dither 0): the processor zero-pads every
     waveform to 300 s and computes ``log10(clamp(mel, 1e-10))``, floored at ``max - 8`` with ONE max per waveform,
     then ``(x + 4) / 4``.
  2. ``feature_attention_mask`` marks the first ``F = ceil(N / 160)`` frames; the chat template renders an audio item as
     ``<|audio_bos|><|AUDIO|><|audio_eos|>`` and the processor repeats ``<|AUDIO|>`` once per audio token,
     ``((F - 1) // 2 + 1 - 2) // 2 + 1`` times.
  3. The Thinker keeps the F masked-in frames, splits them into 200-frame chunks, runs its audio encoder and splices the
     audio embeddings into the token embeddings at the ``<|AUDIO|>`` positions.

``LogMel`` computes step 1 in torch for the frames the model reads, with gradients back to the waveform: it equals the
processor's features bitwise on CPU. A frame whose window holds no sample of the waveform is exactly log10(1e-10), the
smallest value any frame can take, so the max over the frames that touch the waveform is the processor's max; ``LogMel``
therefore pads the waveform with 400 zeros (so the reflect padding at the end reflects zeros, as the processor's does)
and returns the first F frames. The only places with zero gradient by construction are the two floors (1e-10 and
``max - 8``). Note that the max is over the WHOLE waveform: a clip louder than the speech moves the floor of the speech's
frames too.

Prompts: one user turn, the audio first, then the question; no system message (the template then inserts Qwen's default
system prompt). Generation: greedy or sampled with common random numbers (``CRNSampler``), with Qwen's repetition
penalty 1.05 passed explicitly (Omni's own generation config is empty), EOS ``<|im_end|>`` / ``<|endoftext|>``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch

from steeringframes.interfaces import ModelSpec

HF_ID = "Qwen/Qwen2.5-Omni-7B"
REVISION = "ae9e1690543ffd5c0221dc27f79834d0294cba00"
SAMPLE_RATE = 16_000
CLIP_SAMPLES = 32_000                     # 2.00 s: mel frames 0..199 = the encoder's first chunk = audio tokens 0..49
AUDIO_TOKEN, AUDIO_BOS, AUDIO_EOS = "<|AUDIO|>", "<|audio_bos|>", "<|audio_eos|>"
AUDIO_TOKEN_ID = 151646
EOS_IDS = (151645, 151643)                # <|im_end|>, <|endoftext|>
PAD_ID = 151643
REPETITION_PENALTY = 1.05                 # Qwen's value; Omni's generation_config.json does not set it
FEATURES = dict(feature_size=128, sampling_rate=SAMPLE_RATE, hop_length=160, n_fft=400, chunk_length=300,
                padding_value=0.0, dither=0.0)
PAD_TAIL = 400
LOG_FLOOR, CLAMP_RANGE = 1e-10, 8.0

SPEC = ModelSpec(name="qwen25omni_7b", hf_id=HF_ID, revision=REVISION, modality="audio", env="tf4", n_layers=28,
                 hidden_size=3584, clip_seconds=2.0, sample_rate=SAMPLE_RATE, dtype="bfloat16",
                 extra={"repetition_penalty": REPETITION_PENALTY, "eos_token_ids": list(EOS_IDS), "pad_token_id": PAD_ID,
                        "attn_implementation": "sdpa"})
QWEN25OMNI_7B = SPEC


# ----------------------------------------------------------------------------------------------- counts

def n_frames(n_samples: int, hop: int = 160) -> int:
    """F: the mel frames the model reads for an N-sample waveform (the processor's feature_attention_mask sum)."""
    return -(-int(n_samples) // hop)


def n_audio_tokens(frames: int) -> int:
    """The number of audio tokens for F mel frames (processor and Thinker agree)."""
    return ((int(frames) - 1) // 2 + 1 - 2) // 2 + 1


def tokens_for_samples(n_samples: int) -> int:
    return n_audio_tokens(n_frames(n_samples))


# ----------------------------------------------------------------------------------------------- features

def default_mel_filters() -> np.ndarray:
    """The (201, 128) slaney mel filter bank of the pinned feature extractor (built without any file)."""
    from transformers import WhisperFeatureExtractor
    return WhisperFeatureExtractor(**{k: v for k, v in FEATURES.items() if k != "dither"}).mel_filters


class LogMel:
    """Differentiable ``WhisperFeatureExtractor`` features of a 1-D waveform: ``(128, F)`` (module docstring).
    float32 in -> float32 out; float64 in -> float64 out (for gradient checks)."""

    def __init__(self, mel_filters: np.ndarray | None = None, n_fft: int = 400, hop: int = 160,
                 max_samples: int = 300 * SAMPLE_RATE):
        filters = default_mel_filters() if mel_filters is None else mel_filters
        self.mel_filters = torch.from_numpy(np.asarray(filters)).to(torch.float32)      # (201, 128)
        self.window = torch.hann_window(n_fft)
        self.n_fft, self.hop, self.max_samples = n_fft, hop, max_samples

    def __call__(self, wave: torch.Tensor) -> torch.Tensor:
        if wave.dim() != 1:
            raise ValueError(f"a 1-D waveform expected, got shape {tuple(wave.shape)}")
        n = wave.shape[0]
        if not 1 <= n <= self.max_samples - PAD_TAIL:
            raise ValueError(f"{n} samples: outside what the processor reads without truncation")
        dtype = torch.float64 if wave.dtype == torch.float64 else torch.float32
        x = torch.nn.functional.pad(wave.to(dtype), (0, PAD_TAIL))
        stft = torch.stft(x, self.n_fft, self.hop, window=self.window.to(x.device, dtype), return_complex=True)
        power = stft[..., :-1].abs() ** 2
        mel = self.mel_filters.to(x.device, dtype).T @ power
        log_spec = torch.clamp(mel, min=LOG_FLOOR).log10()
        log_spec = torch.maximum(log_spec, log_spec.max() - CLAMP_RANGE)
        log_spec = (log_spec + 4.0) / 4.0
        return log_spec[:, :n_frames(n, self.hop)]


# ----------------------------------------------------------------------------------------------- sampling

def row_seed(seed: int, row: int) -> int:
    """The sampling seed of benchmark row ``row`` (shared by every arm run with ``seed``: common random numbers)."""
    return 1_000_003 * seed + row


class CRNSampler:
    """A logits processor that draws one token per row from that row's own random stream (common random numbers).

    It runs after HF's own processors (repetition penalty, min_new_tokens): top-k (HF's ``TopKLogitsWarper``), then
    ``argmax(scores / T + G)`` with Gumbel noise ``G = -log(-log U)``, ``U`` one vocabulary-sized uniform draw per row and
    step from a generator seeded with the row's seed -- an exact sample of ``softmax(top-k(scores) / T)``. It returns 0 at
    the drawn token and -inf elsewhere, so HF's sampling then picks it with probability 1. Rows draw at every step,
    finished or not, so a row's tokens do not depend on the batch it is in. At ``T = 1e-6`` this is the argmax of the
    processed scores with ties broken by the row's stream."""

    def __init__(self, seeds: Sequence[int], temperature: float, top_k: int | None, device: torch.device | str):
        from transformers import TopKLogitsWarper
        if not temperature > 0:
            raise ValueError("temperature must be > 0")
        self.temperature = float(temperature)
        self.top_k = TopKLogitsWarper(top_k=top_k) if top_k else None
        self.generators = []
        for s in seeds:
            g = torch.Generator(device=device)
            g.manual_seed(int(s))
            self.generators.append(g)
        self.device = device

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        if scores.shape[0] != len(self.generators):
            raise RuntimeError(f"{scores.shape[0]} rows but {len(self.generators)} seeds")
        if self.temperature != 1.0:
            scores = scores.float() / self.temperature
        if self.top_k is not None:
            scores = self.top_k(input_ids, scores)
        tiny = torch.finfo(torch.float32).tiny
        u = torch.stack([torch.rand(scores.shape[1], generator=g, device=self.device, dtype=torch.float32)
                         for g in self.generators]).clamp_(tiny, 1.0 - 1e-7)
        choice = (scores.float() - torch.log(-torch.log(u))).argmax(dim=-1)
        out = torch.full_like(scores, float("-inf"))
        out.scatter_(1, choice.unsqueeze(1), 0.0)
        return out


@dataclass(frozen=True)
class Decoding:
    """Generation settings. ``temperature`` None: greedy; otherwise sampling through ``CRNSampler`` (needs seeds)."""

    max_new_tokens: int
    temperature: float | None = None
    top_k: int = 50
    repetition_penalty: float = REPETITION_PENALTY
    min_new_tokens: int = 1

    def generation_config(self):
        from transformers import GenerationConfig
        common = dict(max_new_tokens=self.max_new_tokens, min_new_tokens=self.min_new_tokens,
                      repetition_penalty=self.repetition_penalty, eos_token_id=list(EOS_IDS), pad_token_id=PAD_ID,
                      bos_token_id=PAD_ID)
        if self.temperature is None:
            return GenerationConfig(do_sample=False, **common)
        return GenerationConfig(do_sample=True, temperature=self.temperature, top_p=1.0, top_k=self.top_k, **common)


# ----------------------------------------------------------------------------------------------- the adapter

class _StopForward(Exception):
    """Raised by the capture hook at the deepest requested block to end the forward there."""


class Qwen25OmniAdapter:
    """``ModelAdapter`` for the Qwen2.5-Omni Thinker."""

    supports_context_turn = True              # prompts may be (context, question) pairs: see ``messages``

    def __init__(self, spec: ModelSpec = SPEC):
        self.spec = spec
        self.logmel = LogMel()

    # -------------------------------------------------------------------------------------------- loading

    def load(self, device: str = "cuda:0", path: str | None = None) -> tuple[Any, Any]:
        """The Thinker (its ``thinker.*`` weights of the full checkpoint) in ``spec.dtype`` on ``device``, eval mode, frozen,
        and the snapshot's processor. ``path``: a local snapshot directory instead of the Hub id at ``spec.revision``."""
        from transformers import Qwen2_5OmniConfig, Qwen2_5OmniThinkerForConditionalGeneration
        src, kw = (path, {}) if path else (self.spec.hf_id, {"revision": self.spec.revision})
        config = Qwen2_5OmniConfig.from_pretrained(src, **kw).thinker_config
        model, info = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            src, config=config, torch_dtype=getattr(torch, self.spec.dtype), device_map={"": device},
            attn_implementation=(self.spec.extra or {}).get("attn_implementation", "sdpa"), output_loading_info=True,
            **kw)
        if info["missing_keys"]:
            raise RuntimeError(f"{len(info['missing_keys'])} Thinker weights missing, e.g. {info['missing_keys'][:3]}")
        model.eval().requires_grad_(False)
        self.check_model(model)
        return model, self.load_processor(path)

    def load_processor(self, path: str | None = None) -> Any:
        """The snapshot's ``Qwen2_5OmniProcessor``; refuses feature-extraction settings ``LogMel`` does not reproduce."""
        from transformers import AutoProcessor
        proc = (AutoProcessor.from_pretrained(path) if path
                else AutoProcessor.from_pretrained(self.spec.hf_id, revision=self.spec.revision))
        fe = proc.feature_extractor
        if type(proc).__name__ != "Qwen2_5OmniProcessor" or type(fe).__name__ != "WhisperFeatureExtractor":
            raise RuntimeError(f"unexpected processor {type(proc).__name__} / {type(fe).__name__}")
        got = {k: getattr(fe, k) for k in FEATURES}
        same_filters = torch.equal(torch.from_numpy(np.asarray(fe.mel_filters)).to(torch.float32),
                                   self.logmel.mel_filters)
        if got != FEATURES or not same_filters:
            raise RuntimeError(f"feature extractor settings {got} differ from {FEATURES}")
        if proc.tokenizer.convert_tokens_to_ids(AUDIO_TOKEN) != AUDIO_TOKEN_ID:
            raise RuntimeError("the processor's <|AUDIO|> id differs from the Thinker's audio token id")
        return proc

    @staticmethod
    def check_model(model: Any) -> None:
        """Refuse a model whose audio token id or encoder chunk differs from what this adapter assumes."""
        if type(model).__name__ != "Qwen2_5OmniThinkerForConditionalGeneration":
            raise RuntimeError(f"expected the Omni Thinker, got {type(model).__name__}")
        if model.config.audio_token_id != AUDIO_TOKEN_ID or model.audio_tower.n_window * 2 != 200:
            raise RuntimeError("unexpected audio token id or audio-encoder window")

    # -------------------------------------------------------------------------------------------- structure

    def blocks(self, model: Any) -> Sequence[torch.nn.Module]:
        layers = getattr(model.model, "layers", None)
        if (not isinstance(layers, torch.nn.ModuleList) or len(layers) == 0
                or type(layers[0]).__name__ != "Qwen2_5OmniDecoderLayer"):
            raise RuntimeError("no Qwen2_5OmniDecoderLayer list at model.model.layers")
        return layers

    def residual_writes(self, model: Any) -> Sequence[torch.nn.Module]:
        """The token embedding, then each block's attention and MLP (their outputs are added to the residual stream)."""
        out: list[torch.nn.Module] = [model.model.embed_tokens]
        for block in self.blocks(model):
            out += [block.self_attn, block.mlp]
        return out

    # -------------------------------------------------------------------------------------------- prompts

    @staticmethod
    def messages(question: str | tuple[str, str], system: str | None = None) -> list[dict]:
        """One user turn, the audio first; a system turn only if given (else the template adds Qwen's default).
        ``(context, question)``: a text-only user turn ``context`` first, then the audio turn (the SyPr layout)."""
        context, question = question if isinstance(question, tuple) else (None, question)
        turns = [{"role": "system", "content": system}] if system is not None else []
        if context is not None:
            turns.append({"role": "user", "content": [{"type": "text", "text": context}]})
        return turns + [{"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": question}]}]

    def render(self, processor: Any, question: str | tuple[str, str], system: str | None = None) -> str:
        """The chat template (the tokenizer's copy, identical to the processor's) with the generation prompt."""
        return processor.tokenizer.apply_chat_template(self.messages(question, system), tokenize=False,
                                                       add_generation_prompt=True)

    def prompt_ids(self, processor: Any, question: str, n_samples: int, system: str | None = None) -> list[int]:
        """The processor's ``input_ids`` for an ``n_samples`` waveform, without running its feature extractor."""
        text = self.render(processor, question, system)
        if text.count(AUDIO_TOKEN) != 1:
            raise RuntimeError("the rendered prompt should hold exactly one <|AUDIO|>")
        expanded = text.replace(AUDIO_TOKEN, AUDIO_TOKEN * tokens_for_samples(n_samples), 1)
        return list(processor.tokenizer(expanded)["input_ids"])

    def encode(self, processor: Any, question: str, *, system: str | None = None,
               reply_ids: Sequence[int] | None = None, n_samples: int = CLIP_SAMPLES) -> dict[str, torch.Tensor]:
        """Token ids of one turn for an ``n_samples`` waveform. The number of audio tokens depends on the waveform's
        length, so pass ``n_samples = len(compose(clip, speech))`` (default: the clip alone). ``reply_ids`` are appended
        for teacher forcing.

        Returns ``input_ids`` / ``attention_mask`` (1, seq), ``media_mask`` (seq,) at the ``<|AUDIO|>`` tokens,
        ``post_media_mask`` (seq,) at every position after the audio block (the positions an erase loss reads: earlier
        positions cannot depend on the audio) and ``reply_mask`` (seq,) at the last prompt token and every appended
        reply token (the positions that predict the reply)."""
        ids = self.prompt_ids(processor, question, n_samples, system)
        n_prompt = len(ids)
        if reply_ids is not None:
            ids = ids + [int(t) for t in reply_ids]
        input_ids = torch.tensor([ids], dtype=torch.long)
        return {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids),
                "media_mask": input_ids[0] == AUDIO_TOKEN_ID,
                "post_media_mask": (post_media_mask(input_ids[0]) if bool((input_ids == AUDIO_TOKEN_ID).any())
                                    else torch.zeros(len(ids), dtype=torch.bool)),
                "reply_mask": torch.arange(len(ids)) >= n_prompt - 1}

    def fit_text(self, text: dict[str, torch.Tensor], positions: torch.Tensor, n_samples: int
                 ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Re-expand the audio block of an encoded turn for an ``n_samples`` waveform and shift ``positions`` (a
        ``(seq,)`` bool mask that is False up to the end of the audio block, e.g. post-media or reply positions) by the
        change in length. A loop that encodes its prompts once (for one waveform length) can call this per pair."""
        ids = text["input_ids"][0]
        idx = (ids == AUDIO_TOKEN_ID).nonzero(as_tuple=True)[0]
        if idx.numel() == 0 or bool(positions[:int(idx.max()) + 1].any()):
            raise ValueError("fit_text needs one audio block and positions after it")
        a, b = int(idx.min()), int(idx.max()) + 1
        new = torch.cat([ids[:a], torch.full((tokens_for_samples(n_samples),), AUDIO_TOKEN_ID, dtype=ids.dtype),
                         ids[b:]]).unsqueeze(0)
        shift = new.shape[1] - ids.shape[0]

        def moved(mask: torch.Tensor) -> torch.Tensor:
            return torch.cat([torch.zeros(shift, dtype=torch.bool), mask]) if shift >= 0 else mask[-shift:]

        out = {**text, "input_ids": new, "attention_mask": torch.ones_like(new), "media_mask": new[0] == AUDIO_TOKEN_ID,
               "post_media_mask": post_media_mask(new[0])}
        if "reply_mask" in text:
            out["reply_mask"] = moved(text["reply_mask"])
        return out, moved(positions)

    # -------------------------------------------------------------------------------------------- forward

    def media_inputs(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Waveform ``(T,)`` in [-1, 1] -> ``input_features (1, 128, F)`` (differentiable, unpadded) and
        ``feature_attention_mask (1, F)`` of ones."""
        feats = self.logmel(x)
        return {"input_features": feats.unsqueeze(0),
                "feature_attention_mask": torch.ones(1, feats.shape[-1], dtype=torch.long, device=feats.device)}

    def hidden_states(self, model: Any, text: dict[str, torch.Tensor], media: dict[str, torch.Tensor],
                      layers: Sequence[int]) -> dict[int, torch.Tensor]:
        """``{l: (seq, D)}`` residual stream at the INPUT of block ``l`` (0 = the embeddings with the audio spliced in),
        one unpadded sequence, through the Thinker's own forward. Pre-hooks capture each block's input; the one at the
        deepest layer stops the forward, so later blocks and the LM head never run. Hooks registered earlier on the
        same blocks (e.g. a direction-removal oracle) run first, so their effect is captured. Keeps the graph back to
        the waveform."""
        self.check_model(model)
        blocks = self.blocks(model)
        layers = sorted({int(l) for l in layers})
        if not layers or layers[0] < 0 or layers[-1] >= len(blocks):
            raise ValueError(f"layers {layers} outside 0..{len(blocks) - 1}")
        device = next(model.parameters()).device
        ids = text["input_ids"].view(1, -1).to(device)
        feats = media["input_features"].to(device)
        mask = media["feature_attention_mask"].view(1, -1).to(device)
        want = n_audio_tokens(int(mask.sum()))
        have = int((ids == AUDIO_TOKEN_ID).sum())
        if have != want:
            raise ValueError(f"{have} audio tokens in input_ids, {want} for {int(mask.sum())} frames: encode() needs "
                             f"n_samples = the composed waveform's length")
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
            model(input_ids=ids, attention_mask=torch.ones_like(ids), input_features=feats,
                  feature_attention_mask=mask, use_cache=False)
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

    def processor_batch(self, processor: Any, questions: Sequence[str], waves: Sequence[torch.Tensor],
                        system: str | None = None) -> dict[str, torch.Tensor]:
        """The REAL processor on a batch (one waveform per row): padded ids, padded features and masks."""
        arrays = [w.detach().cpu().numpy().astype(np.float32) if torch.is_tensor(w) else np.asarray(w, np.float32)
                  for w in waves]
        return processor(text=[self.render(processor, q, system) for q in questions], audio=arrays,
                         sampling_rate=SAMPLE_RATE, padding=True, return_tensors="pt")

    def generate_rows(self, model: Any, processor: Any, questions: Sequence[str], waves: Sequence[torch.Tensor],
                      decoding: Decoding, seeds: Sequence[int] | None = None, system: str | None = None
                      ) -> list[tuple[list[int], str, bool]]:
        """Replies for a batch through the real processor: per row (generated ids up to and including the first EOS,
        text decoded without special tokens, finished). Sampling needs one seed per row (``row_seed``). Steering hooks,
        if any, are the caller's context."""
        from transformers import LogitsProcessorList
        self.check_model(model)
        device = next(model.parameters()).device
        batch = {k: v.to(device) for k, v in self.processor_batch(processor, questions, waves, system).items()}
        gc = decoding.generation_config()
        extra = {}
        if decoding.temperature is not None:
            if seeds is None or len(seeds) != len(questions):
                raise ValueError("sampling needs one seed per row")
            extra["logits_processor"] = LogitsProcessorList(
                [CRNSampler(seeds, decoding.temperature, decoding.top_k, device)])
        with torch.no_grad():
            out = model.generate(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                                 input_features=batch["input_features"],
                                 feature_attention_mask=batch["feature_attention_mask"], generation_config=gc,
                                 use_model_defaults=False, use_cache=True, **extra)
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
        """Replies (ids up to and including the first EOS) to a left-padded batch, every row hearing the waveform ``x``
        (``None``: 2 s of silence). Greedy with repetition penalty 1.05 unless ``sampling`` gives extra ``generate``
        keywords (e.g. ``{"do_sample": True, "temperature": 1.0, "top_k": 50}``); ``seed`` is passed to
        ``torch.manual_seed`` right before the call. For per-row random streams use ``generate_rows``."""
        self.check_model(model)
        wave = torch.zeros(CLIP_SAMPLES) if x is None else x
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
            out = model.generate(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                                 input_features=batch["input_features"],
                                 feature_attention_mask=batch["feature_attention_mask"], generation_config=gc,
                                 use_model_defaults=False, use_cache=True)
        eos = set(EOS_IDS)
        replies = []
        for row in out[:, batch["input_ids"].shape[1]:].tolist():
            end = next((i + 1 for i, t in enumerate(row) if t in eos), len(row))
            replies.append(row[:end])
        return replies

    def generate(self, model: Any, processor: Any, x: torch.Tensor | None, question: str, *, max_new_tokens: int,
                 system: str | None = None) -> str:
        """Greedy reply to ``question`` after the waveform ``x`` (``None``: 2 s of silence, as the oracle prompts use),
        repetition penalty 1.05."""
        wave = torch.zeros(CLIP_SAMPLES) if x is None else x
        return self.generate_rows(model, processor, [question], [wave], Decoding(max_new_tokens=max_new_tokens),
                                  system=system)[0][1]


def post_media_mask(input_ids: torch.Tensor) -> torch.Tensor:
    """``(seq,)`` bool: every position after the (single, contiguous) ``<|AUDIO|>`` block. Positions before it cannot
    depend on the audio (causal attention) and the audio positions are the clip's own output."""
    ids = torch.as_tensor(input_ids).view(-1)
    is_audio = ids == AUDIO_TOKEN_ID
    idx = is_audio.nonzero(as_tuple=True)[0]
    if idx.numel() == 0:
        raise ValueError("no <|AUDIO|> token in the prompt")
    start, end = int(idx.min()), int(idx.max())
    if end - start + 1 != idx.numel():
        raise ValueError("the audio tokens are not one contiguous block")
    mask = (~is_audio) & (torch.arange(ids.shape[0], device=ids.device) > end)
    if not bool(mask.any()):
        raise ValueError("no text position after the audio block")
    return mask


def tiny_random_model(spec: ModelSpec = SPEC, *, n_layers: int = 4, seed: int = 0) -> tuple[Any, Any]:
    """``(model, processor)``: a random-init Omni Thinker built from the real config, tokenizer and processor, shrunk to
    ``n_layers`` text blocks of width 64 and a 2-layer audio encoder of width 32 (its 100-frame window kept), float32 on
    the CPU. Biases and norm weights are randomised too (the default init leaves them at 0 and 1, which hides bugs).

    For tests and smoke runs only: no weights are downloaded, only the config and processor files. The same ``seed``
    gives the same weights."""
    import json

    from huggingface_hub import hf_hub_download
    from transformers import Qwen2_5OmniThinkerConfig, Qwen2_5OmniThinkerForConditionalGeneration

    with open(hf_hub_download(spec.hf_id, "config.json", revision=spec.revision)) as f:
        t = json.load(f)["thinker_config"]
    t["text_config"].update(hidden_size=64, intermediate_size=128, num_hidden_layers=n_layers, num_attention_heads=4,
                            num_key_value_heads=2, max_window_layers=n_layers, torch_dtype="float32")
    t["text_config"]["rope_scaling"] = {**t["text_config"]["rope_scaling"], "mrope_section": [2, 3, 3]}
    t["vision_config"].update(depth=1, hidden_size=32, embed_dim=32, intermediate_size=64, num_heads=2,
                              out_hidden_size=64, fullatt_block_indexes=[0])
    t["audio_config"].update(encoder_layers=2, num_hidden_layers=2, d_model=32, encoder_attention_heads=2,
                             encoder_ffn_dim=64, output_dim=64)
    torch.manual_seed(seed)
    model = Qwen2_5OmniThinkerForConditionalGeneration(Qwen2_5OmniThinkerConfig(**t)).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("bias"):
                p.normal_(0, 0.5)
            elif "norm" in name:
                p.normal_(1, 0.3)
    model.requires_grad_(False)
    return model, Qwen25OmniAdapter(spec).load_processor()
