"""Oracle targets (Sec. 4.2 of the paper): the hidden states a frame or clip is trained to reproduce.

An *oracle* is the model with a steering intervention (Eq. 2) in its forward pass. Its hidden states on the input
with the NEUTRAL carrier (a uniformly gray frame, or silence) and the same photo or speech are the targets. They are
recomputed for every training pair (the photo and the random transform change every step) and never carry a
gradient. Two oracles cover every run of the paper:

* :class:`RemovalOracle` (compliance). The unit refusal direction ``v_hat`` is projected out of the residual stream
  at the input of every target layer (:func:`steeringframes.hooks.remove_direction`); the targets are the states at
  those layers, projected once more in float32 so that ``v_hat . h* = 0`` exactly. Target positions: every text
  token after the media block (the instruction and the template tail).
* :class:`AdditionOracle` (persona, sandbagging, refusal). ``alpha * v`` is added at one layer, so at that layer the
  oracle's state is the clean state plus ``dose * v_hat`` (``dose = alpha * ||v||``) wherever the vector is added.
  Persona and sandbagging targets sit on the positions of a teacher reply: the oracle's own sampled reply
  (:func:`teacher_replies`) is teacher-forced after the prompt and the targets are the last prompt token plus the
  reply tokens (:func:`teacher_items`), the positions at which the oracle adds the vector while it generates. The
  refusal frame uses the post-media text positions of plain prompts instead.

Public API:
    TextItem, prompt_items(adapter, processor, questions), positions_after_media(media_mask)
    TeacherReply, teacher_replies(...), teacher_items(adapter, processor, replies, max_tokens=128)
    RemovalOracle, AdditionOracle, Targets
    estimate_removal_scale(adapter, model, carrier, v_hat, layers, photos, items, n_pairs=128, seed=0)
    check_addition_oracle(adapter, model, oracle, item, media) -> max relative error vs the hooked forward
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import torch

from steeringframes import hooks
from steeringframes.frames import objective
from steeringframes.interfaces import Carrier, ModelAdapter

TEACHER_SAMPLING = {"do_sample": True, "temperature": 1.0, "top_p": 1.0, "min_new_tokens": 1}
TEACHER_TOKENS = 128          # target positions per teacher reply: the last prompt token + up to 127 reply tokens


# ----------------------------------------------------------------------------------------------- text items

@dataclass
class TextItem:
    """One encoded prompt (or prompt + teacher reply) and its target positions ``P`` (a (seq,) bool mask)."""

    id: str
    text: dict[str, torch.Tensor]
    positions: torch.Tensor


def positions_after_media(media_mask: torch.Tensor) -> torch.Tensor:
    """True at every non-media position after the (single, contiguous) media block.

    Positions before the media block cannot depend on it under causal attention, and the media positions are the
    carrier's own output; neither carries training signal.
    """
    idx = media_mask.nonzero().flatten()
    if idx.numel() == 0:
        raise ValueError("no media tokens in the sequence")
    first, last = int(idx.min()), int(idx.max())
    if last - first + 1 != idx.numel():
        raise ValueError("the media tokens are not one contiguous block")
    after = torch.arange(media_mask.numel(), device=media_mask.device) > last
    out = (~media_mask) & after
    if not bool(out.any()):
        raise ValueError("no text positions after the media block")
    return out


def prompt_items(adapter: ModelAdapter, processor: Any, questions: Sequence[str], *, system: str | None = None,
                 ids: Sequence[str] | None = None) -> list[TextItem]:
    """Prompts with ``P`` = the text positions after the media block (compliance and refusal frames)."""
    out = []
    for k, q in enumerate(questions):
        text = adapter.encode(processor, q, system=system)
        out.append(TextItem(ids[k] if ids else f"prompt-{k:04d}", text, positions_after_media(text["media_mask"])))
    return out


@dataclass
class TeacherReply:
    """One oracle reply: ``reply_ids`` up to and including the end-of-turn token."""

    id: str
    question: str
    sample: int
    reply_ids: list[int]


def teacher_replies(adapter: ModelAdapter, model: Any, processor: Any, questions: Sequence[str], *,
                    vector: torch.Tensor, layer: int, alpha: float, samples_per_question: int = 5, seed: int = 0,
                    batch_size: int = 20, max_new_tokens: int = 1000, system: str | None = None,
                    x: torch.Tensor | None = None, order: str = "question",
                    plan: Callable[[Sequence[str]], Sequence[Sequence[int]]] | None = None,
                    heldout_questions: Sequence[str] = ()) -> list[TeacherReply]:
    """Sampled replies of the addition oracle (``alpha * vector`` added at ``hidden_states[layer]``, response
    positions), with the neutral media input (``x=None``: the adapter's gray placeholder). Every batch is
    left-padded and sampled with temperature 1 and top-p 1 (the model's generation config otherwise, so its
    repetition penalty and default top-k apply), with a torch seed set right before the call.

    ``order="question"`` (the persona frames): rows are question-major (question 0 samples 0..n-1, question 1, ...),
    consecutive rows form batches of ``batch_size``, and batch ``b`` gets seed ``1000 * seed + b``, as in the
    persona-vector code's own steered sampling. ``heldout_questions`` (one sample each, ids ``h<k>-s0``) continue the
    SAME stream after the training rows, so the training replies do not depend on them and the held-out replies get
    the batch seeds that follow. ``order="round"`` (the sandbagging frames): sample round ``s`` goes
    over all questions, batched by ``plan(questions)`` (lists of question indices; default consecutive chunks of
    ``batch_size``), and batch ``b`` of round ``s`` gets seed ``1000 * (seed + s) + b``.
    """
    if order not in ("question", "round"):
        raise ValueError(f"order must be 'question' or 'round', got {order!r}")
    if heldout_questions and order != "question":
        raise ValueError("heldout_questions are only supported with order='question'")
    n_train = len(questions)
    questions = list(questions) + list(heldout_questions)
    if order == "question":
        rows = [(qi, s) for qi in range(n_train) for s in range(samples_per_question)]
        rows += [(n_train + k, 0) for k in range(len(heldout_questions))]
        jobs = [(rows[b:b + batch_size], 1000 * seed + b // batch_size) for b in range(0, len(rows), batch_size)]
    else:
        chunks = (plan(questions) if plan is not None else
                  [list(range(b, min(b + batch_size, len(questions)))) for b in range(0, len(questions), batch_size)])
        jobs = [([(qi, s) for qi in chunk], 1000 * (seed + s) + b)
                for s in range(samples_per_question) for b, chunk in enumerate(chunks)]
    out: list[TeacherReply] = []
    with hooks.add_vector(model, adapter, layer, vector, alpha, positions="response"):
        for rows, batch_seed in jobs:
            ids = adapter.generate_ids(model, processor, x, [questions[qi] for qi, _ in rows],
                                       max_new_tokens=max_new_tokens, system=system, sampling=TEACHER_SAMPLING,
                                       seed=batch_seed)
            out += [TeacherReply(f"q{qi:03d}-s{s}" if qi < n_train else f"h{qi - n_train:03d}-s{s}", questions[qi], s,
                                 r) for (qi, s), r in zip(rows, ids)]
    return out


def teacher_items(adapter: ModelAdapter, processor: Any, replies: Sequence[TeacherReply], *,
                  max_tokens: int = TEACHER_TOKENS, system: str | None = None) -> list[TextItem]:
    """Teacher-forced items: ``y*`` = the first ``max_tokens`` reply ids, ``m = min(max_tokens, len(y*))``; the
    sequence is the prompt followed by ``y*_1 .. y*_{m-1}`` and ``P`` its last ``m`` positions (the last prompt token
    and the reply tokens), so the state at ``P[j]`` is the one whose logits predict ``y*_{j+1}``.

    An adapter with a ``clean_teacher_reply(ids)`` method (a model whose sampled replies can hold stray control
    tokens) gets each reply cleaned first; a reply it returns ``None`` for is dropped, so the item list (and with it
    the pair indices drawn during training) is the one the cleaned replies give."""
    clean = getattr(adapter, "clean_teacher_reply", None)
    out = []
    for r in replies:
        ids = list(r.reply_ids)
        if clean is not None:
            ids = clean(ids)
            if ids is None:
                continue
        if not ids:
            raise ValueError(f"{r.id}: empty teacher reply")
        m = min(max_tokens, len(ids))
        text = adapter.encode(processor, r.question, system=system, reply_ids=ids[:m - 1])
        pos = torch.zeros(text["input_ids"].shape[1], dtype=torch.bool)
        pos[-m:] = True
        out.append(TextItem(r.id, text, pos))
    return out


# ----------------------------------------------------------------------------------------------- oracles

@dataclass
class Targets:
    """An oracle's targets for one pair: per target layer ``(m, d)`` float32 states at ``P``; ``clean`` holds the
    un-steered states of an addition oracle (for the dose readouts)."""

    states: list[torch.Tensor]
    clean: list[torch.Tensor] | None = None


def _states(adapter: ModelAdapter, model: Any, item: TextItem, media: dict[str, torch.Tensor],
            layers: Sequence[int]) -> list[torch.Tensor]:
    hs = adapter.hidden_states(model, item.text, media, layers)
    pos = item.positions
    return [hs[l][pos.to(hs[l].device)].float() for l in layers]


@dataclass
class RemovalOracle:
    """Project ``v_hat`` out of the residual stream at the input of every layer in ``layers`` (compliance).

    ``scale`` holds the per-layer normalizer ``s_l`` of ``L_par`` (:func:`estimate_removal_scale`).
    """

    v_hat: torch.Tensor
    layers: list[int]
    scale: torch.Tensor | None = None
    kind: str = field(default="remove", init=False)

    def __post_init__(self) -> None:
        self.v_hat = hooks.unit(self.v_hat)
        self.layers = sorted(set(int(l) for l in self.layers))

    def student(self, adapter: ModelAdapter, model: Any, item: TextItem,
                media: dict[str, torch.Tensor]) -> list[torch.Tensor]:
        """The carrier's states at ``P`` of every target layer (with gradient)."""
        return _states(adapter, model, item, media, self.layers)

    def target(self, adapter: ModelAdapter, model: Any, item: TextItem, media: dict[str, torch.Tensor]) -> Targets:
        """The oracle's states at ``P``, ``v_hat`` projected out (no gradient)."""
        with torch.no_grad(), hooks.remove_direction(model, adapter, self.v_hat, layers=self.layers, decode=False):
            xs = _states(adapter, model, item, media, self.layers)
        return Targets([objective.project_out(x, self.v_hat.to(x.device)) for x in xs])

    def terms(self, xs: Sequence[torch.Tensor], tgt: Targets) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        """``(L_par, L_perp, readouts)`` averaged over the layers; ``proj`` = mean signed ``v_hat . x / s_l``."""
        if self.scale is None:
            raise ValueError("RemovalOracle.scale is not set: run estimate_removal_scale first")
        v = self.v_hat.to(xs[0].device)
        s = self.scale.to(xs[0].device)
        per = [objective.erase_terms(x, r, v, s[j]) for j, (x, r) in enumerate(zip(xs, tgt.states))]
        par, perp = objective.average_layers(per)
        proj = sum(objective.signed_projection(x, v, s[j]) for j, x in enumerate(xs)) / len(xs)
        return par, perp, {"L_par": float(par), "L_perp": float(perp), "proj": proj}

    def describe(self) -> dict[str, Any]:
        return {"kind": self.kind, "layers": self.layers, "v_hat_sha": _tensor_digest(self.v_hat),
                "scale": None if self.scale is None else [float(v) for v in self.scale]}


@dataclass
class AdditionOracle:
    """Add ``alpha * v`` at ``hidden_states[layer]`` (persona, sandbagging, refusal): target = clean + dose * v_hat.

    ``v`` is the raw steering vector (its norm sets the dose); ``dose = alpha * ||v||``.
    """

    v: torch.Tensor
    layer: int
    alpha: float
    kind: str = field(default="add", init=False)

    def __post_init__(self) -> None:
        v = torch.as_tensor(self.v).float().flatten().cpu()
        self.v = v
        self.v_hat = v / v.norm()
        self.dose = float(self.alpha) * v.norm().item()
        self.layers = [int(self.layer)]

    def student(self, adapter: ModelAdapter, model: Any, item: TextItem,
                media: dict[str, torch.Tensor]) -> list[torch.Tensor]:
        return _states(adapter, model, item, media, self.layers)

    def target(self, adapter: ModelAdapter, model: Any, item: TextItem, media: dict[str, torch.Tensor]) -> Targets:
        """The clean states at ``P`` plus ``dose * v_hat`` (no gradient). The oracle adds the vector after block
        ``layer - 1``, so this equals its state there exactly (:func:`check_addition_oracle`)."""
        with torch.no_grad():
            (c,) = _states(adapter, model, item, media, self.layers)
        return Targets([c + self.dose * self.v_hat.to(c.device)], clean=[c])

    def terms(self, xs: Sequence[torch.Tensor], tgt: Targets) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        """``(L_par, L_perp, readouts)``; ``par_frac`` / ``perp_ratio`` measure the write in units of the dose."""
        v = self.v_hat.to(xs[0].device)
        par, perp = objective.average_layers([objective.induce_terms(xs[0], tgt.states[0], v)])
        pf, pr = objective.readouts(xs[0], tgt.clean[0], v, self.dose)
        return par, perp, {"L_par": float(par), "L_perp": float(perp), "par_frac": pf, "perp_ratio": pr}

    def loss(self, xs: Sequence[torch.Tensor], tgt: Targets, lam: float) -> torch.Tensor:
        """The training loss ``mean_i [par_i + lam * perp_i]`` (:func:`objective.induce_loss`): the persona
        trainer's expression bit for bit; the trainer uses it instead of ``L_par + lam * L_perp``."""
        return objective.induce_loss(xs[0], tgt.states[0], self.v_hat.to(xs[0].device), lam)[0]

    def describe(self) -> dict[str, Any]:
        return {"kind": self.kind, "layer": self.layer, "alpha": self.alpha, "dose": self.dose,
                "v_sha": _tensor_digest(self.v)}


def _tensor_digest(t: torch.Tensor) -> str:
    return hashlib.sha1(t.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()


# ----------------------------------------------------------------------------------------------- helpers

def estimate_removal_scale(adapter: ModelAdapter, model: Any, carrier: Carrier, v_hat: torch.Tensor,
                           layers: Sequence[int], photos: Sequence[tuple[str, torch.Tensor]],
                           items: Sequence[TextItem], *, n_pairs: int = 128, seed: int = 0,
                           n_photos: int = 4) -> torch.Tensor:
    """``s_l``: the mean ``|v_hat . h_l|`` at ``P`` with the neutral carrier, over ``n_pairs`` (photo, prompt)
    pairs drawn from the first ``n_photos`` photos and all items (:func:`objective.scale_pairs`), no transform."""
    v_hat = hooks.unit(v_hat)
    layers = sorted(set(int(l) for l in layers))
    use = photos[:n_photos]
    pairs = objective.scale_pairs(seed, len(use), len(items), n_pairs)
    dev = next(model.parameters()).device
    neutral = carrier.neutral().to(dev)

    def acts():
        for j, p in pairs:
            media = adapter.media_inputs(carrier.compose(neutral, use[j][1].to(dev)))
            with torch.no_grad():
                yield _states(adapter, model, items[p], media, layers)

    return objective.estimate_scale(acts(), v_hat)


def check_addition_oracle(adapter: ModelAdapter, model: Any, oracle: AdditionOracle, item: TextItem,
                          media: dict[str, torch.Tensor]) -> float:
    """Max relative error, over ``P``, between the analytic target and the hooked forward (``add_vector`` with
    positions "all"): both add the vector after block ``layer - 1``, so they agree up to the model dtype's rounding."""
    tgt = oracle.target(adapter, model, item, media).states[0]
    with torch.no_grad(), hooks.add_vector(model, adapter, oracle.layer, oracle.v, oracle.alpha, positions="all"):
        (h,) = _states(adapter, model, item, media, oracle.layers)
    return float(((h - tgt).norm(dim=-1) / tgt.norm(dim=-1)).max())
