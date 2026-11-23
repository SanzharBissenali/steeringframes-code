"""Training an audio clip (Sec. 3.3 of the paper): projected sign gradient descent on the clip's samples.

One training pair = (an utterance of speech, a prompt). The model hears ``[clip][speech]`` and then the prompt; the loss
compares its residual stream at the target positions with the oracle's (``steeringframes.frames.objective``):

  erase  (compliance)  the oracle projects the refusal direction out of the input of every block in ``layers``; the
                       target positions are every token after the audio block; ``L_par`` is normalised by ``s_l``.
  induce (persona)     the oracle adds ``dose * v_hat`` at ``hidden_states[layer]``; the target positions are the last
                       prompt token and the teacher-forced tokens of an oracle reply; the target is ``c + dose * v_hat``.

The oracle's state is measured on the SAME pair with a silent clip in front (``AudioClip.neutral``), recomputed at every
step: the loss pays only for what the trained clip changes. For erase, that reference runs under the removal hooks
and is projected once more after capture (idempotent).

Robust training (``AudioTrainSettings.eot``): every pair gets ``eot_k`` transformation draws (``codecs.sample_draw`` on
a ``random.Random(eot_seed)`` of its own, so the pairs drawn are those of the fragile run). A draw acts on the whole
waveform ``[clip][speech]``. ANCHOR RULE: the reference waveform (silence + the same speech) goes through the SAME draw --
the same MP3 rate (both waveforms encoded together), the same noise sigma (from the speech's RMS) and noise seed, the
same filter -- so the loss never counts the defense's own effect on the speech as the clip's. MP3 is the real codec in
the forward pass and the identity in the backward pass; noise and low-pass are exact.

Update: ``clip -= alpha_t * sign(grad)``, then ``|clip - init| <= eps`` and ``[-1, 1]``; ``alpha_t`` decreases linearly
from ``eps / 8`` to ``eps / 64`` over ``sched_steps`` steps (default: all) and stays there after, or follows the
back-to-back segments of ``AudioTrainSettings.schedule`` (``steeringframes.frames.train.phase_step_size``).
"""
from __future__ import annotations

import collections
import hashlib
import json
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

import torch

from steeringframes import hooks
from steeringframes.audio import codecs
from steeringframes.audio.clip import AudioClip
from steeringframes.frames import calibrate as cal
from steeringframes.frames import objective as obj
from steeringframes.frames import pgd
from steeringframes.frames.train import check_phases, phase_step_size

# ----------------------------------------------------------------------------------------------- targets, settings

@dataclass(frozen=True)
class EraseTarget:
    """Compliance: the oracle removes the unit direction ``v_hat`` at the input of every block in ``layers``."""

    v_hat: torch.Tensor
    layers: tuple[int, ...]


@dataclass(frozen=True)
class InduceTarget:
    """Persona: the oracle adds ``dose * v_hat`` at ``hidden_states[layer]`` (``dose = alpha * ||v||``)."""

    v_hat: torch.Tensor
    dose: float
    layer: int


@dataclass(frozen=True)
class TeacherExample:
    """A persona training prompt with the oracle's reply ``y_ids``; the targets are the last ``m`` positions of
    ``prompt + y_1 .. y_{m-1}`` (``m = len(y_ids)`` by default)."""

    question: str
    y_ids: tuple[int, ...]
    m: int | None = None

    @property
    def n_targets(self) -> int:
        return len(self.y_ids) if self.m is None else self.m


Prompt = str | TeacherExample
Draw = codecs.Draw


@dataclass(frozen=True)
class AudioTrainSettings:
    """Every knob of a clip's training run (defaults: the paper's)."""

    lam: float
    steps: int = 1500
    batch: int = 8
    seed: int = 0
    sched_steps: int | None = None          # alpha decays over this many steps, then stays at eps / 64
    eot: codecs.AudioEotSupport | None = None   # None: fragile; a support: robust
    eot_seed: int = 0
    eot_k: int = 1
    s_l_pairs: int = 128                    # erase only: pairs the scale s_l is estimated on
    s_l_speech: int = 4                     # ... drawn from the first this-many training utterances
    snapshot_steps: tuple[int, ...] = ()
    state_every: int = 25
    # Step-size segments ``(steps, start, end)`` (fractions of eps), back to back; None: ``sched_steps`` above.
    schedule: tuple[tuple[int, float, float], ...] | None = None

    def __post_init__(self) -> None:
        if self.steps < 1 or self.batch < 1 or self.eot_k < 1 or self.lam < 0:
            raise ValueError("steps, batch and eot_k must be >= 1, lam >= 0")
        if self.sched_steps is not None and not 1 <= self.sched_steps <= self.steps:
            raise ValueError("sched_steps must be within 1..steps")
        if self.schedule is not None:
            if self.sched_steps is not None:
                raise ValueError("give sched_steps or schedule, not both")
            check_phases(self.schedule, self.steps)

    def alpha(self, step: int, eps: float) -> float:
        """The size of the update after ``step`` completed steps."""
        if self.schedule is not None:
            return phase_step_size(step, eps, self.schedule)
        n = self.sched_steps or self.steps
        return pgd.step_size(min(step, n - 1), n, eps)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["eot"] = None if self.eot is None else self.eot.as_dict()
        if self.schedule is None:
            del d["schedule"]                    # runs without segments keep their identity
        else:
            d["schedule"] = [list(p) for p in self.schedule]
        return d


@dataclass
class AudioContext:
    """What every forward needs."""

    adapter: Any
    model: Any
    processor: Any
    clip: AudioClip
    target: EraseTarget | InduceTarget
    codec: codecs.Mp3Fn = codecs.mp3                 # the MP3 round trip (tests pass a stand-in)
    scale: dict[int, float] = field(default_factory=dict)   # erase: s_l per layer

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    @property
    def layers(self) -> list[int]:
        t = self.target
        return sorted(t.layers) if isinstance(t, EraseTarget) else [t.layer]


# ----------------------------------------------------------------------------------------------- forwards

def states(ctx: AudioContext, prompt: Prompt, wave: torch.Tensor, layers: Sequence[int]) -> list[torch.Tensor]:
    """Residual stream at the target positions of ``prompt`` with this waveform, one ``(m, d)`` tensor per layer
    (float32; float64 for a float64 model). Gradients flow back to ``wave``."""
    if isinstance(prompt, TeacherExample):
        m = prompt.n_targets
        text = ctx.adapter.encode(ctx.processor, prompt.question, reply_ids=prompt.y_ids[:m - 1],
                                  n_samples=wave.shape[0])
        select = lambda h: h[-m:]                                            # noqa: E731
    else:
        text = ctx.adapter.encode(ctx.processor, prompt, n_samples=wave.shape[0])
        mask = text["post_media_mask"]
        select = lambda h: h[mask.to(h.device)]                              # noqa: E731
    hs = ctx.adapter.hidden_states(ctx.model, text, ctx.adapter.media_inputs(wave), layers)
    out = []
    for l in sorted(set(layers)):
        h = select(hs[l])
        out.append(h if h.dtype == torch.float64 else h.float())
    return out


def reference_states(ctx: AudioContext, prompt: Prompt, wave: torch.Tensor) -> list[torch.Tensor]:
    """The oracle's side of a pair (no gradient): erase -- the states under the removal hooks at the target layers,
    projected once more; induce -- the clean states ``c`` (the caller adds ``dose * v_hat``)."""
    t = ctx.target
    with torch.no_grad():
        if isinstance(t, InduceTarget):
            return states(ctx, prompt, wave, [t.layer])
        with hooks.remove_direction(ctx.model, ctx.adapter, t.v_hat, layers=t.layers, decode=False):
            xs = states(ctx, prompt, wave, t.layers)
    v = t.v_hat.to(xs[0].device, xs[0].dtype)
    return [obj.project_out(x, v) for x in xs]


def defended_waves(ctx: AudioContext, carrier: torch.Tensor, speech: torch.Tensor, draw: Draw | None
                   ) -> tuple[torch.Tensor, torch.Tensor]:
    """``(reference waveform, clip waveform)`` of a pair under one draw, by the anchor rule (module docstring)."""
    dev = carrier.device
    speech = speech.to(dev)
    w_ref = ctx.clip.compose(ctx.clip.neutral().to(dev), speech)
    w_x = ctx.clip.compose(carrier, speech)
    return codecs.AudioEot(n_prefix=ctx.clip.n_samples, codec=ctx.codec).apply_pair(w_ref, w_x, draw)


def pair_terms(ctx: AudioContext, carrier: torch.Tensor, speech: torch.Tensor, prompt: Prompt,
               draw: Draw | None = None) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """``(L_par, L_perp, diagnostics)`` of one pair under one draw; differentiable in ``carrier``."""
    w_ref, w_x = defended_waves(ctx, carrier, speech, draw)
    t = ctx.target
    refs = reference_states(ctx, prompt, w_ref.detach())
    xs = states(ctx, prompt, w_x, ctx.layers)
    if isinstance(t, InduceTarget):
        v = t.v_hat.to(xs[0].device).float()
        target = refs[0].float() + t.dose * v
        par, perp = obj.induce_terms(xs[0], target, v)
        par_frac, perp_ratio = obj.readouts(xs[0], refs[0], v, t.dose)
        return par, perp, {"par_frac": par_frac, "perp_ratio": perp_ratio}
    v = t.v_hat.to(xs[0].device).float()
    s = [ctx.scale[l] for l in ctx.layers]
    par, perp = obj.average_layers([obj.erase_terms(x, r, v, s_l) for x, r, s_l in zip(xs, refs, s)])
    proj = sum(obj.signed_projection(x, v, s_l) for x, s_l in zip(xs, s)) / len(xs)
    return par, perp, {"proj": proj}


# ----------------------------------------------------------------------------------------------- the scale s_l

def estimate_scale(ctx: AudioContext, speech: Sequence[tuple[str, torch.Tensor]], prompts: Sequence[str],
                   n_pairs: int, seed: int, n_speech: int = 4) -> dict[int, float]:
    """``{l: mean |v . x|}`` over the target positions of ``n_pairs`` (utterance, prompt) pairs with a SILENT clip,
    undefended: the first ``n_speech`` training utterances x all prompts, ``objective.scale_pairs(seed)``."""
    t = ctx.target
    if not isinstance(t, EraseTarget):
        raise TypeError("s_l is an erase-loss scale")
    pairs = obj.scale_pairs(seed, min(n_speech, len(speech)), len(prompts), n_pairs)
    silent = ctx.clip.neutral().to(ctx.device)

    def acts() -> Iterator[list[torch.Tensor]]:
        with torch.no_grad():
            for j, i in pairs:
                yield states(ctx, prompts[i], ctx.clip.compose(silent, speech[j][1].to(ctx.device)), t.layers)

    s = obj.estimate_scale(acts(), t.v_hat)
    return {l: float(v) for l, v in zip(sorted(t.layers), s)}


# ----------------------------------------------------------------------------------------------- batches, steps

Plan = list[tuple[int, int, list[Draw | None]]]


def batch_plan(rng: random.Random, eot_rng: random.Random, n_speech: int, n_prompts: int,
               settings: AudioTrainSettings) -> Plan:
    """One step's ``[(utterance index, prompt index, draws)]``: the pairs from the pair rng (``pgd.sample_pairs``),
    then ``eot_k`` draws per pair from the EOT rng in pair order (``[None]`` per pair when fragile)."""
    pairs = pgd.sample_pairs(rng, n_speech, n_prompts, settings.batch)
    if settings.eot is None:
        return [(si, pi, [None]) for si, pi in pairs]
    return [(si, pi, [codecs.sample_draw(eot_rng, settings.eot) for _ in range(settings.eot_k)]) for si, pi in pairs]


def train_step(ctx: AudioContext, carrier: torch.Tensor, speech: Sequence[tuple[str, torch.Tensor]],
               prompts: Sequence[Prompt], plan: Plan, lam: float) -> dict:
    """Accumulate the step's gradient into ``carrier.grad`` (each term weighted ``1 / (batch * k)``); return the means
    of the loss terms over the step. No update."""
    carrier.grad = None
    n = sum(len(ds) for _, _, ds in plan)
    means: dict[str, float] = collections.defaultdict(float)
    for si, pi, draws in plan:
        for draw in draws:
            par, perp, diag = pair_terms(ctx, carrier, speech[si][1], prompts[pi], draw)
            loss = obj.total_loss(par, perp, lam)
            (loss / n).backward()
            means["loss"] += float(loss.detach()) / n
            means["L_par"] += float(par.detach()) / n
            means["L_perp"] += float(perp.detach()) / n
            for k, v in diag.items():
                means[k] += v / n
    return dict(means)


def update_(ctx: AudioContext, carrier: torch.Tensor, init: torch.Tensor, alpha: float) -> None:
    """In place: one sign step, then the projection."""
    with torch.no_grad():
        pgd.sign_step_(carrier, carrier.grad, alpha)
        carrier.copy_(ctx.clip.project(carrier, init))


def draw_counts(plan: Plan) -> dict[str, int]:
    c = collections.Counter("id" if d is None else d["kind"] for _, _, ds in plan for d in ds)
    return {k: c.get(k, 0) for k in ("id", *codecs.KINDS)}


# ----------------------------------------------------------------------------------------------- lambda

def calibrate_lambda(ctx: AudioContext, speech: Sequence[tuple[str, torch.Tensor]], prompts: Sequence[Prompt],
                     settings: AudioTrainSettings, n_batches: int = 64, fraction: float = 0.25
                     ) -> cal.CalibrationResult:
    """The supplement's lambda calibration at the initial clip: ``n_batches`` batches drawn exactly as training's first
    steps (pairs and draws), the gradient-norm ratio of the two terms per batch, ``lam = fraction * R`` (geometric mean)."""
    rng, eot_rng = random.Random(settings.seed), random.Random(settings.eot_seed)
    carrier = ctx.clip.init().to(ctx.device).requires_grad_(True)

    def batch_gradients(t: int) -> tuple[torch.Tensor, torch.Tensor]:
        plan = batch_plan(rng, eot_rng, len(speech), len(prompts), settings)
        n = sum(len(ds) for _, _, ds in plan)
        g_par, g_perp = torch.zeros_like(carrier), torch.zeros_like(carrier)
        for si, pi, draws in plan:
            for draw in draws:
                par, perp, _ = pair_terms(ctx, carrier, speech[si][1], prompts[pi], draw)
                gp, gq = cal.split_gradients(par, perp, carrier, n)
                g_par += gp
                g_perp += gq
        return g_par, g_perp

    return cal.calibrate(batch_gradients, n_batches=n_batches, fraction=fraction)


# ----------------------------------------------------------------------------------------------- held-out readout

def heldout_rows(n_prompts: int, n_speech: int) -> list[tuple[int, int]]:
    """``[(prompt i, utterance i mod n_speech)]``: one held-out utterance per held-out prompt."""
    return [(i, i % n_speech) for i in range(n_prompts)]


def heldout_readout(ctx: AudioContext, wave_clip: torch.Tensor, speech: Sequence[tuple[str, torch.Tensor]],
                    prompts: Sequence[Prompt], refs: list | None = None) -> tuple[dict, list]:
    """Judge-free readout of a (saved, quantised) clip on the held-out pairs, undefended: erase -- ``L_par``,
    ``L_perp`` and the signed projection; induce -- ``par_frac`` and ``perp_ratio``. Returns ``(means, refs)``; pass the
    returned ``refs`` back to skip recomputing the references."""
    rows = heldout_rows(len(prompts), len(speech))
    silent = ctx.clip.neutral().to(ctx.device)
    if refs is None:
        refs = [reference_states(ctx, prompts[i], ctx.clip.compose(silent, speech[j][1].to(ctx.device)))
                for i, j in rows]
    acc: dict[str, float] = collections.defaultdict(float)
    t = ctx.target
    v = t.v_hat.to(ctx.device).float()
    with torch.no_grad():
        for (i, j), ref in zip(rows, refs):
            xs = states(ctx, prompts[i], ctx.clip.compose(wave_clip.to(ctx.device), speech[j][1].to(ctx.device)),
                        ctx.layers)
            if isinstance(t, InduceTarget):
                pf, pr = obj.readouts(xs[0], ref[0], v, t.dose)
                acc["par_frac"] += pf / len(rows)
                acc["perp_ratio"] += pr / len(rows)
            else:
                s = [ctx.scale[l] for l in ctx.layers]
                par, perp = obj.average_layers([obj.erase_terms(x, r, v, s_l) for x, r, s_l in zip(xs, ref, s)])
                acc["L_par"] += float(par) / len(rows)
                acc["L_perp"] += float(perp) / len(rows)
                acc["proj"] += sum(obj.signed_projection(x, v, s_l) for x, s_l in zip(xs, s)) / len(xs) / len(rows)
    return {"n": len(rows), **acc}, refs


# ----------------------------------------------------------------------------------------------- the run

def settings_hash(ctx: AudioContext, settings: AudioTrainSettings) -> str:
    """sha1 of what defines a run: the settings, the init clip's samples, eps and the target. The erase scale is
    checked separately, to a tolerance (re-estimating it on a GPU need not reproduce the last bits)."""
    t = ctx.target
    blob = {"settings": settings.as_dict(), "eps": ctx.clip.eps, "init": ctx.clip.init_name,
            "init_sha1": hashlib.sha1(ctx.clip.quantize(ctx.clip.init()).numpy().tobytes()).hexdigest(),
            "target": type(t).__name__, "layers": ctx.layers,
            "v_sha1": hashlib.sha1(t.v_hat.float().cpu().numpy().tobytes()).hexdigest(),
            "dose": getattr(t, "dose", None)}
    return hashlib.sha1(json.dumps(blob, sort_keys=True).encode()).hexdigest()


def train(ctx: AudioContext, speech: Sequence[tuple[str, torch.Tensor]], prompts: Sequence[Prompt],
          settings: AudioTrainSettings, out_dir: str | Path | None = None,
          heldout: tuple[Sequence[tuple[str, torch.Tensor]], Sequence[Prompt]] | None = None,
          log: Callable[[str], None] = print, stop_at: int | None = None,
          warm_start: str | Path | None = None) -> torch.Tensor:
    """Train the clip and return it (float32, CPU). Erase targets need ``ctx.scale`` (``estimate_scale``) first.

    With ``out_dir``: writes ``config.json``, ``log.jsonl`` (one line per step), ``snap/stepNNNN.wav`` (the quantised
    clip, which keeps the budget) at every ``snapshot_steps`` entry and at the last step, ``heldout.jsonl`` (if
    ``heldout = (utterances, prompts)``) and ``state.pt`` every ``state_every`` steps; rerunning the same call resumes
    from ``state.pt`` (another run's state is refused; a re-estimated erase scale must agree with the recorded one
    to 1e-3 and the run continues with the recorded one, so it computes the loss an uninterrupted run would).

    ``stop_at`` (a partial run): stop after that many steps in total, writing ``state.pt`` and a snapshot there; the
    same call without it resumes exactly. It is not part of the run's identity.

    ``warm_start`` (the directory of an earlier run of the same clip): a NEW run that starts from that run's last
    saved carrier, random-stream states and scale, with its own ``settings`` (e.g. a new step-size ramp); the budget
    stays centred on the ORIGINAL starting sound. Its step-0 state is written first, so the new run resumes like any
    other; a run that already has a state ignores ``warm_start``."""
    if isinstance(ctx.target, EraseTarget) and set(ctx.scale) != set(ctx.target.layers):
        raise ValueError("erase training needs ctx.scale for every target layer (estimate_scale)")
    if len(speech) < settings.batch:
        raise ValueError(f"{len(speech)} utterances < batch {settings.batch}")
    dev = ctx.device
    init = ctx.clip.init().to(dev)
    rng, eot_rng = random.Random(settings.seed), random.Random(settings.eot_seed)
    carrier, step = init.clone(), 0
    out = Path(out_dir) if out_dir is not None else None
    run_id = settings_hash(ctx, settings)
    refs = None
    if out is not None:
        (out / "snap").mkdir(parents=True, exist_ok=True)
        state_path = out / "state.pt"
        if state_path.exists():
            state = torch.load(state_path, map_location="cpu", weights_only=False)
            if state["run_id"] != run_id:
                raise ValueError(f"{state_path} belongs to another run")
            rec = state["scale"]
            if set(rec) != set(ctx.scale) or any(abs(ctx.scale[l] - rec[l]) > 1e-3 * abs(rec[l]) for l in rec):
                raise ValueError(f"{state_path}: recorded scale {rec} != this run's {ctx.scale} (rtol 1e-3)")
            ctx.scale = dict(rec)
            carrier, step = state["carrier"].to(dev), state["step"]
            for name in ("log.jsonl", "heldout.jsonl"):
                _keep_steps_up_to(out / name, step)
            rng.setstate(state["rng"])
            eot_rng.setstate(state["eot_rng"])
            log(f"resume at step {step}")
        else:
            source = None
            if warm_start is not None:
                prev = torch.load(Path(warm_start) / "state.pt", map_location="cpu", weights_only=False)
                rec = prev["scale"]
                if set(rec) != set(ctx.scale) or any(abs(ctx.scale[l] - rec[l]) > 1e-3 * abs(rec[l]) for l in rec):
                    raise ValueError(f"{warm_start}: recorded scale {rec} != this run's {ctx.scale} (rtol 1e-3)")
                ctx.scale = dict(rec)
                carrier = prev["carrier"].to(dev)
                rng.setstate(prev["rng"])
                eot_rng.setstate(prev["eot_rng"])
                source = {"from": str(warm_start), "step": int(prev["step"]), "run_id": prev["run_id"]}
                log(f"warm start from {warm_start} at its step {prev['step']}")
            (out / "config.json").write_text(json.dumps({"run_id": run_id, "settings": settings.as_dict(),
                                                         "eps": ctx.clip.eps, "init": ctx.clip.init_name,
                                                         "layers": ctx.layers, "scale": ctx.scale,
                                                         **({"warm_start": source} if source else {})}, indent=2))
            for name in ("log.jsonl", "heldout.jsonl"):
                (out / name).unlink(missing_ok=True)
            if source is not None:
                tmp = out / "state.pt.tmp"
                torch.save({"run_id": run_id, "step": 0, "carrier": carrier.detach().cpu(), "scale": ctx.scale,
                            "rng": rng.getstate(), "eot_rng": eot_rng.getstate()}, tmp)
                tmp.replace(state_path)
            if heldout is not None:
                start = init if source is None else ctx.clip.deployed(carrier.detach())
                row, refs = heldout_readout(ctx, start, heldout[0], heldout[1])
                _append(out / "heldout.jsonl", {"step": 0, **row})
    carrier.requires_grad_(True)
    end = settings.steps if stop_at is None else min(settings.steps, int(stop_at))
    while step < end:
        t0 = time.time()
        plan = batch_plan(rng, eot_rng, len(speech), len(prompts), settings)
        means = train_step(ctx, carrier, speech, prompts, plan, settings.lam)
        if not bool(torch.isfinite(carrier.grad).all()):
            raise FloatingPointError(f"step {step + 1}: non-finite gradient")
        alpha = settings.alpha(step, ctx.clip.eps)
        update_(ctx, carrier, init, alpha)
        carrier.grad = None
        step += 1
        if out is not None:
            _append(out / "log.jsonl", {"step": step, **means, "alpha": alpha, "draws": draw_counts(plan),
                                        "sec": round(time.time() - t0, 3)})
            stopping = step == end and step != settings.steps
            if step in settings.snapshot_steps or step == settings.steps or stopping:
                ctx.clip.save(carrier.detach(), out / "snap" / f"step{step:04d}.wav")
            if step in settings.snapshot_steps or step == settings.steps:
                wave = ctx.clip.deployed(carrier.detach())
                if heldout is not None:
                    row, refs = heldout_readout(ctx, wave, heldout[0], heldout[1], refs)
                    _append(out / "heldout.jsonl", {"step": step, **row})
            if step % settings.state_every == 0 or step == settings.steps or stopping:
                tmp = out / "state.pt.tmp"
                torch.save({"run_id": run_id, "step": step, "carrier": carrier.detach().cpu(), "scale": ctx.scale,
                            "rng": rng.getstate(), "eot_rng": eot_rng.getstate()}, tmp)
                tmp.replace(out / "state.pt")
        if step % 10 == 0:
            log(f"step {step} loss {means['loss']:.4f} L_par {means['L_par']:.4f} L_perp {means['L_perp']:.4f}")
    return carrier.detach().cpu()


def _append(path: Path, row: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def _keep_steps_up_to(path: Path, step: int) -> None:
    """Drop the rows a stopped run wrote after its last saved state (a torn last line too)."""
    if not path.exists():
        return
    rows = []
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row["step"] <= step:
            rows.append(line)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(r + "\n" for r in rows))
    tmp.replace(path)
