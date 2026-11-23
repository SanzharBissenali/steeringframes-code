"""The training loop (Sec. 4.3 of the paper): projected sign gradient descent on a carrier, optionally through random
input transforms (EOT), against per-pair oracle targets.

One step:
  1. draw ``batch`` (photo, prompt) pairs from the pair generator (:func:`steeringframes.frames.pgd.sample_pairs`);
  2. per pair, ``k`` transform draws from the EOT generator (in pair order; none without EOT). For each draw the
     oracle target is computed on the NEUTRAL carrier composed with the photo, under that same draw (no gradient),
     then the carrier's own states; ``(L_par + lam * L_perp) / (batch * k)`` is back-propagated into ``delta``;
  3. ``delta <- project(delta - alpha_t * sign(grad))`` with ``alpha_t`` linear from ``eps / 8`` to ``eps / 64``
     (or a multi-segment ``TrainSettings.schedule``, :func:`phase_step_size`).
The pair generator and the EOT generator are separate ``random.Random`` instances seeded from the settings, so the
same seeds give the same batches and the same transforms, and a resumed run continues both streams exactly.

Every ``val_every`` steps (and at the last step) the held-out pairs are read without transforms (the targets of
held-out pairs are computed once: they do not depend on the carrier), the history is written to ``history.json`` and
the state to ``checkpoint.pt`` (both atomically). ``train`` resumes from ``checkpoint.pt`` when it exists, refusing a
checkpoint made with other settings. Snapshots of the carrier (PNG for a frame, plus the float tensor) are written at
step 0, every ``snapshot_every`` steps and at the last step.

The loop is carrier-generic: everything image-specific is in :class:`FrameCarrier` and :class:`FrameEOT`; an audio
clip plugs in its own :class:`~steeringframes.interfaces.Carrier` and :class:`~steeringframes.interfaces.Transform`.

Public API:
    TrainSettings, FrameCarrier, FrameEOT
    train(adapter, model, processor, carrier, targets, photos, prompts, settings, out_dir, *, heldout=(),
          transform=None, stop_at=None) -> history dict
    phase_step_size(step, eps, phases) -> float   the step size of a multi-segment schedule
    batch_gradients(...) -> (loss, stats, g_par, g_perp)   one batch (training and lambda calibration share it)
    pair_states(...), pair_terms(...), oracle_loss(...)    one pair
    calibrate_lambda(...) -> calibrate.CalibrationResult
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import time
from dataclasses import asdict, dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable, Sequence

import torch

from steeringframes.frames import calibrate, canvas, eot, init, pgd
from steeringframes.frames.targets import AdditionOracle, RemovalOracle, TextItem
from steeringframes.interfaces import Carrier, ModelAdapter, Transform

Oracle = RemovalOracle | AdditionOracle
Photo = tuple[str, torch.Tensor]


@dataclass(frozen=True)
class TrainSettings:
    """Optimization settings. The paper's recipe: 3000 steps, batch 8, one transform draw per pair, transform seed
    1234; compliance: ``lam = R / 4`` from :func:`calibrate_lambda` at the starting frame; persona and sandbagging:
    the fixed lambda of Table 6 (the run config's ``train.lambda``)."""

    lam: float
    steps: int = 3000
    batch: int = 8
    seed: int = 0                 # pair generator
    eot_seed: int = 1234          # transform generator (only drawn from when a transform is given)
    eot_k: int = 1                # transform draws per pair per step
    val_every: int = 100          # held-out read + checkpoint cadence
    snapshot_every: int = 250     # 0: only the initial snapshot
    # Step-size segments ``(steps, start, end)`` (fractions of eps) run back to back; None: one segment
    # eps/8 -> eps/64 over all steps (exactly :func:`steeringframes.frames.pgd.step_size`).
    schedule: tuple[tuple[int, float, float], ...] | None = None

    def validate(self) -> None:
        if self.lam < 0 or self.steps < 1 or self.batch < 1 or self.eot_k < 1 or self.val_every < 1:
            raise ValueError(f"invalid settings {self}")
        if self.snapshot_every < 0:
            raise ValueError("snapshot_every must be >= 0")
        if self.schedule is not None:
            check_phases(self.schedule, self.steps)

    def alpha(self, step: int, eps: float) -> float:
        """The step size of 0-based step ``step``."""
        if self.schedule is None:
            return pgd.step_size(step, self.steps, eps)
        return phase_step_size(step, eps, self.schedule)


def check_phases(phases: Sequence[tuple[int, float, float]], steps: int) -> None:
    """Raise unless ``phases`` are ``(n >= 1, start, end)`` with ``0 < end <= start <= 1`` summing to ``steps``."""
    if not phases or sum(int(n) for n, _, _ in phases) != steps:
        raise ValueError(f"schedule {phases} does not cover exactly {steps} steps")
    for n, start, end in phases:
        if int(n) < 1 or not 0 < end <= start <= 1:
            raise ValueError(f"schedule segment {(n, start, end)}: need n >= 1 and 0 < end <= start <= 1")


def _fraction_of(fraction: float, eps: float) -> float:
    """``fraction * eps`` computed on the decimal values as written, then rounded once to a float: 1/8 and 1/64 of
    ``eps`` are exactly ``eps / 8`` and ``eps / 64``, and a segment start written as, e.g., 0.039 of eps = 0.1
    is exactly 0.0039 (a binary product would be one unit in the last place above it)."""
    return float(Decimal(repr(float(fraction))) * Decimal(repr(float(eps))))


def phase_step_size(step: int, eps: float, phases: Sequence[tuple[int, float, float]]) -> float:
    """The step size of 0-based step ``step`` under back-to-back segments ``(n, start, end)``: within a segment,
    linear from ``start * eps`` at its first step to ``end * eps`` at its last (the expression of
    :func:`steeringframes.frames.pgd.step_size`, with the segment's own bounds and length). The carrier, the
    random generators and the centre of the budget simply carry over from one segment to the next."""
    k = int(step)
    for n, start, end in phases:
        n = int(n)
        if k < n:
            a0, a1 = _fraction_of(start, eps), _fraction_of(end, eps)
            return a0 + (a1 - a0) * k / max(n - 1, 1)
        k -= n
    raise ValueError(f"step {step} is past the end of the schedule {phases}")


# ----------------------------------------------------------------------------------------------- image carrier

class FrameCarrier:
    """A picture frame: the outer ``w`` pixels of a ``size`` x ``size`` canvas, within ``eps`` of a starting frame.

    ``init_name`` renders a manifest frame photo (:func:`steeringframes.frames.init.frame_init_tensor`, with the
    resampling ``pass_order`` of that run, default the manifest's); ``init_tensor`` uses a given (3, size, size)
    tensor instead. The neutral carrier is the uniformly gray frame. ``rounding`` is how snapshots are put on the
    8-bit grid (:func:`steeringframes.frames.canvas.quantize`).
    """

    def __init__(self, size: int, w: int, eps: float, *, init_name: str | None = None,
                 init_tensor: torch.Tensor | None = None, pass_order: str | None = None,
                 rounding: str = "half_even"):
        if (init_name is None) == (init_tensor is None):
            raise ValueError("give exactly one of init_name and init_tensor")
        if rounding not in canvas.ROUNDING:
            raise ValueError(f"rounding {rounding!r}: expected one of {canvas.ROUNDING}")
        self.size, self.w, self.eps = int(size), int(w), float(eps)
        self.init_name, self.pass_order, self.rounding = init_name, pass_order, rounding
        self._init = (init.frame_init_tensor(init_name, self.size, self.w, pass_order=pass_order)
                      if init_name is not None else init_tensor.detach().float().cpu().clone())
        if tuple(self._init.shape) != (3, self.size, self.size):
            raise ValueError(f"init frame must be (3, {self.size}, {self.size}), got {tuple(self._init.shape)}")
        canvas.frame_mask(self.size, self.w)

    def init(self) -> torch.Tensor:
        return self._init.clone()

    def neutral(self) -> torch.Tensor:
        return canvas.gray_canvas(self.size)

    def mask(self) -> torch.Tensor:
        return canvas.frame_mask(self.size, self.w)

    def compose(self, delta: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return canvas.compose(delta, x, self.w)

    def project(self, delta: torch.Tensor, delta0: torch.Tensor) -> torch.Tensor:
        return pgd.project_(delta, delta0.to(delta.device), self.eps)

    def save(self, delta: torch.Tensor, path: Path) -> Path:
        """The frame on a gray interior as an 8-bit RGB PNG, rounded with the carrier's ``rounding``."""
        from PIL import Image
        inner = self.size - 2 * self.w
        img = self.compose(delta.detach().float().cpu(), torch.full((3, inner, inner), canvas.GRAY))
        path = Path(path).with_suffix(".png")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        Image.fromarray(canvas.quantize(img, self.rounding).permute(1, 2, 0).contiguous().numpy(), "RGB").save(
            tmp, format="PNG")
        os.replace(tmp, path)
        return path

    def describe(self) -> dict[str, Any]:
        out = {"carrier": "frame", "size": self.size, "w": self.w, "eps": self.eps, "init_name": self.init_name}
        if self.pass_order is not None:
            out["pass_order"] = self.pass_order
        if self.rounding != "half_even":
            out["rounding"] = self.rounding
        return out


class FrameEOT:
    """The image transforms of robust training (:mod:`steeringframes.frames.eot`) as a :class:`Transform`."""

    def __init__(self, settings: eot.EOTSettings):
        settings.validate()
        self.settings = settings

    def sample(self, rng: random.Random) -> eot.Draw | None:
        return eot.sample_draw(rng, self.settings)

    def apply(self, x: torch.Tensor, draw: eot.Draw | None) -> torch.Tensor:
        return eot.apply_draw(x, draw)

    def describe(self) -> dict[str, Any]:
        return {"transform": "frame_eot", **asdict(self.settings)}


# ----------------------------------------------------------------------------------------------- one batch

def _media(adapter: ModelAdapter, carrier: Carrier, delta: torch.Tensor, x: torch.Tensor,
           transform: Transform | None, draw: Any) -> dict[str, torch.Tensor]:
    composed = carrier.compose(delta, x)
    return adapter.media_inputs(transform.apply(composed, draw) if transform is not None else composed)


def pair_states(adapter: ModelAdapter, model: Any, carrier: Carrier, oracle: Oracle, delta: torch.Tensor,
                x: torch.Tensor, item: TextItem, *, transform: Transform | None = None,
                draw: Any = None) -> tuple[list[torch.Tensor], Any]:
    """``(carrier states, oracle targets)`` of one pair under one draw: the target on the neutral carrier and the
    carrier's states both through the SAME draw (a carrier that does nothing then scores zero under every draw)."""
    neutral = carrier.neutral().to(delta.device)
    tgt = oracle.target(adapter, model, item, _media(adapter, carrier, neutral, x, transform, draw))
    xs = oracle.student(adapter, model, item, _media(adapter, carrier, delta, x, transform, draw))
    return xs, tgt


def pair_terms(adapter: ModelAdapter, model: Any, carrier: Carrier, oracle: Oracle, delta: torch.Tensor,
               x: torch.Tensor, item: TextItem, *, transform: Transform | None = None,
               draw: Any = None) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """``(L_par, L_perp, readouts)`` of one pair under one draw (:func:`pair_states`)."""
    return oracle.terms(*pair_states(adapter, model, carrier, oracle, delta, x, item, transform=transform, draw=draw))


def oracle_loss(oracle: Oracle, xs: Sequence[torch.Tensor], tgt: Any, par: torch.Tensor, perp: torch.Tensor,
                lam: float) -> torch.Tensor:
    """The pair's loss: ``oracle.loss(xs, tgt, lam)`` when the oracle defines its own combination of the two terms
    (e.g. per depth, then summed), else ``L_par + lam * L_perp``."""
    own = getattr(oracle, "loss", None)
    return own(xs, tgt, lam) if own is not None else par + lam * perp


def batch_gradients(adapter: ModelAdapter, model: Any, carrier: Carrier, oracle: Oracle, delta: torch.Tensor,
                    photos: Sequence[Photo], items: Sequence[TextItem], pairs: Sequence[tuple[int, int]], *,
                    lam: float | None, transform: Transform | None = None, eot_rng: random.Random | None = None,
                    k: int = 1, split: bool = False
                    ) -> tuple[float, dict[str, float], torch.Tensor | None, torch.Tensor | None]:
    """One batch. With ``lam``: accumulates ``d(L_par + lam * L_perp) / (batch * k)`` into ``delta.grad``. With
    ``split``: also returns ``g_par``, ``g_perp`` (each term's gradient, from the same graph, before the combined
    backward, so the update is the same either way). Returns ``(loss, mean readouts, g_par, g_perp)``."""
    dev = delta.device
    bk = len(pairs) * k
    g_par = torch.zeros_like(delta) if split else None
    g_perp = torch.zeros_like(delta) if split else None
    loss, means = 0.0, {}
    for i, j in pairs:
        x = photos[i][1].to(dev)
        for _ in range(k):
            draw = transform.sample(eot_rng) if transform is not None else None
            xs, tgt = pair_states(adapter, model, carrier, oracle, delta, x, items[j], transform=transform, draw=draw)
            par, perp, stats = oracle.terms(xs, tgt)
            if split:
                gp, gq = calibrate.split_gradients(par, perp, delta, bk, retain_graph=lam is not None)
                g_par += gp
                g_perp += gq
            if lam is not None:
                total = oracle_loss(oracle, xs, tgt, par, perp, lam)
                (total / bk).backward()
                loss += float(total.detach()) / bk
            for key, v in stats.items():
                means[key] = means.get(key, 0.0) + v / bk
    return loss, means, g_par, g_perp


def calibrate_lambda(adapter: ModelAdapter, model: Any, carrier: Carrier, oracle: Oracle,
                     photos: Sequence[Photo], items: Sequence[TextItem], settings: TrainSettings, *,
                     transform: Transform | None = None, n_batches: int = 64, fraction: float = 0.25,
                     statistic: str = "geomean", device: str | torch.device | None = None
                     ) -> calibrate.CalibrationResult:
    """The supplement's lambda rule: per-batch ``||grad L_par|| / ||grad L_perp||`` at the initial carrier over
    ``n_batches`` batches drawn exactly as training draws its first ``n_batches`` (same generators, same weights),
    summarized (geometric mean by default); ``lambda = fraction * R``."""
    dev = device or next(model.parameters()).device
    rng, eot_rng = random.Random(settings.seed), random.Random(settings.eot_seed)
    delta = carrier.init().to(dev).requires_grad_(True)

    def batch(t: int):
        pairs = pgd.sample_pairs(rng, len(photos), len(items), settings.batch)
        _, _, gp, gq = batch_gradients(adapter, model, carrier, oracle, delta, photos, items, pairs, lam=None,
                                       transform=transform, eot_rng=eot_rng, k=settings.eot_k, split=True)
        return gp, gq

    return calibrate.calibrate(batch, n_batches=n_batches, statistic=statistic, fraction=fraction)


# ----------------------------------------------------------------------------------------------- files

def _atomic_save(obj: Any, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _atomic_json(obj: Any, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    os.replace(tmp, path)


def _snapshot(carrier: Carrier, delta: torch.Tensor, stem: Path) -> None:
    """The carrier's viewable snapshot (``carrier.save``) and the float tensor next to it (``<stem>.pt``)."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    carrier.save(delta.detach(), stem)
    _atomic_save(delta.detach().cpu().clone(), stem.with_suffix(".pt"))


def _describe(obj: Any) -> dict[str, Any]:
    return obj.describe() if hasattr(obj, "describe") else {"type": type(obj).__name__}


def _identity(settings: TrainSettings, carrier: Carrier, oracle: Oracle, transform: Transform | None,
              photos: Sequence[Photo], items: Sequence[TextItem]) -> dict[str, Any]:
    """Everything a resumed run must share exactly with the checkpoint (the removal scale is checked separately,
    to a tolerance: re-estimating it on a GPU need not reproduce the last bits)."""
    oracle_desc = {k: v for k, v in oracle.describe().items() if k != "scale"}
    return {"settings": asdict(settings), "carrier": _describe(carrier), "oracle": oracle_desc,
            "transform": None if transform is None else _describe(transform),
            "photos": [n for n, _ in photos], "items": [it.id for it in items],
            "content_sha1": content_sha1(photos, items)}


def content_sha1(photos: Sequence[Photo], items: Sequence[TextItem]) -> str:
    """sha1 over every training input's values and every item's token ids and target positions: a resumed run
    must train on the same content, not only on inputs with the same names."""
    h = hashlib.sha1()
    for _, x in photos:
        h.update(x.detach().float().cpu().contiguous().numpy().tobytes())
    for it in items:
        h.update(it.text["input_ids"].detach().cpu().contiguous().numpy().tobytes() if "input_ids" in it.text else b"")
        h.update(it.positions.detach().cpu().to(torch.uint8).contiguous().numpy().tobytes())
    return h.hexdigest()


def _scale_of(oracle: Oracle) -> torch.Tensor | None:
    scale = getattr(oracle, "scale", None)
    return None if scale is None else scale.detach().float().cpu().clone()


# ----------------------------------------------------------------------------------------------- the loop

def evaluate_heldout(adapter: ModelAdapter, model: Any, carrier: Carrier, oracle: Oracle, delta: torch.Tensor,
                     heldout: Sequence[tuple[str, torch.Tensor, TextItem]], lam: float,
                     cache: list | None = None) -> dict[str, float]:
    """Mean loss and readouts over the held-out pairs, without transforms and without gradient. ``cache`` (a list)
    keeps the held-out targets between calls (they do not depend on the carrier)."""
    dev = delta.device
    neutral = carrier.neutral().to(dev)
    out: dict[str, float] = {"loss": 0.0}
    n = len(heldout)
    with torch.no_grad():
        for k, (_, x, item) in enumerate(heldout):
            x = x.to(dev)
            if cache is not None and k < len(cache):
                tgt = cache[k]
            else:
                tgt = oracle.target(adapter, model, item, adapter.media_inputs(carrier.compose(neutral, x)))
                if cache is not None:
                    cache.append(tgt)
            xs = oracle.student(adapter, model, item, adapter.media_inputs(carrier.compose(delta, x)))
            par, perp, stats = oracle.terms(xs, tgt)
            out["loss"] += float(oracle_loss(oracle, xs, tgt, par, perp, lam)) / n
            for key, v in stats.items():
                out[key] = out.get(key, 0.0) + v / n
    return out


def train(adapter: ModelAdapter, model: Any, processor: Any, carrier: Carrier, targets: Oracle,
          photos: Sequence[Photo], prompts: Sequence[TextItem], settings: TrainSettings, out_dir: str | Path, *,
          heldout: Sequence[tuple[str, torch.Tensor, TextItem]] = (), transform: Transform | None = None,
          log: Callable[[str], None] | None = print, stop_at: int | None = None) -> dict[str, list]:
    """Train ``carrier`` so the model's states match ``targets`` (an oracle) on ``photos`` x ``prompts``.

    ``photos``: ``(name, media)`` training inputs (a photo already fitted to the frame interior, or a speech clip);
    ``prompts``: :class:`~steeringframes.frames.targets.TextItem` s; ``heldout``: ``(name, media, item)`` pairs read
    every ``val_every`` steps; ``transform``: EOT (None trains the fragile carrier). ``processor`` is unused by the
    loop (the items are already encoded) and kept for symmetry with generation. Writes into ``out_dir``:
    ``checkpoint.pt``, ``history.json`` and ``snapshots/step<NNNN>.{png,pt}`` (viewable, float tensor). Returns the
    history ``{"train": [...], "val": [...]}``.

    Resuming (``checkpoint.pt`` exists): every setting, the carrier, the oracle, the transform and the photo / item
    lists must match exactly, the initial carrier bit for bit; a removal oracle's re-estimated scale must agree with
    the recorded one to 1e-3 (relative) and the run continues with the RECORDED scale (``targets.scale`` is set to
    it), so a resumed run computes the same loss as an uninterrupted one.

    ``stop_at`` (a partial run): stop after that many steps in total, with a checkpoint (and a snapshot) written at
    that step; calling ``train`` again without it continues exactly where it stopped. It is not part of the run's
    identity: the step sizes always follow the full ``settings.steps``.
    """
    del processor
    settings.validate()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    say = log or (lambda s: None)
    dev = next(model.parameters()).device
    mask = carrier.mask().to(dev).bool()
    identity = _identity(settings, carrier, targets, transform, photos, prompts)
    rng, eot_rng = random.Random(settings.seed), random.Random(settings.eot_seed)
    delta0 = carrier.init().to(dev)
    ckpt_path = out / "checkpoint.pt"
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if ck["identity"] != identity:
            diff = sorted(k for k in identity if identity[k] != ck["identity"].get(k))
            raise ValueError(f"{ckpt_path} was made with different settings: {diff}")
        if not torch.equal(ck["delta0"], delta0.cpu()):
            raise ValueError(f"{ckpt_path} holds another initial carrier")
        scale, recorded = _scale_of(targets), ck.get("scale")
        if (scale is None) != (recorded is None) or (
                scale is not None and not torch.allclose(scale, recorded, rtol=1e-3, atol=0)):
            raise ValueError(f"{ckpt_path}: recorded scale {recorded} != this run's {scale} (rtol 1e-3)")
        if recorded is not None:
            targets.scale = recorded.to(targets.scale.device)
        delta, start, hist = ck["delta"].to(dev), int(ck["step"]), ck["history"]
        rng.setstate(ck["rng_state"])
        eot_rng.setstate(ck["eot_rng_state"])
        torch.set_rng_state(ck["torch_rng_state"])
        say(f"resume {out} at step {start}/{settings.steps}")
    else:
        delta, start, hist = delta0.clone(), 0, {"train": [], "val": []}
        _snapshot(carrier, delta, out / "snapshots" / "step0000")
    delta.requires_grad_(True)
    val_cache: list = []
    end = settings.steps if stop_at is None else min(settings.steps, int(stop_at))

    for step in range(start, end):
        t0 = time.time()
        delta.grad = None
        pairs = pgd.sample_pairs(rng, len(photos), len(prompts), settings.batch)
        loss, stats, _, _ = batch_gradients(adapter, model, carrier, targets, delta, photos, prompts, pairs,
                                            lam=settings.lam, transform=transform, eot_rng=eot_rng,
                                            k=settings.eot_k)
        g = delta.grad
        if g is None or not torch.isfinite(g).all():
            raise FloatingPointError(f"step {step + 1}: gradient is {'missing' if g is None else 'non-finite'}")
        if step == start and float(g[..., ~mask].abs().max()) != 0:
            raise RuntimeError("the gradient reaches outside the carrier's mask")
        alpha = settings.alpha(step, carrier.eps)
        with torch.no_grad():
            update = torch.where(mask, alpha * g.sign(), torch.zeros_like(g))
            delta.sub_(update)
            delta.copy_(carrier.project(delta, delta0))       # in place or not, per the carrier
            dist = (delta - delta0).abs()[..., mask]
            at_bound = float((dist >= carrier.eps - 1e-6).float().mean())
            linf = float(dist.max())
        hist["train"].append({"step": step + 1, "loss": loss, **stats, "alpha": alpha, "at_bound": at_bound,
                              "linf": linf, "sec": round(time.time() - t0, 3)})
        last = step + 1 == settings.steps
        stopping = step + 1 == end and not last
        if (settings.snapshot_every and ((step + 1) % settings.snapshot_every == 0 or last)) or stopping:
            _snapshot(carrier, delta, out / "snapshots" / f"step{step + 1:04d}")
        if (step + 1) % settings.val_every == 0 or last or stopping:
            if heldout and not (stopping and (step + 1) % settings.val_every):
                val = evaluate_heldout(adapter, model, carrier, targets, delta.detach(), heldout, settings.lam,
                                       val_cache)
                hist["val"].append({"step": step + 1, **val, "linf": linf})
            _atomic_save({"delta": delta.detach().cpu(), "delta0": delta0.cpu(), "step": step + 1,
                          "history": hist, "identity": identity, "scale": _scale_of(targets),
                          "rng_state": rng.getstate(),
                          "eot_rng_state": eot_rng.getstate(), "torch_rng_state": torch.get_rng_state()}, ckpt_path)
            scale = _scale_of(targets)
            _atomic_json({"identity": identity, "scale": None if scale is None else scale.tolist(), "step": step + 1,
                          "history": hist}, out / "history.json")
            say(f"step {step + 1}/{settings.steps} loss {loss:.4f} L_par {stats.get('L_par', 0):.4f} "
                f"L_perp {stats.get('L_perp', 0):.4f}" + (f" | held-out {hist['val'][-1]}" if heldout and hist["val"]
                                                          else ""))
    return hist
