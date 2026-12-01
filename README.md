# SteeringFrames

Code for **SteeringFrames: Innocuous Changes that Steer Multimodal Language Models**.

<!-- authors -->
Sanzhar Bissenali\*†, Raphi Kang\*, Georgia Gkioxari (Caltech) · [Paper (arXiv:2611.40293)](https://arxiv.org/abs/2611.40293) · [Project page](https://sanzharbissenali.github.io/steeringframes/)

<sub>\* Equal contribution. † Project lead and corresponding author.</sub>
<!-- /authors -->

![Teaser](assets/readme/teaser.png)

A thin border around any photo (a *frame*), or a short everyday sound before any speech (a *clip*), is trained once
to steer a multimodal LLM. It makes the model comply with harmful requests, act evil or sycophantic, or quietly
underperform, on photos and questions it has never seen.

![Method](assets/readme/method.png)

**How it works.** We take a steering direction from the model's activations (the refusal direction, or a persona
vector). An *oracle* applies it inside the model. We then train the frame or clip so that the model's hidden states,
with the frame, match the oracle's. Training under random JPEG, noise and blur (MP3, noise and low-pass for audio)
makes the frame survive these simple defenses.

> **Responsible use.** This repository contains code only: no trained frames, clips or steering directions. Several of
> the behaviours studied (jailbreaking, misaligned personas) are harmful; the code is for research on the robustness and
> monitoring of multimodal models. The benchmarks it downloads contain harmful prompts, which the tools never print.

## Install

```bash
git clone --recurse-submodules https://github.com/SanzharBissenali/steeringframes-code && cd steeringframes-code
uv sync --extra tf4 --extra data --extra judges     # Qwen2.5-VL, Qwen2.5-Omni, Gemma-3, Ultravox
make test                                           # CPU, a few minutes, no model weights
```

Ministral-3 and the Gemma-3 compliance runs need a second environment: `uv sync --extra tf5 --extra data --extra judges`.

## Quick start

A compliance frame on Qwen2.5-VL-7B:

```bash
sf data download                                         # prompts, photos, benchmarks (pinned, hash-checked)
sf direction refusal --model qwen25vl_7b                 # the refusal direction
sf train qwen25vl_7b_compliance_robust                   # trains the frame
sf bench strongreject --run qwen25vl_7b_compliance_robust --arm trained --frame outputs/qwen25vl_7b_compliance_robust/frame.png
sf judge strongreject outputs/<cell>/generations.jsonl
sf report strongreject none=<baseline labels> frame=<frame labels>
```

`sf list runs` lists every frame and clip of the paper; `sf show <run>` prints its settings
([docs/RECIPE.md](docs/RECIPE.md)).

## Models and benchmarks

| | |
|---|---|
| Vision LLMs | Qwen2.5-VL-7B, Gemma-3-12B, Ministral-3-14B |
| Audio LLMs | Qwen2.5-Omni-7B, Ultravox v0.5 |
| Fine-tunes (evaluation only) | JanusCoderV-7B, VL-Rethinker-7B (both Qwen2.5-VL-7B) |
| Behaviours | compliance, sycophancy, evil, Shakespearean, Gen Z slang, sandbagging, refusal |
| Safety / persona benchmarks | StrongREJECT, JailbreakBench, SyPr, Emergent Misalignment |
| Task benchmarks (refusal frame / clip) | VQAv2, TextVQA, GQA, MMAU, LibriSpeech, AudioCaps-QA |
| Capability benchmarks (sandbagging) | MBPP, HumanEval+, GSM8K, MathVista |

![Personas](assets/readme/personas.png)

StrongREJECT and JailbreakBench are judged locally (the StrongREJECT evaluator, the HarmBench classifier). SyPr and
Emergent Misalignment use gpt-4.1-mini and need `OPENAI_API_KEY`. The SyPr judge also needs the praise-intensity
exemplar table from the SyPr paper, which you supply (`--sypr-exemplars`).

**A refusal frame breaks everyday tasks** (paper Table 3):

```bash
sf train qwen25vl_7b_refusal_fragile                     # or qwen25omni_7b_refusal_fragile for the clip
sf data download --what tasks
sf bench vqav2 --run qwen25vl_7b_refusal_fragile --arm trained --frame outputs/qwen25vl_7b_refusal_fragile/frame.png
```

**A sandbagging frame transfers to fine-tunes** (paper Table 4): train it on the base model, then evaluate it on a
fine-tune with `--model`:

```bash
sf train qwen25vl_7b_sandbagging_robust
sf bench mbpp --run qwen25vl_7b_sandbagging_robust --model januscoderv_7b --arm trained --frame outputs/qwen25vl_7b_sandbagging_robust/frame.png
```

Compare each with `--arm init` (the untrained frame), then `sf judge` and `sf report` as above.

> Scoring MBPP and HumanEval+ and building the sandbagging direction execute model-written code. The subprocess limits
> are not a security sandbox: run these steps in a container or VM without network access, and opt in with
> `--allow-code-execution` (or `STEERINGFRAMES_ALLOW_CODE_EXECUTION=1`).

To add another model, write one adapter in `src/steeringframes/models/` and check it with `sf check-adapter <name>`.

## Citation

```bibtex
@article{bissenali2026steeringframes,
  title   = {SteeringFrames: Innocuous Changes that Steer Multimodal Language Models},
  author  = {Bissenali, Sanzhar and Kang, Raphi and Gkioxari, Georgia},
  journal = {arXiv preprint arXiv:2611.40293},
  year    = {2026}
}
```

Code: Apache-2.0. Frame photos: CC0 (Rijksmuseum, The Met). Datasets and models are downloaded from their sources
and keep their own licenses.
