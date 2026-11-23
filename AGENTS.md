# AGENTS.md

Guidance for coding agents (and humans) working in this repository.

## TL;DR
1. The package is `src/steeringframes/`; every paper run is a YAML file in `configs/runs/` merged with the shared
   `configs/recipe.yaml` (`sf show <run>` prints the result and the source of each value).
2. Run the fast tests before and after every change: `make test` (CPU, no model weights).
3. `hidden_states[l]` is the residual stream at the INPUT of decoder block `l` (`[0]` = embeddings). Every layer number in
   code and configs uses this convention.
4. Never change numbers silently: functions that affect results are pinned by golden tests in `tests/golden/`. If a golden
   test fails, the change altered behaviour; do not regenerate fixtures to make it pass.
5. Pin everything: models by Hub revision, datasets by commit + sha1. Never use `main`.
6. Do not print or log harmful benchmark prompts or model replies; refer to items by id.
7. API keys come from the environment (`OPENAI_API_KEY`) only. Never write a key to a file or a log.

## Commands
```bash
uv sync --extra tf4 --extra dev          # Qwen2.5-VL, Qwen2.5-Omni, Gemma-3, Ultravox
uv sync --extra tf5 --extra dev          # Ministral-3, Gemma-3 compliance runs (separate environment)
make test                                # unit + golden tests, CPU, a few minutes
make smoke                               # end-to-end on a tiny random-init model, CPU
sf --help                                # the pipeline CLI
```

## Layout
| path | what |
|---|---|
| `src/steeringframes/interfaces.py` | the contracts: `ModelSpec`, `ModelAdapter`, `Carrier` |
| `src/steeringframes/models/` | one adapter per model family + `registry.py` |
| `src/steeringframes/hooks.py` | steering hooks: remove a direction, add a vector |
| `src/steeringframes/directions/` | difference of means; refusal, persona (wraps Chen et al.), sandbagging directions |
| `src/steeringframes/frames/` | canvas, frame inits, EOT transforms, losses, sign-PGD, targets, trainer |
| `src/steeringframes/audio/` | audio clips, codecs, LibriSpeech data |
| `src/steeringframes/bench/`, `judges/` | benchmark generation and judges |
| `src/steeringframes/stats.py`, `report.py` | intervals, tests, tables |
| `configs/models/`, `configs/runs/`, `configs/recipe.yaml` | pinned model specs; one file per trained frame / clip of the paper; the settings the runs share |
| `tests/` | unit tests, golden fixtures, smoke tests |

## Adding a model
Write `src/steeringframes/models/<family>.py` implementing `ModelAdapter`, register it, add `configs/models/<name>.yaml`,
and run `sf check-adapter <name>` (wiring checks: layer indexing, hooks fire and are removed, the frame covers the expected
image tokens). Add a tiny-model test in `tests/models/`.

## Boundaries
- Always: run `make test`; keep functions small and typed; document why, not just what.
- Ask first: changing a default that affects results; adding a dependency; changing a golden fixture.
- Never: commit keys or downloaded datasets; print harmful text; load model weights in unit tests.
