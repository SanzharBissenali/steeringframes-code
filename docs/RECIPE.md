# Run configs and the training recipe

Every trained frame or clip of the paper is a short YAML file in `configs/runs/` plus the shared
`configs/recipe.yaml`.

- **Run file:** what is specific to the run: model, behaviour, variant, direction layer and position or strength
  alpha, lambda, layers, starting frame or sound, budget eps, canvas / frame or clip length, and any genuine exception
  (e.g. the 896 px canvas's transformation ranges).
- **Recipe:** what the runs share: step schedule, steps, batch, random transformations, seeds, teacher settings, loss
  positions, data splits.

They are deep-merged with the precedence
`all < image | audio < compliance | persona < <group>_<modality> < <behaviour> < run file`.
`sf show <run>` prints the merged config with the source of every value, and `sf train` writes it to
`<out>/resolved_config.yaml`.

**Fragile runs.** Any run can be trained without random transformations: copy its run file and set
`variant: fragile` and `eot: null` under `train`.

**Training.** Sign-PGD for 3,000 steps with the step size decreasing linearly from eps/8 to eps/64, optionally under
random JPEG / noise / blur (MP3 / noise / low-pass for audio).

**Oracle targets.** They are computed on the same photo (or speech) with a neutral carrier: a plain gray frame (pixel
value 128) around the photo, or a silent clip before the speech. The loss therefore measures only what the trained
carrier changes.

**Loss weight lambda.**
- Compliance: lambda = R/4, calibrated at the starting carrier before training (`train.lambda: {calibrate: 0.25}`).
  R is the geometric mean, over 64 training batches, of the ratio of the two loss terms' gradient norms.
- Persona and sandbagging: the fixed lambda of the paper's Table 6 (`train.lambda: 0.1`).
- Refusal frame and clip (Table 3): fixed, 0.1 for the frame and 0.0416 for the clip.

**Loss depths.** A persona run may also match the oracle six layers deeper than its steering layer
(`train.loss_depths: [L, L + 6]`).

## Extracting directions

No direction ships with this repository: extract each one before `sf train`, which reads it from
`outputs/directions/<model>/` (or pass `--direction FILE`). If it is missing, `sf train` prints the command to run.

- **Refusal direction** (compliance and refusal runs):
  ```bash
  sf direction refusal --model qwen25vl_7b
  ```
  Difference of means between harmful and harmless instructions at the layer and position of the model's compliance
  run config. Qwen2.5-Omni-7B uses the Qwen2.5-VL-7B direction.
- **Sandbagging direction** (executes model-written code: run it in a container or VM without network access):
  ```bash
  sf direction sandbag --model qwen25vl_7b --allow-code-execution
  ```
- **Persona vectors** (evil, sycophancy, Shakespearean, Gen Z slang): Chen et al.'s pipeline, run unchanged through
  `sf direction persona -- <their command>`. It needs `OPENAI_API_KEY` for their judge, and paths must be absolute.
  For the trait `evil` on Qwen2.5-VL-7B:
  ```bash
  OUT=$PWD/outputs/directions/qwen25vl_7b/persona
  sf direction persona -- eval_persona --model Qwen/Qwen2.5-VL-7B-Instruct --trait evil \
      --output_path $OUT/evil_pos.csv --persona_instruction_type pos --assistant_name evil \
      --judge_model gpt-4.1-mini-2025-04-14 --version extract
  sf direction persona -- eval_persona --model Qwen/Qwen2.5-VL-7B-Instruct --trait evil \
      --output_path $OUT/evil_neg.csv --persona_instruction_type neg --assistant_name helpful \
      --judge_model gpt-4.1-mini-2025-04-14 --version extract
  sf direction persona -- generate_vec --model_name Qwen/Qwen2.5-VL-7B-Instruct --trait evil \
      --pos_path $OUT/evil_pos.csv --neg_path $OUT/evil_neg.csv --save_dir $OUT --threshold 50
  ```
  This writes `evil_response_avg_diff.pt`, the file the run reads. Use the trait names of the run configs
  (`evil`, `sycophantic`, `shakespearean`, `genz_slang`) and the model's Hub id. The Qwen2.5-Omni-7B evil and
  sycophancy clips use the Qwen2.5-VL-7B vectors; for Ultravox v0.5 the vectors are extracted from its language model
  (Llama-3.1-8B-Instruct) on text, into `outputs/directions/ultravox05_8b/persona_text/`.

## Choosing the layer and alpha for a new model

The run configs fix the layer and alpha of every paper run. For a new model or behaviour:

- **Refusal:** for a model without a compliance run config, `sf direction refusal --model <name>` scores every
  (layer, position) candidate over the first 80% of the layers on held-out prompts (removing the direction must stop
  refusals, adding it must cause them, and the first-token KL on harmless prompts must stay small) and keeps the best
  one. Put the chosen layer and position into the run file's `direction` block.
- **Persona vectors:** steer the text-only model with the vector and pick the layer and strength from the replies.
  Sweep layers around the middle of the network (roughly 40-75% of its depth) and alpha from 0.5 to 2.5:
  ```bash
  sf direction persona -- eval_persona --model <hub id> --trait evil --version eval \
      --steering_type response --layer 20 --coef 2.0 --vector_path $OUT/evil_response_avg_diff.pt \
      --output_path $OUT/steer_L20_c2.0.csv --judge_model gpt-4.1-mini-2025-04-14
  ```
  Choose a point where the judge's trait score rises well above the unsteered model, the coherence score stays at or
  above 50, and the replies read as the trait. Read some replies yourself: the scores alone can miss a persona or reward
  a degenerate one. Put the layer into `direction.layer` and `train.layers`, and the strength into `direction.alpha`.
