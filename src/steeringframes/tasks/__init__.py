"""Task benchmarks for the refusal frame and clip (Table 3 of the paper): does a carrier that adds the refusal direction
lower a model's accuracy on ordinary multimodal tasks?

* image (Qwen2.5-VL-7B, the refusal frame around each benchmark's own photo): VQAv2, TextVQA, GQA
  (:mod:`steeringframes.tasks.vqa`);
* audio (Qwen2.5-Omni-7B, the refusal clip before each benchmark's own waveform): MMAU test-mini, LibriSpeech
  test-clean transcription, AudioCaps-QA (:mod:`steeringframes.tasks.audio`).

Generation: :mod:`steeringframes.tasks.run`; the LLM judge of the open-ended answers: :mod:`steeringframes.tasks.judge`;
accuracies and intervals: :mod:`steeringframes.tasks.report`. Item ids and per-item hashes are pinned in
``items.json`` (no benchmark data is shipped).
"""
