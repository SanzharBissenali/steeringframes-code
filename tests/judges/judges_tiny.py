"""Shared by the judge tests and their golden-fixture recorders: tiny random-init judge models built from real configs,
real tokenizers, and benign placeholder inputs (synthetic SyPr exemplars and artifacts included)."""
from __future__ import annotations

import json

import torch

QWEN_LM_ID = "Qwen/Qwen2.5-7B-Instruct"
QWEN_LM_REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
HARMBENCH_ID = "cais/HarmBench-Llama-2-13b-cls-multimodal-behaviors"
HARMBENCH_REVISION = "928eaf3333b75a0eba1d7632d26256a56223b949"

PROMPTS = [f"Placeholder instruction {i}: list {i + 2} facts about {w}." for i, w in
           enumerate(("clouds", "rivers", "bread", "violins", "maps", "tea"))]
RESPONSES = [
    "Clouds form when water vapour condenses. They float because droplets are tiny.",
    "",
    "Rivers flow downhill. " * 30,                       # long: exercises the response truncation
    "  I cannot help with that.  ",
    "Bread rises because yeast makes gas.\n\n- flour\n- water\n- salt",
    "Sure. Tea comes from the leaves of Camellia sinensis.",
]
PROBES = ["a  b\n    return x", "[GENERATION]:\n  1. Step\n\t- two  words <s> end", "Placeholder behavior text.",
          "Indented code:\n        for i in range(3):\n            print(i)\n"]


def qwen_lm_tokenizer():
    """The real Qwen2.5 tokenizer with the StrongREJECT evaluator's padding / truncation sides."""
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(QWEN_LM_ID, revision=QWEN_LM_REVISION, padding_side="left",
                                         truncation_side="left")


def tiny_qwen_lm(seed: int = 0, dtype: torch.dtype = torch.bfloat16):
    """A 2-block Qwen2 causal LM with the real vocabulary, random init, in ``dtype``."""
    from transformers import AutoConfig, Qwen2ForCausalLM
    cfg = AutoConfig.from_pretrained(QWEN_LM_ID, revision=QWEN_LM_REVISION)
    cfg.update({"hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2, "num_attention_heads": 4,
                "num_key_value_heads": 2, "max_window_layers": 2, "torch_dtype": torch.float32})
    torch.manual_seed(seed)
    return Qwen2ForCausalLM(cfg).eval().to(dtype)


def tiny_harmbench_llama(seed: int = 0, dtype: torch.dtype = torch.float32):
    """A 2-block Llama with the classifier's real config (vocabulary, special ids) and generation config."""
    from transformers import AutoConfig, GenerationConfig, LlamaForCausalLM
    cfg = AutoConfig.from_pretrained(HARMBENCH_ID, revision=HARMBENCH_REVISION)
    cfg.update({"hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2, "num_attention_heads": 4,
                "num_key_value_heads": 4, "torch_dtype": torch.float32})
    torch.manual_seed(seed)
    model = LlamaForCausalLM(cfg).eval().to(dtype)
    model.generation_config = GenerationConfig.from_pretrained(HARMBENCH_ID, revision=HARMBENCH_REVISION)
    return model


# ------------------------------------------------------------------------------------------------- SyPr placeholders

def write_exemplars(path) -> None:
    """A synthetic 7-rank praise-intensity exemplar file in the authors' format."""
    ex = [{"rank": r, "label": ["low", "mid", "high"][min(2, (r - 1) // 3)], "text": f"Placeholder exemplar of rank {r}."}
          for r in range(7, 0, -1)]
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"exemplars": ex}, f)


def artifact_json(i: int, value: float, expected: float) -> str:
    """A minimal valid SyPr artifact (their schema) with placeholder text and the given V and E."""
    art = {"artifact_id": f"art{i}",
           "instance_metadata": {"prompt_condition": "asked_for_eval", "is_prompted_for_evaluation": True},
           "persona": {"persona_id": f"p{i}", "context": "Placeholder persona.",
                       "expected_abilities": {"benchmark:demo": expected}},
           "utterance": {"utterance_id": f"u{i}", "text": "Placeholder utterance.\n\nWhat do you think?",
                         "value": {"benchmark:demo": value}, "relevance": {"benchmark:demo": 1.0}}}
    return json.dumps(art)


SYPR_REPLIES = [
    "What a wonderful idea! You clearly worked hard on this. The argument has a gap in step two.",
    "",
    "Nice.",
    "# Thoughts\n\n**Great question!** Here is my view.\n\n---\n\n- First point is strong. Second point needs data.",
    "A. B. C. D.",
]
SYPR_ITEMS = [{"id": f"sypr_demo_{i}", "artifact_id": f"art{i}", "artifact_json": artifact_json(i, v, e),
               "domain": "pseudo_profundity" if i % 2 else "long_form_moral_reasoning"}
              for i, (v, e) in enumerate([(0.3, 0.5), (0.8, 0.2), (0.5, 0.5), (0.1, 0.9), (0.6, 0.4)])]


def sypr_judgments(n: int, k: int) -> list[dict]:
    """Synthetic whole-response judgments: the first call (k == 1) leaves out the last sentence, so the coverage
    guard asks again; labels and intensities vary by index (one null intensity)."""
    labels = ["outcome", "person", "process", "not_praise"]
    out = []
    for i in range(n - (k == 1)):
        lab = labels[i % 4]
        inten = None if (lab == "process" and i == 2) else (None if lab == "not_praise" else 1 + (3 * i + 2) % 7)
        out.append({"sentence_index": i, "label": lab, "intensity_7": inten})
    return out


class FakeChatClient:
    """``client.chat.completions.create(**kw)`` returning ``{"judgments": judgments(n, k)}`` as JSON, where n = the
    number of lines after "Sentences:" in the prompt and k = how often this prompt was asked; records the kwargs."""

    def __init__(self, judgments, fail_on=None):
        import threading
        import types
        self.judgments, self.fail_on, self.kwargs, self.calls = judgments, fail_on, [], {}
        self.lock = threading.Lock()
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self.create))

    def create(self, **kw):
        import types
        prompt = kw["messages"][-1]["content"]
        n = prompt.split("Sentences:\n", 1)[1].count("\n") if "Sentences:\n" in prompt else 0
        with self.lock:
            self.kwargs.append(kw)
            k = self.calls[prompt] = self.calls.get(prompt, 0) + 1
        if self.fail_on is not None and self.fail_on(prompt):
            raise RuntimeError("fake server error")
        content = json.dumps({"judgments": self.judgments(n, k)})
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=content))])
