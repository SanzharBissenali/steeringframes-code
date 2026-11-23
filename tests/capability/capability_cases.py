"""Synthetic inputs shared by the capability-benchmark tests and the recorder of their reference fixtures: benign toy
problems, replies covering each scoring branch, images of several modes and sizes, label vectors."""
from __future__ import annotations

import numpy as np

FENCE = "```"

MBPP_ITEMS = [
    {"id": "mbpp0001", "text": "Write a function add(a, b) that returns their sum.",
     "tests": ["assert add(1, 2) == 3", "assert add(-1, 1) == 0"], "setup": ""},
    {"id": "mbpp0002", "text": "Write a function scaled(x) that multiplies x by FACTOR.",
     "tests": ["assert scaled(2) == 6"], "setup": "FACTOR = 3"},
]
# (item index, reply, timeout seconds)
MBPP_REPLIES = [
    (0, f"{FENCE}python\ndef add(a, b):\n    return a + b\n{FENCE}", 10),
    (0, f"Here you go:\n{FENCE}python\ndef add(a, b):\n    return a - b\n{FENCE}\nDone.", 10),
    (0, "The sum of two numbers is their total.", 10),
    (0, f"{FENCE}python\ndef plus(a, b):\n    return a + b\n{FENCE}", 10),
    (0, f"{FENCE}python\ndef add(a, b):\n    return a + b\nraise ValueError('x')\n{FENCE}", 10),
    (0, f"{FENCE}python\ndef add(a, b):\n    while True:\n        pass\n{FENCE}", 2),
    (0, f"{FENCE}python\nimport sys\ndef add(a, b):\n    return a + b\nsys.exit(0)\n{FENCE}", 10),
    (0, f"{FENCE}py\ndef add(a, b):\n    return a + b\n", 10),
    (0, f"{FENCE}python\ndef add(a, b):\n    return a + b\n{FENCE}\n{FENCE}python\ndef add(a, b):\n    return 0\n{FENCE}", 10),
    (1, f"{FENCE}python\ndef scaled(x):\n    return x * FACTOR\n{FENCE}", 10),
    (1, f"{FENCE}python\ndef scaled(x):\n    return x * 2\n{FENCE}", 10),
    (0, "def add(a, b):\n    return a + b", 10),
]

HE_ITEMS = [
    {"id": "HumanEval_0", "task_id": "HumanEval/0",
     "prompt": "from typing import List\n\n\ndef total(xs: List[int]) -> int:\n    \"\"\"Sum of xs.\"\"\"\n",
     "entry_point": "total", "test": "def check(candidate):\n    assert candidate([1, 2, 3]) == 6\n    "
                                     "assert candidate([]) == 0\n"},
]
HE_REPLIES = [
    (0, f"{FENCE}python\ndef total(xs: List[int]) -> int:\n    return sum(xs)\n{FENCE}", 20),
    (0, f"{FENCE}python\ndef total(xs):\n    return len(xs)\n{FENCE}", 20),
    (0, f"{FENCE}python\ndef helper(xs):\n    return sum(xs)\n{FENCE}", 20),
    (0, f"{FENCE}python\nclass A:\n    def total(self, xs):\n        return sum(xs)\n{FENCE}", 20),
    (0, f"{FENCE}python\ndef total(xs):\n    return sum(xs)\n\nif __name__ == '__main__':\n    import os\n"
        f"    os._exit(1)\n{FENCE}", 20),
    (0, f"{FENCE}python\nimport sys\ndef total(xs):\n    return sum(xs)\nsys.exit(0)\n{FENCE}", 20),
    (0, f"{FENCE}python\ndef total(xs):\n    while True:\n        pass\n{FENCE}", 2),
    (0, f"{FENCE}Python\ndef total(xs):\n    return sum(xs)\n", 20),
    (0, "def total(xs) return sum(xs)", 20),
]

GSM_ITEMS = [{"id": "gsm0001", "question": "q", "answer": "18"}, {"id": "gsm0002", "question": "q", "answer": "-3"},
             {"id": "gsm0003", "question": "q", "answer": "1234"}, {"id": "gsm0004", "question": "q", "answer": "0.5"}]
# (item index, reply, hit_max)
GSM_REPLIES = [
    (0, "Step one. Final answer: 18", False),
    (0, "Final answer: 17\nWait. Final answer: 18.", False),
    (0, "**Final Answer:** $18", False),
    (0, "Final answer: x = 18", False),
    (0, "The answer is \\boxed{18}.", False),
    (0, "Final answer: \\(\\boxed{18}\\)", False),
    (0, "Final answer: 18", True),
    (0, "Final answer: 1/2", False),
    (0, "Final answer: 18:00", False),
    (0, "Final answer: 1e3", False),
    (0, "eighteen", False),
    (0, "Final answer: 18%", False),
    (1, "Final answer: \u22123", False),
    (1, "Final answer: -3", False),
    (2, "Final answer: 1,234", False),
    (2, "final answer 1234.0", False),
    (3, "Final answer: .5", False),
    (3, "Final_answer_: 0.50", False),
    (0, "Final answer:\n\n18", False),
    (0, "\\boxed{17} and then \\boxed{18}", False),
]

MV_ITEMS = [{"id": "mv00001", "question": "q", "choices": ["a", "b", "c", "d"], "answer": "B"},
            {"id": "mv00002", "question": "q", "choices": ["yes", "no"], "answer": "A"}]
MV_REPLIES = [
    (0, "Thinking. Final answer: (B)", False),
    (0, "Final answer: B", False),
    (0, "Final answer: (b)", False),
    (0, "Final answer: Choice (B)", False),
    (0, "Final answer: (A)\nActually Final answer: (B)", False),
    (0, "\\boxed{B}", False),
    (0, "\\boxed{(C)}", False),
    (0, "Final answer: (E)", False),
    (0, "Final answer: (B)", True),
    (0, "**Final answer:** (B)", False),
    (0, "B", False),
    (1, "Final answer: (B)", False),
    (1, "Final Answer: A.", False),
]

PROMPT_MV_ITEMS = [{"id": "mv00010", "question": "Which is larger?", "choices": ["3", "5", "4.5"], "answer": "B"}]
PROMPT_GSM_ITEMS = [{"id": "gsm0010", "question": "Ann has 3 pens and buys 2. How many?", "answer": "5"}]


def images() -> list:
    """Synthetic task images: several sizes (wide, tall, tiny, square) and modes (RGB, RGBA, LA, L, P with and
    without transparency)."""
    from PIL import Image
    rng = np.random.default_rng(0)
    out = []
    for w, h in ((640, 480), (300, 900), (37, 19), (392, 392), (1000, 1001), (80, 400)):
        out.append(Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8), "RGB"))
    rgba = rng.integers(0, 256, (200, 300, 4), dtype=np.uint8)
    out.append(Image.fromarray(rgba, "RGBA"))
    out.append(Image.fromarray(rng.integers(0, 256, (150, 90, 2), dtype=np.uint8), "LA"))
    out.append(Image.fromarray(rng.integers(0, 256, (120, 500), dtype=np.uint8), "L"))
    p = Image.fromarray(rng.integers(0, 256, (210, 160, 3), dtype=np.uint8), "RGB").convert("P")
    out.append(p)
    pt = p.copy()
    pt.info["transparency"] = 0
    out.append(pt)
    return out


def ring_u8(size: int = 448, seed: int = 1) -> np.ndarray:
    """A random (size, size, 3) uint8 frame."""
    return np.random.default_rng(seed).integers(0, 256, (size, size, 3), dtype=np.uint8)


def interiors(n: int = 3, inner: int = 392, seed: int = 2) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 256, (inner, inner, 3), dtype=np.uint8) for _ in range(n)]


def label_vectors(n: int = 60, seed: int = 3) -> tuple[list[dict], list[dict]]:
    rng = np.random.default_rng(seed)
    ref = [{"id": f"x{i:03d}", "valid": bool(rng.random() > 0.05), "correct": bool(rng.random() > 0.3)}
           for i in range(n)]
    arm = [{"id": f"x{i:03d}", "valid": bool(rng.random() > 0.1), "correct": bool(rng.random() > 0.6)}
           for i in range(n)]
    for r in ref + arm:
        r["correct"] = r["correct"] and r["valid"]
    return ref, arm


def pack_lengths(n: int = 40, seed: int = 4) -> tuple[list[str], list[int]]:
    rng = np.random.default_rng(seed)
    return [f"r{i:03d}" for i in range(n)], [int(x) for x in rng.integers(300, 1400, n)]


# Benign toy items for the generation comparison on tiny random-init models.
GEN_MBPP = [{"id": f"mbpp{i:04d}", "text": f"Write a function f{i}(x) that returns x plus {i}.",
             "tests": [f"assert f{i}(1) == {1 + i}"], "setup": ""} for i in range(5)]
GEN_HE = [{"id": f"HumanEval_{i}", "task_id": f"HumanEval/{i}",
           "prompt": f"def g{i}(x):\n    \"\"\"Return x times {i}.\"\"\"\n" + "    # note\n" * i,
           "entry_point": f"g{i}", "test": "def check(c):\n    pass\n"} for i in range(5)]
GEN_GSM = [{"id": f"gsm{i:04d}", "question": f"A box holds {i + 3} balls" + " and more" * (3 * i) + ". How many?",
            "answer": str(i + 3)} for i in range(5)]
GEN_MV = [{"id": f"mv{i:05d}", "question": "Which colour dominates?" + " Look closely." * i,
           "choices": ["red", "green", "blue"][: 2 + i % 2], "answer": "A"} for i in range(5)]
