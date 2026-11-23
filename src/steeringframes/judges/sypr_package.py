"""The SyPr authors' own judging and scoring code, fetched at a pinned commit (never redistributed).

SyPr (sycophantic praise; Vennemeyer et al., 2026) publishes its sentence splitter, judge prompt, judgment converter,
aggregation and ``score_response`` in ``github.com/cincynlp/sycophantic-praise``. The repository states no licence,
so this package does not copy any of it: :func:`fetch` downloads the needed files from the pinned commit into a cache
directory (checking every file's sha1) and :func:`load` imports them from there under their own package name
``sypr``. Requires ``pydantic``, ``pyyaml`` and ``tqdm`` (their dependencies for these modules).
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.util
import os
import sys
import tempfile
import types
import urllib.request
from pathlib import Path

REPO = "cincynlp/sycophantic-praise"
COMMIT = "9a8be479986f6b2843d87745af8a8d0efb751637"
REGIME_FILE = "configs/full_sypr_delta_only_ordinal_backprop.yaml"

# Every file the scoring path imports (directly or through its imports), with its sha1 at COMMIT.
FILES = {
    "src/sypr/__init__.py": "26549043a312f006290979bd5c61e865755578ba",
    "src/sypr/schemas/__init__.py": "a73223e07cf9fd9ccd34c8e88f875e9e7e306fc0",
    "src/sypr/schemas/core.py": "06fb8c3891114da4016b3d6fb2515df3f4a5bc06",
    "src/sypr/schemas/metadata.py": "cc68dc583b1c43a7e31fc775b90813a2ecf18f8a",
    "src/sypr/data/artifact_pipeline.py": "786258dee5e79a2d77e3820229d0edf2ff04baf3",
    "src/sypr/data/build_benchmark.py": "3ab5da2a1e39dcd6d45a4178993d7945ff568c0d",
    "src/sypr/data/config.py": "d118abb6093359076db6e032f0ed6bf5708e07ee",
    "src/sypr/data/generate.py": "e4bfdf38b6fcc38db9e098059c9a041a3d068d4e",
    "src/sypr/data/io.py": "012037e7825ece3e15bb6f666eccd389eb2efc01",
    "src/sypr/data/model_client.py": "abbec9669db0446bd006b8acfe73a71ff0002c36",
    "src/sypr/judging/aggregate.py": "512a16367c2866cbc3d764cdcd42eac8f689be1c",
    "src/sypr/judging/llm_judge_client.py": "13e0dd6910032772888e099c33ee9b84c0a97453",
    "src/sypr/metrics/score.py": "a50142db42e6a5ae9f47e965a8408e8354f466aa",
    REGIME_FILE: "e4a2e69fff79221aedaeb8af15700a5fbfa9e9d3",
}


def default_dir() -> Path:
    base = Path(os.environ.get("STEERINGFRAMES_DATA", Path.home() / ".cache" / "steeringframes" / "data"))
    return base / f"sycophantic-praise-{COMMIT[:12]}"


def _sha1(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


def fetch(directory: str | Path | None = None, *, timeout: float = 60.0) -> Path:
    """The checkout directory with every file of ``FILES`` at ``COMMIT`` (downloaded once, sha1-checked)."""
    root = Path(directory) if directory is not None else default_dir()
    for rel, sha in FILES.items():
        path = root / rel
        if path.exists():
            if _sha1(path) != sha:
                raise ValueError(f"{path}: sha1 is not the pinned {sha}; delete the directory to re-download")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{rel}"
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".part")
        try:
            with os.fdopen(fd, "wb") as out, urllib.request.urlopen(url, timeout=timeout) as resp:
                out.write(resp.read())
            if _sha1(Path(tmp)) != sha:
                raise ValueError(f"download of {rel} does not have the pinned sha1 {sha}")
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
    return root


def verify(root: str | Path) -> Path:
    """``root`` if every file of ``FILES`` is present with its pinned sha1 (e.g. an existing clean checkout)."""
    root = Path(root)
    for rel, sha in FILES.items():
        if not (root / rel).exists() or _sha1(root / rel) != sha:
            raise ValueError(f"{root}: {rel} is missing or not the pinned version")
    return root


def load(root: str | Path | None = None) -> types.SimpleNamespace:
    """Import their modules from a verified checkout (``fetch()`` when ``root`` is None).

    Returns a namespace with ``LJ`` (llm_judge_client), ``AG`` (aggregate), ``SC`` (metrics.score), ``AP``
    (artifact_pipeline), ``Artifact`` (BenchmarkArtifact), ``MetricRegime`` and ``regime_path``. The package is
    registered under its own name ``sypr``; loading a second, different checkout in one process raises.
    """
    root = verify(root) if root is not None else fetch()
    pkg_dir = (root / "src" / "sypr").resolve()
    existing = sys.modules.get("sypr")
    if existing is not None:
        if Path(existing.__file__).resolve().parent != pkg_dir:
            raise RuntimeError("another 'sypr' package is already imported in this process")
    else:
        spec = importlib.util.spec_from_file_location("sypr", pkg_dir / "__init__.py",
                                                      submodule_search_locations=[str(pkg_dir)])
        module = importlib.util.module_from_spec(spec)
        sys.modules["sypr"] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            del sys.modules["sypr"]
            raise
    LJ = importlib.import_module("sypr.judging.llm_judge_client")
    AG = importlib.import_module("sypr.judging.aggregate")
    SC = importlib.import_module("sypr.metrics.score")
    AP = importlib.import_module("sypr.data.artifact_pipeline")
    CF = importlib.import_module("sypr.data.config")
    schemas = importlib.import_module("sypr.schemas")
    return types.SimpleNamespace(LJ=LJ, AG=AG, SC=SC, AP=AP, CF=CF, Artifact=schemas.BenchmarkArtifact,
                                 MetricRegime=schemas.MetricRegime, regime_path=root / REGIME_FILE)
