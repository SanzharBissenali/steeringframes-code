# Third-party code

| directory | upstream | license | how it is used |
|---|---|---|---|
| `persona_vectors/` | https://github.com/safety-research/persona_vectors (Chen et al., 2025) | Apache-2.0 | git submodule pinned at `b8e0f044fe2410a6fad579f38324f03f13b4e917`; run unchanged by `steeringframes.directions.persona` |

After cloning, fetch it with `git submodule update --init --recursive` (if you cloned without `--recurse-submodules`).

Never edit the submodule. `steeringframes.directions.persona` checks the pinned commit and a clean working tree, copies
the extra trait files of this release (`src/steeringframes/directions/traits/`) next to theirs as untracked files, and
applies a small set of declared patches in-process (listed in one place in `directions/persona.py`). To use another
checkout, set `STEERINGFRAMES_PERSONA_REPO=<path>`.

Other upstream code and data (StrongREJECT, JailbreakBench, Emergent Misalignment, SyPr, the HarmBench classifier, MBPP,
COCO, LibriSpeech) are downloaded at pinned commits / revisions and verified by hash; nothing from them is vendored except
the two MIT-licensed judge templates listed in `src/steeringframes/judges/third_party_licenses/`.
