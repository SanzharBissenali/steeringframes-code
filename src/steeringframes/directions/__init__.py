"""Steering directions (paper Sec. 3.1 and the supplement).

* :mod:`~steeringframes.directions.diffmeans`: the difference of means (Eq. 1) and the activation readers it uses.
* :mod:`~steeringframes.directions.refusal`: the refusal direction of Arditi et al. (2024): prompts, candidates per
  layer and position, selection by bypass / induce / KL, one resumable function.
* :mod:`~steeringframes.directions.persona`: persona vectors with the released code of Chen et al. (2025), run
  unchanged under a pin and a short list of declared patches; extra traits in ``traits/``.
* :mod:`~steeringframes.directions.sandbag`: the sandbagging direction from MBPP replies under paired system prompts,
  filtered by running the code (:mod:`~steeringframes.directions.code_exec`).

Layer ``L`` of every direction is read at ``hidden_states[L]``, the input of decoder block ``L``.
"""
