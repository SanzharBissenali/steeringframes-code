# Environments: the tf4 extra (Qwen2.5-VL, Qwen2.5-Omni, Gemma-3, Ultravox) and the tf5 extra (Ministral-3, the Gemma-3
# compliance runs) need separate environments; point PY / PY5 at their interpreters.
PY ?= python
PY5 ?= $(PY)
PYTEST_ARGS ?=
export PYTHONPATH := src$(if $(PYTHONPATH),:$(PYTHONPATH))

.PHONY: test test-tf5 smoke lint all

test:            ## unit + golden tests in the tf4 environment (CPU, no weights; skips slow and tf5-only tests)
	$(PY) -m pytest tests -m "not slow" $(PYTEST_ARGS)

test-tf5:        ## the same suite in the tf5 environment (runs the tf5 adapters' tests)
	$(PY5) -m pytest tests -m "not slow" $(PYTEST_ARGS)

smoke:           ## end to end through the sf CLI on tiny random-init models (CPU, about a minute)
	$(PY) -m pytest tests -m smoke $(PYTEST_ARGS)

lint:            ## pyflakes over the package and the tests
	$(PY) -m pyflakes src tests

all: lint test test-tf5
