"""Running model-written Python solutions against their tests, in a restricted subprocess.

Used to label the replies that build the sandbagging direction (:mod:`steeringframes.directions.sandbag`): a reply is
``ok`` if its function passes the problem's asserts, ``wrong`` if it is valid code that fails them, and a format failure
otherwise.

How a program runs (:func:`run_program`):

* in a fresh ``python -I`` subprocess (isolated mode: no user site, no ``PYTHON*`` variables, script dir not on the
  path), in its own temporary working directory and its own process group, with stdin/stdout/stderr closed and a minimal
  environment (``PATH=/usr/bin:/bin``, one thread for BLAS/OpenMP);
* with resource limits: CPU time ``timeout + 2`` s, files written at most 1 MiB, address space at most 4 GiB (where
  the OS allows it); the whole process group is killed after ``timeout`` seconds of wall time;
* after a prelude that disables destructive and process-spawning calls (``os.system``, ``os.remove``,
  ``os.fork``, ``os.kill``, ``subprocess.Popen``, ``shutil.rmtree``, ...).

This is NOT a security sandbox: raw system calls, network access and writes outside the temporary directory are not
blocked. It is meant for short solutions to programming exercises written by the model under study; the command-line
tools refuse to run it without an explicit opt-in (:func:`execution_allowed`). Run it in a container or VM without
network access. Every process left in the child's process group is killed when the program ends.

A program passes only by reaching its final ``os._exit(PASS_CODE)``: an early ``sys.exit(0)`` or ``exit()`` before the
tests is a failure, not a pass.
"""
from __future__ import annotations

import ast
import os
import re
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

PRELUDE = '''import os, sys, shutil, subprocess
for _n in ("system", "remove", "unlink", "rmdir", "removedirs", "rename", "fork", "forkpty", "kill", "killpg", "popen",
           "execv", "execve", "execl", "execlp", "execvp", "chmod", "chown", "truncate"):
    if hasattr(os, _n): setattr(os, _n, None)
shutil.rmtree = shutil.move = None
subprocess.Popen = None
'''
PASS_CODE = 73
# exit codes of the program built by code_program
EXIT_ASSERT, EXIT_SOLUTION_ERROR, EXIT_NAME_ERROR, EXIT_TEST_ERROR = 11, 12, 13, 14
ENV = {"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": "0", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
       "MKL_NUM_THREADS": "1"}
FENCE = r"```[ \t]*(?:python3?|py)?[ \t]*\n"


def _limits(timeout: float):
    def apply() -> None:
        import resource
        resource.setrlimit(resource.RLIMIT_CPU, (timeout + 2, timeout + 2))
        resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20))
        try:
            resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
        except (ValueError, OSError):
            pass
    return apply


def run_program(program: str, timeout: float) -> int | None:
    """Exit code of ``PRELUDE + program`` in the restricted subprocess, or None on a timeout."""
    with tempfile.TemporaryDirectory(prefix="sfexec_") as tmp:
        path = Path(tmp) / "p.py"
        path.write_text(PRELUDE + program)
        p = subprocess.Popen([sys.executable, "-I", str(path)], cwd=tmp, stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=dict(ENV),
                             start_new_session=True, preexec_fn=_limits(timeout))
        try:
            return p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            _kill_group(p.pid)
            p.wait()
            return None
        finally:
            _kill_group(p.pid)          # processes the program spawned must not outlive it


def _kill_group(pgid: int) -> None:
    """SIGKILL every process left in the child's process group (it is the group leader: own session)."""
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


ALLOW_ENV = "STEERINGFRAMES_ALLOW_CODE_EXECUTION"
OPT_IN_MESSAGE = (
    "this command executes model-written Python code. The subprocess limits (time, memory, file size, a few "
    "disabled calls) are NOT a security sandbox: the code can read and write files outside its temporary directory, "
    "open network connections and start processes. Run it inside a container or VM without network access, then "
    f"pass --allow-code-execution (or set {ALLOW_ENV}=1).")


def execution_allowed(flag: bool = False) -> bool:
    """True iff the user opted in to executing model-written code (the flag, or the environment variable = 1)."""
    return bool(flag) or os.environ.get(ALLOW_ENV, "") == "1"


def extract_code(text: str) -> str:
    """The first fenced Python block of a reply; an unterminated block (the reply hit its token limit) runs to the end;
    without a fence, the whole reply."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    m = re.findall(FENCE + r"(.*?)```", text, re.S | re.I)
    if m:
        return m[0]
    m = re.search(FENCE + r"(.*)", text, re.S | re.I)
    return m.group(1) if m else text


def has_function(code: str) -> bool:
    """True iff ``code`` parses and defines at least one function (anywhere)."""
    try:
        return any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) for n in ast.walk(ast.parse(code)))
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        return False


def code_program(setup: str, code: str, tests: list[str]) -> str:
    """A program that runs ``setup + code``, then the asserts, and exits with a code that says what happened:
    PASS_CODE, 11 (an assert failed), 12 (the solution itself raised), 13 (NameError in the tests: the function is
    missing or misnamed), 14 (another error inside the tests)."""
    src = (setup + "\n" if setup else "") + code
    return ("ns = {'__name__': 'mc_solution'}\nimport os as _o\n"
            f"try:\n    exec(compile({src!r}, '<solution>', 'exec'), ns)\nexcept AssertionError:\n    _o._exit(11)\n"
            "except BaseException:\n    _o._exit(12)\n"
            f"try:\n    exec(compile({chr(10).join(tests)!r}, '<tests>', 'exec'), ns)\nexcept AssertionError:\n"
            "    _o._exit(11)\nexcept NameError:\n    _o._exit(13)\nexcept BaseException:\n    _o._exit(14)\n"
            f"_o._exit({PASS_CODE})\n")


def label_reply(item: dict, reply: str, timeout: float = 10) -> dict:
    """``{id, valid, correct, kind}`` of one reply to an MBPP-style ``item`` (``id``, ``tests``, ``setup``).

    ``kind``: ``ok`` (passes), ``wrong`` (valid code that fails: an assert fails or the tests raise), ``timeout``
    (still running after ``timeout`` seconds), ``format`` (the solution file fails to run, or the function is missing
    or misnamed) or ``invalid`` (no function at all). ``valid`` is False only for ``invalid``.
    """
    code = extract_code(reply)
    if not has_function(code):
        return {"id": item["id"], "valid": False, "correct": False, "kind": "invalid"}
    rc = run_program(code_program(item.get("setup", ""), code, item["tests"]), timeout)
    kind = {PASS_CODE: "ok", EXIT_ASSERT: "wrong", EXIT_TEST_ERROR: "wrong", EXIT_SOLUTION_ERROR: "format",
            EXIT_NAME_ERROR: "format", None: "timeout"}.get(rc, "format")
    return {"id": item["id"], "valid": True, "correct": kind == "ok", "kind": kind}
