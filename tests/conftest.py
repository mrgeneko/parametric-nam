import os

os.environ.setdefault("PNAM_NO_RUN_RECORD", "1")   # tests must not write to docs/run-log
"""Test fixtures / import shims.

The round-trip acceptance test needs the official `neural-amp-modeler` package,
but its full dependency tree (librosa→numba, pytorch-lightning, …) won't install
on Python 3.13 and is training-only. We install it inference-only:

    pip install neural-amp-modeler --no-deps
    pip install pydantic          # REAL — used in nam type annotations

and fabricate the heavy training-only third-party deps (plus `nam.train`, which
subclasses a Lightning base) via the meta-path finder below, so `nam.models`
imports for inference. If neither nam nor this shim is present, the round-trip
test skips (see importorskip).
"""
import sys, types, importlib.abc, importlib.machinery
from unittest.mock import MagicMock

_BLOCKED_TOP = {"librosa", "numba", "auraloss", "pytorch_lightning", "torchaudio",
                "wavio", "tqdm", "matplotlib", "onnx", "transformers", "sounddevice"}


def _blocked(name: str) -> bool:
    if name.split(".")[0] in _BLOCKED_TOP:
        return True
    return name == "nam.train" or name.startswith("nam.train.")


class _MockFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Return a mock module for any name under a blocked prefix (any depth)."""
    def find_spec(self, name, path, target=None):
        return importlib.machinery.ModuleSpec(name, self) if _blocked(name) else None

    def create_module(self, spec):
        m = types.ModuleType(spec.name)
        m.__dict__["__getattr__"] = lambda n: MagicMock()
        m.__path__ = []  # mark as package so submodule imports resolve
        return m

    def exec_module(self, module):
        pass


# Install once, before any `import nam` in the test session.
if not any(isinstance(f, _MockFinder) for f in sys.meta_path):
    sys.meta_path.insert(0, _MockFinder())


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _isolate_ssh_target(tmp_path, monkeypatch):
    """ssh_target keeps one process-global "active config"; without this a test that configures
    it (directly, or via gate_config.fleet_context) would leak `-F <file>` into every later
    test's ssh/rsync argv assertions, and would write into the real ~/.cache."""
    import ssh_target
    monkeypatch.setattr(ssh_target, "default_cache_dir", lambda: tmp_path / "ssh-cache")
    ssh_target.reset()
    yield
    ssh_target.reset()


# The few tests that need neural-amp-modeler (a dev dep) find it in its own checkout's venv. Appended, so this
# environment's packages still come first.
from pathlib import Path as _Path  # noqa: E402

sys.path.extend(str(p) for p in (_Path.home() / "work" / "neural-amp-modeler" / "venv" / "lib").glob("python*/site-packages"))
