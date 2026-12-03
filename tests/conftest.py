"""Shared pytest helpers for loading archived VERP scripts on CPU without GPU deps."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
VERP_MINIMAL = REPO_ROOT / "results" / "VERP-minimal"
LOCAL_DIR = VERP_MINIMAL / "local"
SFT_DATASET_PATH = VERP_MINIMAL / "server-assets" / "src" / "shopping_grpo" / "training" / "sft" / "dataset.py"
DPO_SCRIPT_PATH = LOCAL_DIR / "dpo_final669.py"
EVAL_DPO_PATH = LOCAL_DIR / "eval_dpo_final669.py"
EVAL_GATE2_PATH = LOCAL_DIR / "eval_gate2_paired.py"
GRPO_SCRIPT_PATH = LOCAL_DIR / "grpo_v1.py"
NF4_SERVER_PATH = LOCAL_DIR / "nf4_branch_server.py"
EVAL_GRPO_CLEAN_PATH = LOCAL_DIR / "eval_grpo_v1_clean.py"
PAIRS_DIR = VERP_MINIMAL / "server-assets" / "dpo-final669-inputs" / "pairs"
FROZEN_IDS_PATH = VERP_MINIMAL / "arms" / "grpo" / "rsi-step3" / "frozen_ids.json"
TRAJ_PATH = VERP_MINIMAL / "arms" / "grpo" / "final-clean-v1" / "trajectories.jsonl"


def make_stub(name: str, *, is_pkg: bool = False, **attrs: Any) -> types.ModuleType:
    """Create a lightweight module stub with optional package path and fallback getattr."""
    mod = types.ModuleType(name)
    if is_pkg:
        mod.__path__ = []
    for key, value in attrs.items():
        setattr(mod, key, value)

    def _missing(attr: str) -> Any:
        if attr.startswith("__"):
            raise AttributeError(attr)
        return type(attr, (), {})

    mod.__getattr__ = _missing
    return mod


def load_module_from_path(
    path: Path,
    module_name: str,
    stubs: dict[str, types.ModuleType] | None = None,
) -> types.ModuleType:
    """Load a Python module from an arbitrary path while temporarily stubbing missing imports."""
    saved: dict[str, types.ModuleType | None] = {}
    to_inject: dict[str, types.ModuleType] = {}

    if stubs:
        for fullname, stub in stubs.items():
            parts = fullname.split(".")
            for idx in range(1, len(parts)):
                parent = ".".join(parts[:idx])
                if parent not in stubs and parent not in to_inject and parent not in sys.modules:
                    to_inject[parent] = make_stub(parent, is_pkg=True)
            to_inject[fullname] = stub

    for name, mod in to_inject.items():
        saved[name] = sys.modules.get(name)
        sys.modules[name] = mod

    prev_module = sys.modules.get(module_name)
    try:
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load module spec for {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        if prev_module is None:
            sys.modules.pop(module_name, None)
        else:
            sys.modules[module_name] = prev_module
        for name, old in saved.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old


@pytest.fixture(scope="session")
def paths() -> dict[str, Path]:
    """Return canonical repository and archive paths for tests."""
    return {
        "repo_root": REPO_ROOT,
        "verp_minimal": VERP_MINIMAL,
        "local_dir": LOCAL_DIR,
        "sft_dataset": SFT_DATASET_PATH,
        "dpo_script": DPO_SCRIPT_PATH,
        "eval_dpo": EVAL_DPO_PATH,
        "eval_gate2": EVAL_GATE2_PATH,
        "grpo_script": GRPO_SCRIPT_PATH,
        "nf4_server": NF4_SERVER_PATH,
        "eval_grpo_clean": EVAL_GRPO_CLEAN_PATH,
        "pairs_dir": PAIRS_DIR,
        "frozen_ids": FROZEN_IDS_PATH,
        "traj": TRAJ_PATH,
    }


@pytest.fixture(scope="session")
def stub_factory():
    """Return the make_stub factory function."""
    return make_stub


@pytest.fixture(scope="session")
def module_loader():
    """Return the load_module_from_path loader function."""
    return load_module_from_path
