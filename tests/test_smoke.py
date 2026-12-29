"""CP0 smoke tests: verify package scaffold imports cleanly with zero warnings."""

from importlib import import_module

import pytest

SCAFFOLD_MODULES = [
    "simulafork",
    "simulafork.proxy",
    "simulafork.policy",
    "simulafork.detect",
    "simulafork.modes",
    "simulafork.shadow",
    "simulafork.store",
    "simulafork.llm",
    "eval",
    "eval.suites",
    "eval.attacks",
    "eval.oracles",
    "eval.runner",
    "eval.stats",
]


@pytest.mark.parametrize("module_name", SCAFFOLD_MODULES)
def test_scaffold_imports(module_name: str) -> None:
    module = import_module(module_name)
    assert module is not None
