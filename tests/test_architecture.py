"""The modules import in one direction, so each one can be read without the modules above it."""

import ast
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[1] / "src" / "prob_reco_school"
LAYERS = [
    {"detector", "events", "priors", "spline", "style"},  # sizes, records and rules that stand alone
    {"light", "neutrinos"},  # physics: the paths of the photons, and where the events come from
    {"classical", "drawing", "npe", "simulation"},  # tools: each one answers one question
    {"reconstruction"},  # NPE for the events of the detector
]
LAYER = {name: i for i, names in enumerate(LAYERS) for name in names}


def imports(module: str) -> list[tuple[str, str]]:
    """Return every (module, name) that a module takes from this package, also inside of functions."""
    tree = ast.parse((SOURCE / f"{module}.py").read_text(encoding="utf-8"))
    nodes = [node for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.level]
    return [(node.module or alias.name, alias.name) for node in nodes for alias in node.names]


def test_every_module_has_a_layer():
    assert {path.stem for path in SOURCE.glob("*.py")} - {"__init__"} == set(LAYER)


@pytest.mark.parametrize("module", sorted(LAYER))
def test_a_module_imports_only_public_names_of_lower_layers(module: str):
    for source, name in imports(module):
        assert LAYER[source] < LAYER[module], f"{module} imports {source}, which is not in a lower layer"
        assert not name.startswith("_"), f"{module} imports the private name {name} of {source}"
