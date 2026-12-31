"""The notebooks are complete, clean and without syntax errors. The gaps are marked."""

import ast
import json
import re
from pathlib import Path

import pytest
from IPython.core.inputtransformer2 import TransformerManager

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["0a_detector", "0b_npe", "1_reconstruction", "2_reliability", "3_oscillation"]
GAP = "# your code here"


def cells(name: str) -> list[dict]:
    return json.loads((ROOT / "notebooks" / f"{name}.ipynb").read_text(encoding="utf-8"))["cells"]


def python_code(cell: dict) -> str:
    """Return the code of a cell, with the commands of Jupyter (``!`` and ``%``) as calls of ``get_ipython()``."""
    return TransformerManager().transform_cell("".join(cell["source"]))


@pytest.mark.parametrize("name", NAMES)
def test_every_code_cell_can_be_read_by_python(name: str):
    for cell in cells(name):
        if cell["cell_type"] == "code":
            ast.parse(python_code(cell))


@pytest.mark.parametrize("name", NAMES)
def test_the_first_cell_prepares_colab_and_does_nothing_elsewhere(name: str):
    first, *others = [python_code(cell) for cell in cells(name) if cell["cell_type"] == "code"]
    commands = []

    class Shell:
        system = staticmethod(commands.append)
        run_line_magic = staticmethod(lambda magic, line: commands.append(f"{magic} {line}"))

    exec(first, {"get_ipython": Shell})
    assert not commands
    exec(first.replace('"google.colab" in sys.modules', "True"), {"get_ipython": Shell})
    assert any("pip install" in command for command in commands)
    needs_events = any('DATA / "simulation"' in cell for cell in others)
    assert any("make_data.py" in command for command in commands) == needs_events


@pytest.mark.parametrize("name", NAMES)
def test_every_notebook_has_gaps_and_no_outputs(name: str):
    code = [cell for cell in cells(name) if cell["cell_type"] == "code"]
    assert any(GAP in "".join(cell["source"]) for cell in code)
    assert not any(cell["outputs"] for cell in code)


def test_the_readme_leads_to_every_notebook_and_page():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for path in [*(ROOT / "notebooks").glob("[0-9]*.ipynb"), *(ROOT / "docs").glob("*.md")]:
        assert path.relative_to(ROOT).as_posix() in readme


PAGES = ["README.md", *(f"docs/{p.name}" for p in sorted((ROOT / "docs").glob("*.md")))]


@pytest.mark.parametrize("page", [*PAGES, *(f"notebooks/{name}.ipynb" for name in NAMES)])
def test_local_links_and_pictures_exist(page: str):
    path = ROOT / page
    if path.suffix == ".ipynb":
        text = "\n".join("".join(cell["source"]) for cell in cells(path.stem))
    else:
        text = path.read_text(encoding="utf-8")
    targets = re.findall(r"\]\(([^)#\s]+)[^)]*\)", text) + re.findall(r'(?:src=|Image\()"([^"]+)"', text)
    for target in targets:
        if not target.startswith(("http://", "https://", "mailto:")):
            assert (path.parent / target).exists(), f"{page} points to {target}, which does not exist"
