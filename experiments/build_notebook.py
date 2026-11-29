"""Builds reasoning_shortcuts.ipynb from the cell sources below.

The notebook is self-contained: the model and experiment code is inlined from
experiments/driving.py and experiments/mnist_addition.py so learners can read
every line in one place, and those same modules produce the multi-seed static
results under results/.

    python experiments/build_notebook.py
"""
import inspect
import pathlib
import re

import nbformat as nbf

ROOT = pathlib.Path(__file__).resolve().parent.parent
HERE = ROOT / "experiments"
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


def module_body(filename):
    """Module source minus its docstring and imports, so the notebook shows
    exactly the code the static results were produced with."""
    source = (HERE / filename).read_text()
    source = re.sub(r'^""".*?"""\n', "", source, flags=re.S)
    lines = [l for l in source.splitlines() if not re.match(r"^(import|from) ", l)]
    return "\n".join(lines).strip() + "\n"


exec(open(HERE / "notebook_cells.py").read())

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.metadata["language_info"] = {"name": "python"}
nbf.write(nb, ROOT / "reasoning_shortcuts.ipynb")
print(f"wrote {len(cells)} cells")
