"""Build a Jupyter notebook from a percent-format .py file and run it top to bottom.

    python -m tools.py2nb notebooks/src/03_rain.py         -> notebooks/03_rain.ipynb (executed)

Cells start with '# %%' (code) or '# %% [markdown]' (markdown; lines start with '# ').
Keeping the source as .py makes reviews and diffs readable; the executed .ipynb is what people open.
"""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]


def parse(src: str) -> nbformat.NotebookNode:
    nb = nbformat.v4.new_notebook()
    kind, buf = None, []

    def flush():
        if kind is None:
            return
        text = "\n".join(buf).strip("\n")
        if kind == "md":
            text = "\n".join(line[2:] if line.startswith("# ") else line.lstrip("#") for line in text.splitlines())
            nb.cells.append(nbformat.v4.new_markdown_cell(text))
        elif text:
            nb.cells.append(nbformat.v4.new_code_cell(text))

    for line in src.splitlines():
        if line.startswith("# %%"):
            flush()
            kind, buf = ("md" if "[markdown]" in line else "code"), []
        else:
            buf.append(line)
    flush()
    nb.metadata["kernelspec"] = {"name": "cctv", "display_name": "Python (bangkok-cctv)", "language": "python"}
    return nb


def build(py: Path, execute: bool = True) -> Path:
    nb = parse(py.read_text(encoding="utf-8"))
    out = ROOT / "notebooks" / (py.stem + ".ipynb")
    if execute:
        ExecutePreprocessor(timeout=1800, kernel_name="cctv").preprocess(nb, {"metadata": {"path": str(ROOT / "notebooks")}})
    nbformat.write(nb, out)
    print(f"built {out.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        build(Path(arg).resolve())
