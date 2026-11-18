"""Print a notebook's text outputs (for quick review in a terminal)."""
import sys
import nbformat

for path in sys.argv[1:]:
    nb = nbformat.read(path, as_version=4)
    print(f"===== {path}")
    for i, c in enumerate(nb.cells):
        if c.cell_type != "code":
            continue
        for o in c.get("outputs", []):
            txt = o.get("text") or o.get("data", {}).get("text/plain") or ""
            if o.get("output_type") == "error":
                txt = "ERROR " + o.get("ename", "") + ": " + o.get("evalue", "")
            if txt:
                print(f"--- cell {i}\n{txt[:1800]}")
