"""Discovery of the analysis modules in mirlab/analysis/.

Every .py file there (except __init__.py and files starting with "_") is an
analysis. A module can declare, at top level:

    NAME = "FFT (dB)"                          # label in the menus
    CATEGORY = "Spectral"                      # menu group
    PARAMS = [("frame_length", 0), ("x", 1.0)] # (name, default), argv order

The values are read with ast, without importing the module, so the list is
instant even though the analyses import slow libraries (librosa, bokeh).
The default value fixes the type (int or float).
"""
import ast
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
ANALYSIS_DIR = PACKAGE_DIR / "analysis"
ROOT_DIR = PACKAGE_DIR.parent

# menu order of the categories; anything else goes at the end, under its own name
CATEGORY_ORDER = ["File Info", "Levels & Dynamics", "Spectral", "Time Domain", "Dynamical Systems", "Stereo"]
DEFAULT_CATEGORY = "Other"


def discover():
    """Return a list of dicts {id, name, category, params:[{name, default}]},
    sorted by category (CATEGORY_ORDER) and then by file name."""
    found = []
    for path in sorted(ANALYSIS_DIR.glob("*.py")):
        if path.stem.startswith("_"):
            continue
        name = path.stem.replace("_", " ").title()
        category = DEFAULT_CATEGORY
        params = []
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in tree.body:
                if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                        and isinstance(node.targets[0], ast.Name):
                    key = node.targets[0].id
                    if key == "NAME":
                        name = str(ast.literal_eval(node.value))
                    elif key == "CATEGORY":
                        category = str(ast.literal_eval(node.value))
                    elif key == "PARAMS":
                        params = [(str(n), v) for n, v in ast.literal_eval(node.value)]
        except (SyntaxError, ValueError):
            pass  # broken file: stays in the list, without parameters
        found.append({"id": path.stem, "name": name, "category": category,
                      "params": [{"name": n, "default": v} for n, v in params]})

    def order(a):
        cat = a["category"]
        idx = CATEGORY_ORDER.index(cat) if cat in CATEGORY_ORDER else len(CATEGORY_ORDER)
        return (idx, cat, a["id"])

    return sorted(found, key=order)


def cast_args(analysis, raw_args):
    """Turn raw strings into argv strings using the defaults' types.
    Empty or missing values fall back to the default. Raises ValueError
    with the parameter name on a bad value."""
    out = []
    for i, p in enumerate(analysis["params"]):
        cast = type(p["default"])
        raw = raw_args[i].strip() if i < len(raw_args) else ""
        if raw == "":
            out.append(str(p["default"]))
            continue
        try:
            value = cast(float(raw)) if cast is int else cast(raw)
        except ValueError:
            raise ValueError(p["name"])
        out.append(str(value))
    return out
