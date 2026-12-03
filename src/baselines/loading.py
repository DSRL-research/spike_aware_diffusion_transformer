import sys
from pathlib import Path


def own_namespace(root, names=("layers", "utils")) -> None:
    root = str(root)
    for key in list(sys.modules):
        if key.split(".")[0] in names:
            mod = sys.modules[key]
            where = getattr(mod, "__file__", None) or next(iter(getattr(mod, "__path__", []) or []), "")
            if not str(where).startswith(root):
                del sys.modules[key]
    for p in list(sys.path):
        if p != root and p and any((Path(p) / n).is_dir() for n in names):
            sys.path.remove(p)
    if root in sys.path:
        sys.path.remove(root)
    sys.path.insert(0, root)
