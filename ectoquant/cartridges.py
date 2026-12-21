"""Cartridge choice for any engine: the MLX engine (engine.py) checks every file against the model's fingerprint itself;
an engine with only set_cartridges (the native runners through engine_cuda.py, which refuse a file made for
another model when it is added) gets the same names, folders and library through python/cartridge_select.py here.
ectoquant chat and ectoquant serve go through these functions, so both engines take the same requests.

ECTOQUANT_CARTRIDGES means the same for every engine: extra folders to search for cartridges by name, separated by
the path separator (python/cartridge_select.py). It loads nothing by itself; --ecpl and --folder choose what is
loaded."""

from __future__ import annotations

import re
import sys
from pathlib import Path

PY_DIR = Path(__file__).resolve().parents[1] / "python"
if str(PY_DIR) not in sys.path:
    sys.path.insert(0, str(PY_DIR))

import cartridge_select as C  # noqa: E402


class UnknownCartridge(ValueError):
    """A requested cartridge that is in no library folder. The message names it and the cartridges that are
    available, and never a folder, so a server can send it to a client as it is."""

    def __init__(self, name: str, available):
        self.name, self.available = name, list(available)
        super().__init__(f"unknown cartridge {name}; available: {', '.join(['base', *self.available])}")


def _key(engine) -> str:
    return Path(engine.model_path).stem


def _home(engine) -> Path:
    """The model's own folder (models/qwen3.5-9b/ holds identity.ecpl next to the .ecqf), searched first."""
    return Path(engine.model_path).resolve().parent


def _lookup(engine, name: str) -> Path:
    try:
        return C.lookup(name, None if name.endswith(".ecpl") or hasattr(engine, "find_cartridges") else _home(engine), _key(engine))
    except FileNotFoundError:
        shown = Path(name).name if name.endswith(".ecpl") else name
        raise UnknownCartridge(shown, [n for n, _, _ in library(engine)]) from None


def find(engine, spec, folder=None) -> list:
    """Cartridge files for spec ("a + b", "base", a list of names or .ecpl paths) or, with spec None, for folder (its
    .ectoquant file, else the cartridges made for its git repository). Raises UnknownCartridge for a name that is in
    no library folder, and ValueError for any other problem (an engine with a fingerprint check also refuses a file
    made for another model here)."""
    if spec is not None:
        names = C.parse_line(spec) if isinstance(spec, str) else [str(n) for n in spec if str(n) != "base"]
        paths = [_lookup(engine, n) for n in names]
        if hasattr(engine, "find_cartridges") and paths:
            return engine.find_cartridges([str(p) for p in paths], None)
        return paths
    if hasattr(engine, "find_cartridges"):
        return engine.find_cartridges(None, folder)
    if folder is None:
        return []
    try:
        return C.resolve(folder, _key(engine), None)[0]
    except (OSError, ValueError) as e:
        raise ValueError(str(e)) from None


_HOME = str(Path.home())
_SEG = r"[^\s,;()'\"\\/]+(?: [^\s,;()'\"\\/]+)*"
_DIRS = re.compile(rf"(?<![\w:/.])(?:[A-Za-z]:[\\/]|/(?=[^/\s]))(?:{_SEG}[\\/])+")
_ROOT_TAIL = re.compile(r"/_(?:[\\/][^\s,;()'\"\\/]+(?: [^\s,;()'\"\\/]+)*)*(?![\\/])\b")


def public_message(err) -> str:
    """The text of an error for a client of the server: an unknown cartridge as it is (its name and the names
    available), anything else with every folder taken out of file paths (including folder names with spaces), so a
    client never sees this computer's folders."""
    msg = str(err)
    if isinstance(err, UnknownCartridge):
        return msg
    roots = {str(C.ROOT), str(C.ROOT).replace("\\", "/"), _HOME, _HOME.replace("\\", "/")}
    for root in sorted((r for r in roots if r), key=len, reverse=True):
        msg = msg.replace(root, "/_")
    msg = _DIRS.sub("", msg)
    msg = _ROOT_TAIL.sub("", msg)
    return msg.replace("/_", "")


def library(engine) -> list:
    """(name, path, metadata) of the cartridges in the library folders for this model (an engine without a
    fingerprint check lists every one there; its runner refuses one made for another model when it is applied)."""
    if hasattr(engine, "library"):
        return engine.library()
    out, seen = [], set()
    for d in [_home(engine)] + C.library_dirs(_key(engine)):
        for f in sorted(d.glob("*.ecpl")) if d.is_dir() else []:
            try:
                _, meta = C.header(f)
            except (OSError, ValueError):
                continue
            if f.stem not in seen:
                seen.add(f.stem)
                out.append((f.stem, f, meta))
    return out


def current(engine) -> list[str]:
    return [str(p) for p in (engine.cartridges or [])]


def label(engine) -> str:
    """The cartridges in use, "a + b", or "base"."""
    if hasattr(engine, "plates"):
        return engine.plates.label()
    return " + ".join(Path(p).stem for p in current(engine)) or "base"


def apply(engine, paths) -> bool:
    """Use exactly these cartridges, in order ([] for the base model). Returns True when the set changed; the
    conversation cache is then dropped, because it was computed with the other set."""
    if hasattr(engine, "plates"):
        return engine.set_cartridges(paths)
    if current(engine) == [str(p) for p in paths]:
        return False
    try:
        engine.set_cartridges([str(p) for p in paths])
    finally:
        engine.reset()
    return True


def generate(engine, cartridges=None, **params):
    """engine.generate with the cartridge set for this request applied first (None keeps the one in use)."""
    if hasattr(engine, "plates"):
        return engine.generate(cartridges=cartridges, **params)
    if cartridges is not None:
        apply(engine, cartridges)
    return engine.generate(**params)
