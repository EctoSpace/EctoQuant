"""Which model to run: find every model this command can load, let the user pick when there are several, and help
get one when there is none. Standard library only (the download step imports huggingface_hub when it runs).

A model is an .ecqf file with a .sidecars folder of the same name next to it, holding the tokenizer, chat template
and configs, and a config.json whose model_type this engine runs. A Qwen3.5 model (model_type qwen3_5, for the native
runners: CUDA on Windows and Linux, Metal on macOS) may instead keep those files next to the .ecqf in its own folder. Places searched, in order: --models-dir, the
ECTOQUANT_MODELS environment variable, folders remembered in the user's config file, this project's models/ folder,
and the Hugging Face cache.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT_MODELS = ROOT / "models"
REPO = "EctoSpace/Qwen4-35B-A3B-EctoQuant"
REPO_URL = f"https://huggingface.co/{REPO}"
STEM = "qwen4-35b-a3b"
NEEDED_SIDE = ("tokenizer.json", "chat_template.jinja", "generation_config.json", "config.json")
RUNNABLE_TYPES = ("qwen4_moe",)
WINDOWS = sys.platform == "win32"
LINUX = sys.platform.startswith("linux")
NATIVE = WINDOWS or LINUX or sys.platform == "darwin"  # CUDA on Windows/Linux, Metal on macOS
CUDA_TYPES = ("qwen3_5",)  # run by engine_cuda.py on the native runners
CUDA_SIDE = ("tokenizer.json", "chat_template.jinja", "config.json")
DOWNLOAD_GIB = 32.0
GIB = 1024 ** 3


# ---------------------------------------------------------------------------------------------------- what a model is
def sidecars_of(f: Path) -> Path:
    return f.with_name(f.name[: -len(".ecqf")] + ".sidecars")


def side_of(f: Path) -> Path:
    """The folder with a model's tokenizer, template and config: its .sidecars folder, a matching sidecars/<stem>
    folder next to the model or one level up (the layout of Qwen3.8-27B), or (native runners) the model's own folder
    when that holds a config.json (the flat layout of models/qwen3.5-9b/)."""
    side = sidecars_of(f)
    if side.is_dir():
        return side
    stem = f.name[: -len(".ecqf")]
    base_stem = re.sub(r"-v\d+$", "", stem)
    for cand in (f.parent / "sidecars" / stem, f.parent / "sidecars" / base_stem,
                 f.parent.parent / "sidecars" / stem, f.parent.parent / "sidecars" / base_stem):
        if (cand / "config.json").is_file():
            return cand
    if NATIVE and (f.parent / "config.json").is_file():
        return f.parent
    return side


def runnable_types() -> tuple:
    return RUNNABLE_TYPES + (CUDA_TYPES if NATIVE else ())


def model_id(f: Path) -> str:
    """The name the server answers to: the file name plus -ectoquant (qwen4-35b-a3b-ectoquant)."""
    stem = f.name[: -len(".ecqf")]
    return stem if stem.endswith("ectoquant") else f"{stem}-ectoquant"


def problem(f: Path):
    """Why this .ecqf cannot be run here, or None when it can."""
    if not f.is_file():
        return "file not found"
    side = side_of(f)
    if not side.is_dir():
        return f"no {side.name} folder next to it"
    try:
        kind = json.loads((side / "config.json").read_text(encoding="utf-8")).get("model_type")
    except (OSError, ValueError):
        kind = None
    needed = CUDA_SIDE if NATIVE and kind in CUDA_TYPES else NEEDED_SIDE
    missing = [n for n in needed if not (side / n).exists()]
    if missing:
        return f"{side.name} lacks {', '.join(missing)}"
    if kind is None:
        return f"{side.name}/config.json cannot be read"
    if kind not in runnable_types():
        if kind in CUDA_TYPES:
            return f"model type {kind}, which needs the native runner built first"
        return f"model type {kind}, which this command does not run"
    return None


def gib(f: Path) -> float:
    try:
        return f.stat().st_size / GIB
    except OSError:
        return 0.0


def shown(p: Path) -> str:
    """A path as short as it can be said: relative to the current folder, else from ~, else in full."""
    p = Path(p)
    for base, prefix in ((Path.cwd(), ""), (Path.home(), "~" + os.sep)):
        try:
            rel = p.relative_to(base)
            return prefix + str(rel) if str(rel) != "." else (prefix.rstrip(os.sep) or ".")
        except ValueError:
            continue
    return str(p)


def describe(f: Path) -> str:
    return f"Model: {model_id(f)} ({shown(f)}, {gib(f):.1f} GiB)"


# ----------------------------------------------------------------------------------------------- remembered settings
def config_path() -> Path:
    if os.environ.get("ECTOQUANT_CONFIG"):
        return Path(os.environ["ECTOQUANT_CONFIG"])
    if os.name == "nt" and os.environ.get("APPDATA"):
        return Path(os.environ["APPDATA"]) / "ectoquant" / "config.json"
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "ectoquant" / "config.json"


def load_config() -> dict:
    try:
        c = json.loads(config_path().read_text(encoding="utf-8"))
        return c if isinstance(c, dict) else {}
    except (OSError, ValueError):
        return {}


def save_config(c: dict) -> None:
    p = config_path()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(c, indent=1), encoding="utf-8")
    except OSError as e:
        print(f"(could not save {p}: {e.strerror})", file=sys.stderr)


def remember_dir(d: Path) -> bool:
    """Add a folder to the remembered ones. True when it was new."""
    c = load_config()
    dirs = c.get("model_dirs") or []
    key = str(Path(d).resolve())
    if key in dirs:
        return False
    c["model_dirs"] = dirs + [key]
    save_config(c)
    return True


def forget_dir(d: Path) -> bool:
    c = load_config()
    dirs = c.get("model_dirs") or []
    key = str(Path(d).expanduser().resolve())
    if key not in dirs:
        return False
    c["model_dirs"] = [x for x in dirs if x != key]
    save_config(c)
    return True


def remember_last(f: Path) -> None:
    c = load_config()
    key = str(Path(f).resolve())
    if c.get("last_model") != key:
        c["last_model"] = key
        save_config(c)


# ---------------------------------------------------------------------------------------------------------- searching
def hf_hub_cache() -> Path:
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]) / "hub"
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "huggingface" / "hub"


def places(extra=(), use_env=True, use_config=True, use_project=True, use_hf=True) -> list:
    """(folder, where it came from) in search order, each folder once."""
    out = [(Path(d).expanduser(), "--models-dir") for d in extra]
    if use_env:
        out += [(Path(d).expanduser(), "ECTOQUANT_MODELS") for d in os.environ.get("ECTOQUANT_MODELS", "").split(os.pathsep) if d]
    if use_config:
        out += [(Path(d), "remembered") for d in load_config().get("model_dirs") or []]
    if use_project:
        out.append((PROJECT_MODELS, "this project"))
    if use_hf:
        hub = hf_hub_cache()
        out += [(s, "Hugging Face cache") for s in sorted(hub.glob("models--*/snapshots/*")) if s.is_dir()]
    seen, uniq = set(), []
    for d, why in out:
        key = str(d.resolve()) if d.exists() else str(d)
        if key not in seen:
            seen.add(key)
            uniq.append((d, why))
    return uniq


def candidates(d: Path) -> list:
    """.ecqf files in a folder and one folder down, leaving out the extra heads (inside .sidecars folders, or named
    .mtp.ecqf), which are parts of a model and not models."""
    if not d.is_dir():
        return []
    found = []
    for pattern in ("*.ecqf", "*/*.ecqf"):
        try:
            found += [f for f in sorted(d.glob(pattern))
                      if not f.parent.name.endswith(".sidecars") and not f.name.endswith(".mtp.ecqf")]
        except OSError:
            continue
    return found


def scan(dirs) -> tuple:
    """(models that run, [(file, why not)]) over the given folders, each file once."""
    ok, skipped, seen = [], [], set()
    for d in dirs:
        for f in candidates(Path(d)):
            key = str(f.resolve())
            if key in seen:
                continue
            seen.add(key)
            why = problem(f)
            (skipped.append((f, why)) if why else ok.append(f))
    return ok, skipped


def ordered(found: list) -> list:
    """The last model used first, then this project's default, then the rest as found."""
    last = load_config().get("last_model")
    default = str((PROJECT_MODELS / f"{STEM}.ecqf").resolve())

    def rank(f):
        r = str(f.resolve())
        return 0 if r == last else 1 if r == default else 2

    return sorted(found, key=rank)


# -------------------------------------------------------------------------------------------------------- interaction
class Asker:
    """input() that says None at end of input, so a closed stdin never hangs or crashes a menu. It asks only when
    both input and output are a terminal: a run with its output in a log file, or in the background, never waits."""

    def __init__(self, ask=input, tty=None):
        self.ask = ask
        self.tty = (sys.stdin.isatty() and sys.stdout.isatty()) if tty is None else tty

    def __call__(self, prompt: str):
        try:
            return self.ask(prompt)
        except EOFError:
            print()
            return None


def choose(found: list, asker: Asker, out=print):
    """One of several models: Enter takes the first (the one used last time)."""
    found = ordered(found)
    if len(found) == 1:
        return found[0]
    if not asker.tty:
        out(f"{len(found)} models found; using {shown(found[0])}. Pick another with --model FILE "
            "or run in a terminal to choose.")
        return found[0]
    out(f"{len(found)} models found:")
    for i, f in enumerate(found, 1):
        out(f"  {i}) {model_id(f):<28} {gib(f):5.1f} GiB  {shown(f)}{'  (last used)' if i == 1 and _is_last(f) else ''}")
    while True:
        a = asker(f"Which one? 1 to {len(found)} [1]: ")
        if a is None:
            return None
        a = a.strip()
        if not a:
            return found[0]
        if a.isdigit() and 1 <= int(a) <= len(found):
            return found[int(a) - 1]
        out(f"Type a number from 1 to {len(found)}, or press Enter for 1.")


def _is_last(f: Path) -> bool:
    return load_config().get("last_model") == str(f.resolve())


def clean_typed_path(s: str) -> Path:
    """A folder as typed or dragged into a terminal: quotes and backslash-escaped spaces removed, ~ expanded."""
    s = s.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "'\"":
        s = s[1:-1]
    if os.name != "nt":
        s = s.replace("\\ ", " ")
    p = Path(s).expanduser()
    return p.parent if p.suffix == ".ecqf" else p


def manual_steps(dest: Path, in_menu=True) -> str:
    side = f"{STEM}.sidecars"
    lines = [
        "Download it yourself:",
        f"  1. Open {REPO_URL}/tree/main",
        f"  2. Download {STEM}.ecqf (about 30 GiB) and the whole {side} folder.",
        f"  3. Put both into this folder: {dest}",
        "     It should then hold:",
        f"       {STEM}.ecqf",
        f"       {side}{os.sep}config.json, tokenizer.json and the other files",
        f"  Or download into any folder with one command: uv run hf download {REPO} --include \"{STEM}.*\" --local-dir FOLDER",
        "  (for a folder other than the one above, choose 3 next and type that folder)" if in_menu
        else "  (for a folder other than the one above, add --models-dir FOLDER when you run it)",
    ]
    return "\n".join(lines if in_menu else ["  Or " + lines[0][0].lower() + lines[0][1:]] + ["  " + x for x in lines[1:]])


def free_gib(d: Path) -> float:
    p = Path(d)
    while not p.exists() and p != p.parent:
        p = p.parent
    try:
        return shutil.disk_usage(p).free / GIB
    except OSError:
        return 0.0


def hf_login(out=print) -> bool:
    """Log in to Hugging Face in this terminal with the hf command, so the token is saved for later runs."""
    hf = shutil.which("hf", path=str(Path(sys.executable).parent)) or shutil.which("hf")
    out("Paste a Hugging Face access token (read access is enough); make one at https://huggingface.co/settings/tokens")
    try:
        if hf:
            subprocess.run([hf, "auth", "login"], check=False)
        else:
            from huggingface_hub import login

            login()
    except (OSError, ValueError) as e:
        out(f"Login failed: {e}")
        return False
    try:
        from huggingface_hub import get_token

        return bool(get_token())
    except ImportError:
        return False


def download(dest: Path, asker: Asker, out=print, fetch=None):
    """Download the model into dest with huggingface_hub (the library behind the hf command). Returns the model
    file, or None. fetch replaces snapshot_download (the tests pass a stand-in)."""
    need = DOWNLOAD_GIB + 2
    have = free_gib(dest)
    if have < need:
        out(f"Not enough free disk in {shown(dest)}: {have:.0f} GiB free, the download needs about {need:.0f} GiB. "
            "Free some space, or choose 2 and put the files on another disk.")
        return None
    try:
        from huggingface_hub import get_token, snapshot_download
        from huggingface_hub.errors import (
            GatedRepoError,
            HfHubHTTPError,
            RepositoryNotFoundError,
        )
    except ImportError:
        out("huggingface_hub is missing; run this through uv: uv run ectoquant start")
        return None
    fetch = fetch or snapshot_download
    if not get_token():
        out("You are not logged in to Hugging Face, and the download uses your login.")
        a = asker("Log in now? [Y/n]: ") if asker.tty else "n"
        if a is None:
            return None
        if a.strip().lower() in ("", "y", "yes"):
            hf_login(out)
    for attempt in (1, 2):
        out(f"Downloading {REPO} into {shown(dest)} (about {DOWNLOAD_GIB:.0f} GiB; if it stops, run the same command "
            "again and it resumes) ...")
        try:
            fetch(repo_id=REPO, local_dir=str(dest), allow_patterns=[f"{STEM}.ecqf", f"{STEM}.sidecars/*"])
            break
        except (RepositoryNotFoundError, GatedRepoError):
            out(f"Hugging Face refused {REPO}: the repository is not public yet, or this login has no access "
                "(or there is no login).")
            if attempt == 2 or not asker.tty:
                out("If you have access, log in once with: uv run hf auth login, then run this again.")
                return None
            a = asker("Log in with another account and try again? [Y/n]: ")
            if a is None or a.strip().lower() not in ("", "y", "yes"):
                return None
            hf_login(out)
        except (HfHubHTTPError, OSError) as e:
            out(f"Download failed: {e}\nRun the same command again to resume.")
            return None
    f = dest / f"{STEM}.ecqf"
    why = problem(f)
    if why:
        out(f"The download finished but {f.name} cannot be used: {why}.")
        return None
    return f


def no_model(dirs: list, asker: Asker, out=print, fetch=None):
    """No model found: offer to download it, show how to download it by hand, take a folder, or skip. Returns
    (model file or None, exit code)."""
    dest = PROJECT_MODELS
    out("No model found. Looked in:")
    for d, why in dirs:
        if why != "Hugging Face cache":
            out(f"  {shown(d)} ({why})")
    out(f"  {shown(hf_hub_cache())} (Hugging Face cache)")
    while True:
        if not asker.tty:
            out("")
            out(f"Get Qwen4-35B-A3B (about {DOWNLOAD_GIB:.0f} GiB) in one of these ways, then run the command again:")
            out("  Download it: run uv run ectoquant start in a terminal and press Enter")
            out("  Already have it in some folder: add --models-dir FOLDER")
            out(manual_steps(dest, in_menu=False))
            return None, 1
        out("")
        out(f"Get Qwen4-35B-A3B (about {DOWNLOAD_GIB:.0f} GiB, {free_gib(dest):.0f} GiB free):")
        out(f"  1) Download it now from Hugging Face into {shown(dest)} (uses your Hugging Face login)")
        out("  2) Download it yourself: show the link and the folder to put it in")
        out("  3) I already have it: type or drag in its folder")
        out("  4) Skip for now")
        a = asker("Choose 1 to 4 [1]: ")
        if a is None:
            return None, 0
        a = a.strip() or "1"
        if a == "1":
            f = download(dest, asker, out, fetch)
            if f:
                return f, 0
        elif a == "2":
            out(manual_steps(dest))
            while True:
                a = asker("Press Enter when the files are there (or type s to go back): ")
                if a is None:
                    return None, 0
                if a.strip().lower() == "s":
                    break
                ok, skipped = scan([dest])
                if ok:
                    return choose(ok, asker, out), 0
                out(f"Still no model in {dest}.")
                for f, why in skipped:
                    out(f"  {f.name}: {why}")
        elif a == "3":
            typed = asker("Folder with the model: ")
            if typed is None:
                return None, 0
            if not typed.strip():
                continue
            d = clean_typed_path(typed)
            ok, skipped = scan([d])
            if ok:
                if remember_dir(d):
                    out(f"Remembered {shown(d)}: from now on it is searched without asking.")
                return choose(ok, asker, out), 0
            out(f"No model in {d}." if d.is_dir() else f"{d} is not a folder.")
            for f, why in skipped:
                out(f"  {f.name}: {why}")
        elif a == "4":
            out("Skipped. When the model is in place, run: uv run ectoquant start")
            return None, 0
        else:
            out("Type 1, 2, 3 or 4.")
        out("")


def resolve(model=None, models_dirs=(), ask=input, tty=None, out=print, fetch=None, gate=None):
    """The model file to run, or None, and an exit code for when it is None. Prints nothing when exactly one model
    is found. --model takes a file (used as is) or a folder (searched alone). gate, when given, is asked before
    offering to get a model: it returns a reason this computer cannot run one, or None."""
    asker = Asker(ask, tty)
    if model:
        p = Path(model).expanduser()
        if p.is_dir():
            ok, skipped = scan([p])
            if not ok:
                out(f"No model in {p}.")
                for f, why in skipped:
                    out(f"  {f.name}: {why}")
                return None, 1
            f = choose(ok, asker, out)
        else:
            why = problem(p)
            if why:
                out(f"Cannot use {p}: {why}.")
                return None, 1
            f = p
        if f:
            remember_last(f)
        return f, 0
    dirs = places(models_dirs)
    ok, _ = scan([d for d, _ in dirs])
    if ok:
        f = choose(ok, asker, out)
        if f is None:
            return None, 0
        for d in models_dirs:
            if scan([Path(d).expanduser()])[0] and remember_dir(Path(d).expanduser()):
                out(f"Remembered {shown(Path(d).expanduser())}: next time it is searched without --models-dir.")
    else:
        why = gate() if gate else None
        if why:
            out(f"No model found, and {why}")
            return None, 1
        f, code = no_model(dirs, asker, out, fetch)
        if f is None:
            return None, code
    remember_last(f)
    return f, 0


def listing(models_dirs=()) -> str:
    """ectoquant models: what is found, what is left out and why, and where it looked."""
    dirs = places(models_dirs)
    ok, skipped = scan([d for d, _ in dirs])
    lines = []
    if ok:
        lines.append("Models:")
        for i, f in enumerate(ordered(ok), 1):
            lines.append(f"  {i}) {model_id(f):<28} {gib(f):5.1f} GiB  {shown(f)}")
    else:
        from .doctor import cuda_ok, facts, qwen35_hint, qwen4_ok
        f = facts()
        can_llm = (f["system"] == "Darwin" and f["apple_silicon"]) or (qwen4_ok(f)[0] != "NO") or (cuda_ok(f)[0] != "NO")
        q35 = None if qwen4_ok(f)[0] != "NO" else qwen35_hint(f)
        if q35:
            lines.append(f"No model found. {q35}")
        elif can_llm:
            lines.append("No model found. Run uv run ectoquant start to get one.")
        else:
            lines.append("No model found. Run uv run ectoquant doctor to see what this computer can run.")
    if skipped:
        lines.append("Left out (these .ecqf files are not models this command runs):")
        lines += [f"  {shown(f)}: {why}" for f, why in skipped]
    lines.append("Searched:")
    for d, why in dirs:
        if why != "Hugging Face cache":
            lines.append(f"  {shown(d)} ({why}){'' if d.is_dir() else ' (missing)'}")
    lines.append(f"  {shown(hf_hub_cache())} (Hugging Face cache)")
    lines.append(f"Remembered folders live in {shown(config_path())}; forget one with: uv run ectoquant models --forget FOLDER")
    return "\n".join(lines)
