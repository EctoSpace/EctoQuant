"""ectoquant doctor: what this computer can run. Standard library only, so it works on macOS, Windows and Linux.

Every threshold comes from a measured run (see README.md): Qwen4-35B-A3B was measured on a 48 GB M4 Pro,
Qwen3.8-27B fits a 24 GB Mac, the audio plate trained and played on an NVIDIA RTX 5080 with a 5.02 GiB peak, and
the image script runs on NVIDIA (CUDA), Apple silicon (MPS) or the CPU. On Windows, Qwen3.5-9B on the CUDA runner was
measured on a 16 GiB RTX 5080 (7.1 GiB device peak with a 32768 token context); on a Mac, the same file on the Metal
runner was measured on a 48 GB M4 Pro (7.3 GiB resident with a 32768 token context).
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
from pathlib import Path

from . import __version__

ROOT = Path(__file__).resolve().parents[1]
GIB = 1024 ** 3
QWEN38_FILE = ROOT / "models" / "qwen3.8-27b-v2.ecqf"
QWEN4_DOWNLOAD_GIB = 32.0  # model file plus side files
QWEN38_DOWNLOAD_GIB = 14.0
CUDA_DLL = ROOT / "native" / "cuda" / "build" / "ectoquant.dll"
CUDA_SO = ROOT / "native" / "cuda" / "build" / "libectoquant.so"
METAL_LIB = ROOT / "native" / "build" / "libectoquant.dylib"
QWEN35_DOWNLOAD_GIB = 4.7
QWEN35_FILE = ROOT / "models" / "qwen3.5-9b" / "qwen3.5-9b.ecqf"


def _run(cmd, timeout=5):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.stdout.strip() if r.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def _ram_bytes(system):
    try:
        if system == "Darwin":
            return int(_run(["sysctl", "-n", "hw.memsize"]) or 0)
        if system == "Linux":
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) * 1024
        if system == "Windows":
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = MS()
            m.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return int(m.ullTotalPhys)
    except Exception:
        pass
    return 0


def _nvidia():
    out = _run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
    gpus = []
    for line in out.splitlines():
        name, _, mem = line.rpartition(",")
        try:
            gpus.append({"name": name.strip().removeprefix("NVIDIA ").strip(), "vram_gib": round(float(mem) / 1024, 1)})
        except ValueError:
            pass
    return gpus


def facts(override=None):
    """Measured facts about this machine. override replaces any of them (used by the tests to simulate other
    systems)."""
    system = platform.system()
    f = {"system": system, "machine": platform.machine(), "macos": "", "chip": "", "apple_silicon": False,
         "rosetta": False, "ram_gib": 0.0, "disk_free_gib": 0.0, "nvidia": [], "xcode_clt": False,
         "python": platform.python_version()}
    if system == "Darwin":
        f["macos"] = platform.mac_ver()[0]
        f["chip"] = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
        f["apple_silicon"] = _run(["sysctl", "-n", "hw.optional.arm64"]) == "1"
        f["rosetta"] = _run(["sysctl", "-n", "sysctl.proc_translated"]) == "1"
        f["xcode_clt"] = bool(_run(["xcrun", "--find", "clang"]))
    else:
        f["chip"] = platform.processor() or platform.machine()
        f["nvidia"] = _nvidia()
    if system in ("Windows", "Linux"):
        f["nvidia_cc"] = [c.strip() for c in _run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"]).splitlines() if c.strip()]
        f["cuda_dll_built"] = (CUDA_DLL if system == "Windows" else CUDA_SO).exists()
        f["wsl"] = system == "Linux" and "microsoft" in platform.release().lower()
        if system == "Windows":
            # The same check as native\cuda\build.bat, which builds only with CUDA 13.0.
            cuda13 = os.environ.get("CUDA_PATH_V13_0")
            f["cuda13"] = bool(cuda13) and (Path(cuda13) / "bin" / "nvcc.exe").is_file()
        else:
            f["cuda13"] = bool(shutil.which("nvcc"))
    f["ram_gib"] = round(_ram_bytes(system) / GIB, 1)
    try:
        f["disk_free_gib"] = round(shutil.disk_usage(ROOT).free / GIB, 1)
    except OSError:
        pass
    from .models import places, scan

    f["qwen4_present"] = bool(scan([d for d, _ in places()])[0])
    f["qwen38_present"] = QWEN38_FILE.exists()
    f["native_built"] = (ROOT / "native" / "build" / "ectoquant").exists()
    f["qwen35_present"] = QWEN35_FILE.exists()
    f["metal_lib_built"] = METAL_LIB.exists()
    if override:
        f.update(override)
    return f


def _macos_at_least(v, major):
    try:
        return int(v.split(".")[0]) >= major
    except (ValueError, IndexError):
        return False


def verdicts(f):
    """One row per model or cartridge: status YES, UNTESTED or NO, a reason and the command to use."""
    rows = []
    mac = f["system"] == "Darwin" and f["apple_silicon"]
    ram = f["ram_gib"]

    def disk_note(present, need):
        if present:
            return ""
        if f["disk_free_gib"] < need + 2:
            return f" Needs about {need:.0f} GiB free disk to download; {f['disk_free_gib']:.0f} GiB free."
        return f" Download about {need:.0f} GiB ({f['disk_free_gib']:.0f} GiB free)."

    # Qwen4-35B-A3B, MLX runner
    if not mac:
        r = ("NO", "needs an Apple silicon Mac (MLX runs on Apple GPUs only)")
    elif f.get("rosetta"):
        r = ("NO", "Python runs under Rosetta, where MLX does not install; use an arm64 Python (see the warning)")
    elif not _macos_at_least(f["macos"], 14):
        r = ("NO", f"needs macOS 14 or newer for MLX; this Mac has {f['macos'] or 'an unknown version'}")
    elif ram >= 47:
        r = ("YES", f"{ram:.0f} GB memory; measured on a 48 GB M4 Pro.{disk_note(f['qwen4_present'], QWEN4_DOWNLOAD_GIB)}")
    elif ram >= 36:
        r = ("UNTESTED", f"{ram:.0f} GB memory; measured only on 48 GB and the file alone is 30.4 GiB, so expect "
                         "swapping or a failed load")
    else:
        r = ("NO", f"{ram:.0f} GB memory; the 30.4 GiB file needs a 48 GB Mac")
    rows.append({"name": "Qwen4-35B-A3B (chat, code, OpenAI and Ollama server)", "status": r[0], "why": r[1],
                 "use": "uv run ectoquant start"})

    # Qwen3.8-27B, native Metal runner
    if not mac:
        r = ("NO", "needs an Apple silicon Mac (native Metal runner)")
    elif ram >= 23:
        build = "" if f["xcode_clt"] else " Install the Xcode command-line tools first: xcode-select --install."
        r = ("YES", f"{ram:.0f} GB memory; fits a 24 GB Mac.{build}{disk_note(f['qwen38_present'], QWEN38_DOWNLOAD_GIB)}")
    else:
        r = ("NO", f"{ram:.0f} GB memory; the 13.12 GiB file needs a 24 GB Mac")
    rows.append({"name": "Qwen3.8-27B (native Metal runner: CLI, chat, OpenAI and Ollama server, speed mode, cartridges)",
                 "status": r[0], "why": r[1],
                 "use": "make -C native, then uv run ectoquant chat --model models/qwen3.8-27b-v2.ecqf (or see docs/TRY_IT.md)"})

    # Qwen3.5-9B: Metal runner on a Mac, CUDA runner on Windows (built for sm_120); the same .ecqf on both
    if mac:
        if ram < 8:
            r = ("NO", f"{ram:.0f} GB memory; the model and a 32768 token context take 7.3 GiB")
        elif not f.get("metal_lib_built") and not f["xcode_clt"]:
            r = ("NO", "the Metal runner is not built and the Xcode command-line tools are missing: xcode-select "
                       "--install, then make -C native")
        elif not f.get("metal_lib_built"):
            r = ("NO", "the Metal runner is not built yet: make -C native")
        else:
            r = ("YES" if ram >= 16 else "UNTESTED", f"{ram:.0f} GB memory; 7.3 GiB resident with a 32768 token context, "
                 "measured on a 48 GB M4 Pro." + disk_note(f.get("qwen35_present"), QWEN35_DOWNLOAD_GIB)
                 + ("" if f.get("qwen35_present") else " Get EctoSpace/Qwen3.5-9B-EctoQuant into models/qwen3.5-9b/."))
        rows.append({"name": "Qwen3.5-9B (Metal runner: chat, OpenAI and Ollama server, cartridges)", "status": r[0],
                     "why": r[1], "use": "uv run ectoquant chat --model models/qwen3.5-9b, or uv run ectoquant serve"})
    elif f["system"] == "Darwin":
        rows.append({"name": "Qwen3.5-9B (Metal runner: chat, OpenAI and Ollama server, cartridges)", "status": "NO",
                     "why": "needs an Apple silicon Mac (Metal runner) or an NVIDIA GPU (CUDA runner)",
                     "use": "uv run ectoquant chat --model models/qwen3.5-9b, or uv run ectoquant serve"})
    if f["system"] in ("Windows", "Linux"):
        rows.append(cuda_row(f))

    # audio plate, ACE-Step 1.5
    big = [g for g in f["nvidia"] if g["vram_gib"] >= 6]
    if big:
        r = ("YES", f"NVIDIA {big[0]['name']} with {big[0]['vram_gib']} GiB; the run peaked at 5.02 GiB")
    elif f["nvidia"]:
        r = ("NO", f"NVIDIA GPU with {f['nvidia'][0]['vram_gib']} GiB; the run peaked at 5.02 GiB")
    else:
        r = ("NO", "needs an NVIDIA GPU with CUDA and 6 GB or more (demos/audio/infer.py uses CUDA)")
    rows.append({"name": "Audio cartridge: CC0 piano plate on ACE-Step 1.5", "status": r[0], "why": r[1],
                 "use": "see demos/audio/report.md"})

    # image plate, SDXL
    if f["nvidia"]:
        r = ("YES", f"NVIDIA {f['nvidia'][0]['name']} (CUDA); the plate was trained on an RTX 5080")
    elif mac and ram >= 16:
        r = ("YES", "Apple silicon through PyTorch MPS; slower than an NVIDIA GPU")
    else:
        r = ("UNTESTED", "no NVIDIA GPU found: the script falls back to the CPU, which is very slow for SDXL")
    rows.append({"name": "Image cartridge: still-life plate on SDXL", "status": r[0], "why": r[1],
                 "use": "see demos/image/ and https://huggingface.co/EctoSpace/SDXL-StillLife-EctoQuant"})
    return rows


def cuda_row(f):
    gpus = f["nvidia"]
    caps = f.get("nvidia_cc") or []
    is_linux = f["system"] == "Linux"
    i = next((k for k, c in enumerate(caps) if c in ("12.0", "8.9", "8.6", "8.0")), None)
    if not gpus:
        r = ("NO", "needs an NVIDIA GPU (none found by nvidia-smi)")
    elif i is None or i >= len(gpus):
        r = ("NO", f"needs an Ampere, Ada, or Blackwell NVIDIA GPU (sm_80/86/89 UNTESTED, sm_120 measured); "
                   f"found {gpus[0]['name']}" + (f" ({caps[0]})" if caps else ""))
    elif gpus[i]["vram_gib"] < 8:
        r = ("NO", f"{gpus[i]['name']} has {gpus[i]['vram_gib']} GiB; the measured device peak is 7.1 GiB at a 32768 token context")
    elif not f.get("cuda_dll_built"):
        if is_linux:
            r = ("UNTESTED", f"NVIDIA {gpus[i]['name']} ({caps[i]}; measured only on an RTX 5080 under WSL2), runner not built yet; "
                             "build libectoquant.so with "
                             "bash native/cuda/build.sh (requires CUDA 12.8+ for RTX 50, 12.0+ for RTX 30/40, and CMake 3.24+; see docs/TRY_IT.md section 9b)")
        elif caps[i] == "12.0" and not f.get("cuda13"):
            r = ("NO", "the CUDA runner is not built yet and CUDA 13.0 was not found (CUDA_PATH_V13_0): install CUDA 13.0 "
                       "and Visual Studio 2022 or newer with the C++ tools, then run native\\cuda\\build.bat")
        elif caps[i] == "12.0":
            r = ("NO", "the CUDA runner is not built yet: run native\\cuda\\build.bat (CUDA 13.0 found; it also needs "
                       "Visual Studio 2022 or newer with the C++ tools)")
        else:
            r = ("UNTESTED", f"NVIDIA {gpus[i]['name']} (sm_{caps[i].replace('.', '')}, UNTESTED; only RTX 5080 sm_120 was measured). "
                             f"Build with cmake -S native/cuda -B native/cuda/build -DCMAKE_CUDA_ARCHITECTURES={caps[i].replace('.', '')}-real")
    else:
        # measured: RTX 5080 (sm_120) on Windows 11 and on WSL2 (Ubuntu 22.04); native Linux and other GPUs are not
        status = "YES" if (caps[i] == "12.0" and "5080" in gpus[i]["name"] and (not is_linux or f.get("wsl"))) else "UNTESTED"
        where = ("measured on this GPU model" + (" under WSL2" if f.get("wsl") else "") if status == "YES" else
                 "UNTESTED on this OS/GPU (measured only on an RTX 5080 sm_120 under Windows 11 and WSL2)")
        r = (status, f"NVIDIA {gpus[i]['name']} with {gpus[i]['vram_gib']} GiB, runner built; {where}."
                     + ("" if f.get("qwen35_present") else " Download EctoSpace/Qwen3.5-9B-EctoQuant into "
                        "models/qwen3.5-9b/ (qwen3.5-9b.ecqf and its qwen3.5-9b.sidecars folder)."))
    return {"name": "Qwen3.5-9B (CUDA runner: chat, OpenAI and Ollama server, cartridges)", "status": r[0],
            "why": r[1], "use": "uv run ectoquant chat, or uv run ectoquant serve"}


def report(f, rows):
    lines = [f"EctoQuant v{__version__} doctor", ""]
    os_name = {"Darwin": f"macOS {f['macos']}", "Windows": "Windows",
               "Linux": "Linux (WSL2)" if f.get("wsl") else "Linux"}.get(f["system"], f["system"])
    lines.append(f"  System   {os_name} ({f['machine']}), Python {f['python']}")
    lines.append(f"  Chip     {f['chip'] or 'unknown'}")
    lines.append(f"  Memory   {f['ram_gib']:.0f} GB")
    lines.append(f"  Disk     {f['disk_free_gib']:.0f} GiB free")
    if f["system"] != "Darwin":
        g = ", ".join(f"{x['name']} {x['vram_gib']} GiB" for x in f["nvidia"]) or "none found (nvidia-smi)"
        lines.append(f"  NVIDIA   {g}")
    if f.get("rosetta"):
        lines += ["", "  WARNING  Python runs under Rosetta (x86_64). Use an arm64 Python: uv python install, then",
                  "           run the command again from a native Terminal."]
    lines.append("")
    for r in rows:
        lines.append(f"  [{r['status']:<8}] {r['name']}")
        lines.append(f"             {r['why']}")
        if r["status"] != "NO":
            lines.append(f"             Use: {r['use']}")
    if f["system"] == "Darwin" and not f["apple_silicon"]:
        lines += ["", "  Summary: this Intel Mac cannot run EctoQuant's LLM runners (Apple silicon or NVIDIA CUDA required).",
                  "  You can still verify .ecqf/.ecpl files on any machine: python3 -B python/inspect_ecqf.py PATH --deep"]
    elif f["system"] == "Windows":
        lines += ["", "  Qwen4-35B-A3B and Qwen3.8-27B need an Apple silicon Mac. On this computer Qwen3.5-9B runs on the",
                  "  CUDA runner, and the cartridge tools are demos/audio/ (NVIDIA) and demos/image/ (NVIDIA or CPU)."]
    elif f["system"] != "Darwin":
        lines += ["", "  Qwen4-35B-A3B and Qwen3.8-27B need an Apple silicon Mac. On Linux with an NVIDIA GPU, Qwen3.5-9B runs",
                  "  on the CUDA runner (bash native/cuda/build.sh; measured on WSL2 with an RTX 5080, UNTESTED on native Linux",
                  "  and other GPUs), and the cartridge tools are demos/audio/ (NVIDIA) and demos/image/ (NVIDIA or CPU)."]
    return "\n".join(lines)


def main(as_json=False, override=None):
    f = facts(override)
    rows = verdicts(f)
    if as_json:
        print(json.dumps({"machine": f, "models": rows}, indent=1))
    else:
        print(report(f, rows))
    return 0


def qwen4_ok(f=None):
    f = f or facts()
    row = verdicts(f)[0]
    return row["status"], row["why"]


def cuda_ok(f=None):
    """(status, why) for Qwen3.5-9B on the CUDA runner; NO on macOS."""
    f = f or facts()
    if f["system"] not in ("Windows", "Linux"):
        return "NO", "the CUDA runner is for Windows or Linux with an NVIDIA GPU"
    row = cuda_row(f)
    return row["status"], row["why"]


QWEN35_GET = "uvx --from huggingface_hub hf download EctoSpace/Qwen3.5-9B-EctoQuant --local-dir models/qwen3.5-9b"


def qwen35_hint(f=None):
    """How to get Qwen3.5-9B for the CUDA runner when no model is found, or None where it cannot run (macOS, or no
    suitable NVIDIA GPU). `start` downloads only Qwen4-35B-A3B, so Windows and Linux need this one command."""
    f = f or facts()
    if f["system"] not in ("Windows", "Linux"):
        return None
    status, why = cuda_ok(f)
    built = bool(f.get("cuda_dll_built"))
    if status == "NO" and "not built" not in why:
        return None  # no suitable NVIDIA GPU: doctor explains why
    build = "" if built else (" after building the runner (" + ("native\\cuda\\build.bat" if f["system"] == "Windows"
                                                                   else "bash native/cuda/build.sh") + ")")
    note = f" ({status})" if status != "NO" else ""
    return (f"This computer can run Qwen3.5-9B on the CUDA runner{note}{build}. Download it with: {QWEN35_GET}, "
            "then run uv run ectoquant chat")
