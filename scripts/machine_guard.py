"""Refuse to take latency measurements in a machine state that distorts them.

E3 (2026-12-11) lost runs to a closed lid (DarkWake, six sleeps), Low Power
Mode on battery (~2x slower), and AC/battery switches mid-session. Timing
scripts call `require_clean_machine()` before measuring:

  - on AC power            (`pmset -g batt` must say 'AC Power')
  - Low Power Mode off     (`pmset -g` lowpowermode 0)
  - sleep prevented        (re-exec under `caffeinate -dims` if not already)

Set ONEBIT_ALLOW_DIRTY_MACHINE=1 to override; the reason is then printed and
should be recorded with the run (the scripts log it in their summaries).

Linux (the bare-metal box of P2; scripts/cloud/remote_setup.sh tunes it). The
load generator is pinned there: `load --pin BASE` puts worker i on CPU
BASE + i and the generator (dispatcher) thread on BASE + workers, so c = 3
uses the four CPUs BASE … BASE + 3. BASE is ONEBIT_PIN_BASE (default 2, i.e.
CPUs 2, 3, 4 for the workers and 5 for the generator; `none` disables
pinning). `require_clean_machine()` refuses on Linux unless

  - every pinned CPU's cpufreq governor is `performance`,
  - every pinned CPU is in /sys/devices/system/cpu/isolated (isolcpus=),
  - SMT is off.

ONEBIT_ALLOW_UNTUNED_LINUX=1 turns that refusal into a warning (the problems
are recorded under `untuned` in the returned state, and the grids run);
ONEBIT_ALLOW_DIRTY_MACHINE=1 works as on the Mac (state `dirty`: the drivers
then run only their smoke phase). Other platforms are not checked.

    python3 scripts/machine_guard.py          # print the state
    python3 scripts/machine_guard.py check    # exit 1 if a timed run would be refused
"""
from __future__ import annotations

import os
import subprocess
import sys


PIN_ENV = "ONEBIT_PIN_BASE"
DEFAULT_PIN_BASE = 2  # CPUs 0 and 1 keep the kernel, the IRQs and the Python driver
PIN_WORKERS = 3       # c of every timed grid; the generator thread takes the CPU after the workers


def pin_base() -> int | None:
    """The first pinned CPU on Linux (ONEBIT_PIN_BASE, default 2), or None:
    not Linux, or ONEBIT_PIN_BASE is none / off."""
    if not sys.platform.startswith("linux"):
        return None
    v = os.environ.get(PIN_ENV, str(DEFAULT_PIN_BASE)).strip().lower()
    if v in ("", "none", "off", "no"):
        return None
    return int(v)


def pin_args() -> list[str]:
    """`--pin BASE` for target/release/load on Linux; nothing elsewhere
    (macOS has no affinity: `load` raises the QoS class there by itself)."""
    base = pin_base()
    return [] if base is None else ["--pin", str(base)]


def taskset_prefix() -> list[str]:
    """Prefix that runs a single-threaded benchmark on the first pinned
    (isolated) CPU on Linux; empty elsewhere. One CPU only: with isolcpus the
    scheduler does not spread threads over isolated CPUs."""
    import shutil
    base = pin_base()
    return [] if base is None or not shutil.which("taskset") else ["taskset", "-c", str(base)]


def pinned_cpus(workers: int = PIN_WORKERS) -> list[int]:
    base = pin_base()
    return [] if base is None else list(range(base, base + workers + 1))


def require_placement(summary: dict, name: str = "run") -> None:
    """Exit if a pinned run reports that a thread could not be pinned."""
    if pin_base() is not None and summary.get("placement_ok") is False:
        sys.exit(f"{name}: placement_ok is false: a thread could not be pinned ({PIN_ENV}={pin_base()}); "
                 "are those CPUs online?")


def platform_label() -> str:
    """How a report heads its numbers."""
    if sys.platform == "darwin":
        return "Mac, provisional"
    if sys.platform.startswith("linux"):
        return "Linux bare metal, pinned" if pin_base() is not None else "Linux, not pinned"
    return sys.platform


def state_text(state: dict) -> str:
    """One phrase for a report: the machine state a guard call returned."""
    if state.get("dirty"):
        return "DIRTY, provisional: " + "; ".join(state["dirty"])
    if state.get("platform") == "linux":
        t = (f"Linux, pinned to CPUs {state.get('pinned_cpus')}, governor {state.get('governors')}, "
             f"isolated {state.get('isolated') or 'none'}, SMT {'on' if state.get('smt_active') else 'off'}, "
             f"boost {state.get('boost')}")
        return t + ("; UNTUNED: " + "; ".join(state["untuned"]) if state.get("untuned") else "")
    return "clean (AC, Low Power Mode off, caffeinated)"


def _read(path: str) -> str | None:
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def _cpu_list(text: str | None) -> set[int]:
    """'2-5,8' -> {2, 3, 4, 5, 8}."""
    out: set[int] = set()
    for part in (text or "").split(","):
        part = part.strip()
        if not part:
            continue
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out


def linux_state() -> dict:
    cpu = "/sys/devices/system/cpu"
    cpus = pinned_cpus()
    isolated = _read(f"{cpu}/isolated") or ""
    governors = {c: _read(f"{cpu}/cpu{c}/cpufreq/scaling_governor") for c in cpus}
    smt = _read(f"{cpu}/smt/active")
    boost = _read(f"{cpu}/cpufreq/boost")
    problems = []
    if not cpus:
        problems.append(f"pinning is disabled ({PIN_ENV}={os.environ.get(PIN_ENV)})")
    online = _cpu_list(_read(f"{cpu}/online"))
    if online and not set(cpus) <= online:
        problems.append(f"pinned CPUs {cpus} are not all online (online: {_read(f'{cpu}/online')})")
    bad = {c: g for c, g in governors.items() if g != "performance"}
    if bad:
        problems.append(f"cpufreq governor is not `performance` on CPUs {bad}")
    if cpus and not set(cpus) <= _cpu_list(isolated):
        problems.append(f"pinned CPUs {cpus} are not all isolated (isolated: '{isolated}'; isolcpus= on the kernel command line)")
    if smt == "1":
        problems.append("SMT is on (echo off > /sys/devices/system/cpu/smt/control)")
    return {
        "platform": "linux", "checked": True, "pin_base": pin_base(), "pinned_cpus": cpus,
        "governors": sorted({str(g) for g in governors.values()}), "isolated": isolated,
        "nohz_full": _read(f"{cpu}/nohz_full"), "smt_active": smt == "1",
        "boost": {"1": "on", "0": "off"}.get(boost or "", "unknown"), "kernel": os.uname().release,
        "problems": problems,
    }


def machine_state() -> dict:
    if sys.platform.startswith("linux"):
        return linux_state()
    if sys.platform != "darwin":
        return {"platform": sys.platform, "checked": False}
    batt = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    g = subprocess.run(["pmset", "-g"], capture_output=True, text=True).stdout
    low = any(l.split()[:1] == ["lowpowermode"] and l.split()[-1] == "1" for l in g.splitlines())
    return {
        "platform": "darwin",
        "checked": True,
        "on_ac": "AC Power" in batt,
        "low_power_mode": low,
        "caffeinated": os.environ.get("ONEBIT_CAFFEINATED") == "1",
    }


def require_clean_machine() -> dict:
    st = machine_state()
    if not st.get("checked"):
        return st
    if st["platform"] == "linux":
        problems = st.pop("problems")
        if not problems:
            return st
        if os.environ.get("ONEBIT_ALLOW_DIRTY_MACHINE") == "1":
            print("machine_guard: WARNING, measuring anyway: " + "; ".join(problems), file=sys.stderr)
            st["dirty"] = problems
            return st
        if os.environ.get("ONEBIT_ALLOW_UNTUNED_LINUX") == "1":
            print("machine_guard: WARNING, this Linux host is not tuned as scripts/cloud/remote_setup.sh leaves it: "
                  + "; ".join(problems), file=sys.stderr)
            st["untuned"] = problems
            return st
        sys.exit("machine_guard: refusing to measure latency: " + "; ".join(problems)
                 + "\n  (run scripts/cloud/remote_setup.sh; or ONEBIT_ALLOW_UNTUNED_LINUX=1 to measure anyway, recorded as untuned;"
                 "\n   or ONEBIT_ALLOW_DIRTY_MACHINE=1 for a smoke run)")
    problems = []
    if not st["on_ac"]:
        problems.append("on battery (plug in: battery timings were ~2x off in E3)")
    if st["low_power_mode"]:
        problems.append("Low Power Mode is on (System Settings > Battery)")
    if problems:
        if os.environ.get("ONEBIT_ALLOW_DIRTY_MACHINE") == "1":
            print("machine_guard: WARNING, measuring anyway: " + "; ".join(problems), file=sys.stderr)
            st["dirty"] = problems
            return st
        sys.exit("machine_guard: refusing to measure latency: " + "; ".join(problems)
                 + "\n  (override with ONEBIT_ALLOW_DIRTY_MACHINE=1 and record why)")
    if not st["caffeinated"]:
        # Re-exec this script under caffeinate so the machine cannot idle/display/system sleep.
        env = dict(os.environ, ONEBIT_CAFFEINATED="1")
        os.execvpe("caffeinate", ["caffeinate", "-dims", sys.executable, *sys.argv], env)
    return st


def clean_power() -> bool:
    """True if timings taken now are valid: on AC and Low Power Mode off (always True off macOS)."""
    if sys.platform != "darwin":
        return True
    st = machine_state()
    return (not st.get("checked")) or (st["on_ac"] and not st["low_power_mode"])


def wait_for_clean_power(poll_s: float = 30.0) -> None:
    """Block (without measuring) until the machine is back on AC with Low Power Mode off.
    Called before every timed run: a 2026-12-11 grid was unplugged mid-run and kept going."""
    import time
    warned = False
    while not clean_power():
        if not warned:
            print(time.strftime("%H:%M:%S") + " machine_guard: on battery or Low Power Mode; pausing until AC is back",
                  file=sys.stderr, flush=True)
            warned = True
        time.sleep(poll_s)
    if warned:
        print(time.strftime("%H:%M:%S") + " machine_guard: AC is back; resuming", file=sys.stderr, flush=True)


if __name__ == "__main__":
    state = machine_state()
    print(state)
    if sys.argv[1:] == ["check"]:
        if state.get("platform") == "darwin":
            bad = (["on battery"] if not state["on_ac"] else []) + (["Low Power Mode is on"] if state["low_power_mode"] else [])
        else:
            bad = state.get("problems", [])
        if bad:
            sys.exit("machine_guard: " + "; ".join(bad))
