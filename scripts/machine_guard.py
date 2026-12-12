"""Refuse to take latency measurements in a machine state that distorts them.

E3 (2026-12-11) lost runs to a closed lid (DarkWake, six sleeps), Low Power
Mode on battery (~2x slower), and AC/battery switches mid-session. Timing
scripts call `require_clean_machine()` before measuring:

  - on AC power            (`pmset -g batt` must say 'AC Power')
  - Low Power Mode off     (`pmset -g` lowpowermode 0)
  - sleep prevented        (re-exec under `caffeinate -dims` if not already)

Set ONEBIT_ALLOW_DIRTY_MACHINE=1 to override; the reason is then printed and
should be recorded with the run (the scripts log it in their summaries).
Non-macOS hosts are not checked (the Linux box has its own pinned setup).
"""
from __future__ import annotations

import os
import subprocess
import sys


def machine_state() -> dict:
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
    print(machine_state())
