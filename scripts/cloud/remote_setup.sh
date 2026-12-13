#!/usr/bin/env bash
# Prepare the rented bare-metal server (Ubuntu 24.04, root) for the timed runs.
# Idempotent: run it as often as you like. Runs ON THE SERVER, from the repository root
# that scripts/cloud/bundle.sh pushed (default /root/onebit).
#
#   scripts/cloud/remote_setup.sh              # packages, toolchains, kernel command line, runtime tuning, record
#   scripts/cloud/remote_setup.sh --reboot     # the same, then reboot if the kernel command line is not active yet
#   scripts/cloud/remote_setup.sh --tune-only  # only the runtime tuning + record (no apt, no GRUB); run_all.sh calls
#                                              # this before timing, because none of it survives a reboot
#   scripts/cloud/remote_setup.sh --verify     # change nothing; exit 0 only if the machine is tuned
#   options: --boost on|off   (default on; see below)
#
# What it sets, and why (the plan is also in scripts/cloud/README.md):
#
#   CPU layout (6 cores, SMT off):  CPUs 0-1  housekeeping: kernel, IRQs, sshd, tmux, the Python drivers,
#                                             the main thread of `load`
#                                   CPUs 2-4  the c = 3 workers of `load --pin 2` (worker i on CPU 2 + i)
#                                   CPU  5    the load generator (dispatcher) thread; it spin-waits
#   kernel command line (GRUB, needs one reboot):
#       nosmt                                  SMT off from boot (also set at run time below)
#       isolcpus=nohz,domain,managed_irq,2-5   no scheduler balancing onto 2-5, no managed IRQs there
#       nohz_full=2-5                          no scheduler tick on a CPU that runs one thread
#       rcu_nocbs=2-5                          RCU callbacks run on the housekeeping CPUs
#       irqaffinity=0-1                        default IRQ affinity
#   run time (redone on every call; lost at reboot):
#       SMT off; cpufreq governor `performance` (and EPP `performance` under amd-pstate) on every CPU;
#       boost per --boost; idle states with an exit latency above ONEBIT_MAX_CSTATE_US (default 10 us)
#       disabled on CPUs 2-5; every movable IRQ to CPUs 0-1, irqbalance stopped; unbound workqueues to
#       CPUs 0-1; unattended-upgrades, apt timers, snapd, fwupd, man-db, fstrim and motd timers stopped;
#       swap off; NMI watchdog off; vm.stat_interval 120.
#
#   Boost: ON by default. The numbers are then those of the machine as anyone would run it, and every
#   comparison in the grids is paired (same seed, back to back, order rotated), so a slow frequency drift
#   cancels. What boost costs is that frequency depends on how many cores are awake, i.e. on the load: the
#   deep idle states are therefore disabled on the pinned CPUs (they are also what makes a parked worker
#   slow to wake), which keeps the four pinned cores at one frequency bin whatever rho is. The state is
#   recorded in machine_state.json. If the saturation passes disagree, or A/A spreads are wide, rerun with
#   `--boost off` (fixed base frequency, ~25% lower throughput, the grids take that much longer).
#
# Output: results/machine_state.json (+ results/machine/{lscpu,cpuinfo_flags,cmdline,...}.txt).
# Exit: 0 tuned; 3 the kernel command line is written but not active (reboot needed); 1 a real problem.
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT=$PWD

ISOL=${ONEBIT_ISOL_CPUS:-2-5}          # the isolated CPUs; `load --pin BASE` uses BASE .. BASE+3
PIN_BASE=${ONEBIT_PIN_BASE:-2}
HOUSE=${ONEBIT_HOUSE_CPUS:-0-1}
MAX_CSTATE_US=${ONEBIT_MAX_CSTATE_US:-10}
CMDLINE_ADD="nosmt isolcpus=nohz,domain,managed_irq,$ISOL nohz_full=$ISOL rcu_nocbs=$ISOL irqaffinity=$HOUSE"

mode=full boost=on reboot=0
while [ $# -gt 0 ]; do
    case $1 in
        --reboot) reboot=1 ;;
        --tune-only) mode=tune ;;
        --verify) mode=verify ;;
        --boost) boost=${2:?--boost on|off}; shift ;;
        -h|--help) sed -n '2,44p' "$0"; exit 0 ;;
        *) echo "remote_setup.sh: unknown argument '$1'" >&2; exit 2 ;;
    esac
    shift
done
case $boost in on|off) ;; *) echo "remote_setup.sh: --boost on|off" >&2; exit 2 ;; esac
[ "$(uname -s)" = Linux ] || { echo "remote_setup.sh: this runs on the Linux server, not here" >&2; exit 1; }
[ "$(id -u)" = 0 ] || { echo "remote_setup.sh: run as root" >&2; exit 1; }
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
say() { printf '\n== %s ==\n' "$*"; }
expand() {  # "2-5,8" -> "2 3 4 5 8"
    local out="" part a b
    for part in ${1//,/ }; do a=${part%-*}; b=${part#*-}; out+=" $(seq -s ' ' "$a" "$b")"; done
    echo $out
}
ISOL_LIST=$(expand "$ISOL")
CPU=/sys/devices/system/cpu

# ============================================================================ packages, toolchains
if [ "$mode" = full ]; then
    say "packages"
    # These would otherwise hold the dpkg lock, and later wake up in the middle of a run.
    systemctl stop unattended-upgrades.service apt-daily.timer apt-daily-upgrade.timer 2>/dev/null || true
    export DEBIAN_FRONTEND=noninteractive
    apt-get -o DPkg::Lock::Timeout=600 update -qq
    apt-get -o DPkg::Lock::Timeout=600 install -y -qq build-essential pkg-config git rsync python3 python3-dev curl ca-certificates \
        tmux util-linux linux-tools-common linux-tools-generic
    # cpupower and perf for the running kernel (absent when the image's kernel is older than the archive's).
    apt-get -o DPkg::Lock::Timeout=600 install -y -qq "linux-tools-$(uname -r)" \
        || echo "remote_setup: no linux-tools for $(uname -r); governor and boost are set through sysfs instead"

    say "rust (stable) and uv"
    if ! command -v cargo >/dev/null; then
        curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable
    fi
    rustup toolchain install stable --profile minimal >/dev/null 2>&1 || true
    command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
    cargo --version; rustc --version; uv --version

    say "repository"
    chown -R root:root "$ROOT"
    git config --global --add safe.directory "$ROOT" 2>/dev/null || true
    git -C "$ROOT" rev-parse --short HEAD >/dev/null 2>&1 \
        && echo "git $(git -C "$ROOT" rev-parse --short HEAD), tracked files modified: $(git -C "$ROOT" status --porcelain --untracked-files=no | wc -l)" \
        || echo "remote_setup: WARNING: no usable .git here; run summaries will say git 'unknown'"
    # Arrays the T2 index shares with the base index were sent once (bundle.sh): link them.
    if [ -f data/DEDUP.tsv ]; then
        while IFS=$'\t' read -r src dst; do
            [ -n "${src:-}" ] && [ -f "$src" ] || continue
            if [ ! -e "$dst" ] || [ ! "$src" -ef "$dst" ]; then ln -f "$src" "$dst"; echo "linked $dst -> $src"; fi
        done < data/DEDUP.tsv
    fi
    mkdir -p results
fi

# ============================================================================ the CPU, as found
mkdir -p results/machine
if [ "$mode" != verify ]; then
    lscpu > results/machine/lscpu.txt
    lscpu -e > results/machine/lscpu_e.txt 2>/dev/null || true
    grep -m1 '^flags' /proc/cpuinfo | cut -d: -f2 | tr ' ' '\n' | grep . | sort > results/machine/cpuinfo_flags.txt
    cat /proc/cmdline > results/machine/cmdline.txt
    uname -a > results/machine/uname.txt
    { grep -m1 'model name' /proc/cpuinfo; grep -m1 microcode /proc/cpuinfo; } > results/machine/cpu.txt
    # Serial numbers and the system UUID (it embeds a MAC address) are redacted: the file is committed.
    (dmidecode -t system -t bios -t processor 2>/dev/null || true) \
        | sed -E 's/^([[:space:]]*(Serial Number|UUID|Asset Tag):).*/\1 [redacted]/' > results/machine/dmidecode.txt
    (free -m; echo; lsblk -d -o NAME,MODEL,SIZE,ROTA,TRAN 2>/dev/null; echo; df -h "$ROOT") > results/machine/memory_disk.txt
fi
flags=" $(grep -m1 '^flags' /proc/cpuinfo | cut -d: -f2) "
say "CPU"
grep -m1 'model name' /proc/cpuinfo | sed 's/.*: //'
echo "kernel $(uname -r), microcode $(grep -m1 microcode /proc/cpuinfo | sed 's/.*: //')"
missing=""
for f in avx2 fma f16c; do case $flags in *" $f "*) ;; *) missing+=" $f" ;; esac; done
echo "avx2 fma f16c: $([ -z "$missing" ] && echo present || echo "MISSING:$missing")"
echo "avx512: $(echo "$flags" | tr ' ' '\n' | grep '^avx512' | tr '\n' ' ')"
[ -z "$missing" ] || { echo "remote_setup: the AVX2 kernel needs avx2, fma and f16c: this is not the machine P2 is about" >&2; exit 1; }

# `load --pin 2` pins to CPU numbers 2, 3, 4, 5: they must be four different physical cores, and so must 0 and 1.
cores=""
for c in 0 1 $ISOL_LIST; do
    [ -d "$CPU/cpu$c" ] || { echo "remote_setup: no CPU $c on this machine (ONEBIT_ISOL_CPUS=$ISOL)" >&2; exit 1; }
    cores+="$(cat "$CPU/cpu$c/topology/core_id" 2>/dev/null || echo "offline$c") "
done
if [ "$(echo $cores | tr ' ' '\n' | sort -u | wc -l)" != "$(echo $cores | wc -w)" ]; then
    echo "remote_setup: CPUs 0, 1 and $ISOL are not all different physical cores (core ids: $cores)." >&2
    echo "  This kernel numbers SMT siblings next to each other; set ONEBIT_ISOL_CPUS / ONEBIT_PIN_BASE to" >&2
    echo "  four CONSECUTIVE CPU numbers on different cores (lscpu -e), or disable SMT in the firmware." >&2
    exit 1
fi

# ============================================================================ kernel command line
if [ "$mode" = full ]; then
    say "kernel command line"
    mkdir -p /etc/default/grub.d
    cfg=/etc/default/grub.d/99-onebit.cfg
    want="GRUB_CMDLINE_LINUX_DEFAULT=\"\$GRUB_CMDLINE_LINUX_DEFAULT $CMDLINE_ADD\""
    if [ "$(cat "$cfg" 2>/dev/null)" != "$want" ]; then
        echo "$want" > "$cfg"
        update-grub
    fi
    grep -q "isolcpus=nohz,domain,managed_irq,$ISOL" /boot/grub/grub.cfg \
        || echo "remote_setup: WARNING: /boot/grub/grub.cfg does not carry isolcpus after update-grub; check how this machine boots"
    echo "wanted:  $CMDLINE_ADD"
    echo "running: $(cat /proc/cmdline)"
fi

# ============================================================================ run-time tuning
if [ "$mode" != verify ]; then
    say "run-time tuning"
    # SMT off (the command line's nosmt does it from boot; this covers the first session).
    smt=$(cat $CPU/smt/control 2>/dev/null || echo notimplemented)
    case $smt in on) echo off > $CPU/smt/control ;; esac
    echo "smt: $(cat $CPU/smt/control 2>/dev/null || echo n/a) (active: $(cat $CPU/smt/active 2>/dev/null || echo n/a))"

    # Governor: performance everywhere.
    if command -v cpupower >/dev/null && cpupower frequency-set -g performance >/dev/null 2>&1; then :; else
        for g in $CPU/cpu[0-9]*/cpufreq/scaling_governor; do [ -w "$g" ] && echo performance > "$g" 2>/dev/null || true; done
    fi
    for e in $CPU/cpu[0-9]*/cpufreq/energy_performance_preference; do [ -w "$e" ] && echo performance > "$e" 2>/dev/null || true; done
    echo "governor: $(cat $CPU/cpu[0-9]*/cpufreq/scaling_governor 2>/dev/null | sort | uniq -c | tr -s ' ' | tr '\n' ';')" \
         "driver: $(cat $CPU/cpu0/cpufreq/scaling_driver 2>/dev/null || echo none)"

    # Boost.
    b=$([ "$boost" = on ] && echo 1 || echo 0)
    wrote=0
    for f in $CPU/cpufreq/boost $CPU/cpufreq/policy*/boost; do
        [ -w "$f" ] && echo $b > "$f" 2>/dev/null && wrote=1 || true
    done
    [ "$wrote" = 1 ] || echo "boost: no writable boost control in sysfs (driver $(cat $CPU/cpu0/cpufreq/scaling_driver 2>/dev/null)); left as the firmware set it"
    echo "boost: requested $boost, sysfs says $(cat $CPU/cpufreq/boost 2>/dev/null || cat $CPU/cpufreq/policy0/boost 2>/dev/null || echo unknown)"

    # Deep idle states off on the pinned CPUs (exit latency above the threshold; -1 leaves them alone).
    if [ "$MAX_CSTATE_US" -ge 0 ]; then
        for c in $ISOL_LIST; do
            for s in $CPU/cpu$c/cpuidle/state*; do
                [ -r "$s/latency" ] || continue
                if [ "$(cat "$s/latency")" -gt "$MAX_CSTATE_US" ]; then echo 1 > "$s/disable" 2>/dev/null || true
                else echo 0 > "$s/disable" 2>/dev/null || true; fi
            done
        done
        first=${ISOL_LIST%% *}
        echo "idle states on CPUs $ISOL (latency us, disabled): $(for s in $CPU/cpu$first/cpuidle/state*; do
            [ -r "$s/name" ] && printf '%s(%s,%s) ' "$(cat "$s/name")" "$(cat "$s/latency")" "$(cat "$s/disable")"; done)"
    fi

    # Noisy services and timers.
    for u in unattended-upgrades.service apt-daily.timer apt-daily-upgrade.timer apt-daily.service apt-daily-upgrade.service \
             snapd.service snapd.socket snapd.seeded.service snapd.snap-repair.timer snapd.refresh.timer \
             fwupd.service fwupd-refresh.timer man-db.timer motd-news.timer e2scrub_all.timer fstrim.timer \
             update-notifier-download.timer update-notifier-motd.timer packagekit.service irqbalance.service \
             multipathd.service multipathd.socket ua-timer.timer apport.service; do
        systemctl stop "$u" 2>/dev/null || true
        systemctl disable "$u" 2>/dev/null || true
    done
    echo "stopped: unattended-upgrades, apt/snapd/fwupd/man-db/fstrim/motd timers, irqbalance, multipathd, packagekit"

    # IRQs to the housekeeping CPUs (managed and per-CPU interrupts refuse: that is expected).
    mask_ok=0 mask_no=0
    for d in /proc/irq/[0-9]*; do
        if { echo "$HOUSE" > "$d/smp_affinity_list"; } 2>/dev/null; then mask_ok=$((mask_ok + 1)); else mask_no=$((mask_no + 1)); fi
    done
    hmask=$(python3 -c "import sys; print('%x' % sum(1 << int(c) for c in sys.argv[1:]))" $(expand "$HOUSE"))
    { echo "$hmask" > /proc/irq/default_smp_affinity; } 2>/dev/null || true
    echo "irq affinity -> CPUs $HOUSE: $mask_ok moved, $mask_no fixed by the kernel"

    # Unbound kernel work to the housekeeping CPUs; fewer periodic kernel jobs.
    for f in /sys/devices/virtual/workqueue/cpumask /sys/bus/workqueue/devices/writeback/cpumask; do
        [ -w "$f" ] && { echo "$hmask" > "$f"; } 2>/dev/null || true
    done
    sysctl -q -w kernel.nmi_watchdog=0 vm.stat_interval=120 kernel.numa_balancing=0 2>/dev/null || true
    swapoff -a 2>/dev/null || true
fi

# ============================================================================ verify and record
say "state"
rc=0
python3 - "$ISOL" "$PIN_BASE" "$boost" "$mode" "$CMDLINE_ADD" <<'EOF' || rc=$?
import glob, json, os, subprocess, sys, time

isol, pin_base, boost_req, mode, cmdline_add = sys.argv[1:6]
CPU = "/sys/devices/system/cpu"


def read(p):
    try:
        return open(p).read().strip()
    except OSError:
        return None


def cpus(text):
    out = set()
    if (text or "").strip() == "(null)":  # sysfs nohz_full before the isolation reboot
        return out
    for part in (text or "").split(","):
        if part.strip():
            a, _, b = part.strip().partition("-")
            out.update(range(int(a), int(b or a) + 1))
    return out


def sh(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return None


want = sorted(cpus(isol))
pinned = list(range(int(pin_base), int(pin_base) + 4))
flags = set((next((l for l in open("/proc/cpuinfo") if l.startswith("flags")), ":").split(":", 1)[1]).split())
cmdline = read("/proc/cmdline") or ""
isolated, nohz = read(f"{CPU}/isolated") or "", read(f"{CPU}/nohz_full") or ""
governors = {c: read(f"{CPU}/cpu{c}/cpufreq/scaling_governor") for c in sorted(cpus(read(f"{CPU}/online")))}
idle = {}
for c in pinned:
    idle[c] = [{"name": read(f"{s}/name"), "latency_us": int(read(f"{s}/latency") or 0), "disabled": read(f"{s}/disable") == "1"}
               for s in sorted(glob.glob(f"{CPU}/cpu{c}/cpuidle/state*"))]
# Interrupts that may still fire on an isolated CPU (effective affinity), with their names.
names = {}
for line in open("/proc/interrupts"):
    parts = line.split()
    if parts and parts[0].rstrip(":").isdigit():
        names[parts[0].rstrip(":")] = " ".join(parts[-2:])
on_isolated = []
for d in glob.glob("/proc/irq/[0-9]*"):
    eff = cpus(read(f"{d}/effective_affinity_list") or read(f"{d}/smp_affinity_list"))
    if eff & set(want):
        n = os.path.basename(d)
        on_isolated.append({"irq": int(n), "affinity": read(f"{d}/smp_affinity_list"), "name": names.get(n, "")})
boost = read(f"{CPU}/cpufreq/boost") or read(f"{CPU}/cpufreq/policy0/boost")

problems, reboot_needed = [], False
if not all(w in cmdline.split() for w in cmdline_add.split()):
    reboot_needed = True
    problems.append("the kernel command line is not active yet: reboot")
if not set(want) <= cpus(isolated):
    problems.append(f"isolated CPUs are '{isolated}', wanted {isol}")
if not set(pinned) <= cpus(isolated):
    problems.append(f"the pinned CPUs {pinned} are not all isolated")
if not set(want) <= cpus(nohz):
    problems.append(f"nohz_full is '{nohz}', wanted {isol} (the kernel may lack CONFIG_NO_HZ_FULL: a tick stays on the pinned CPUs)")
if read(f"{CPU}/smt/active") == "1":
    problems.append("SMT is on")
bad = {c: g for c, g in governors.items() if g != "performance"}
if bad:
    problems.append(f"governor is not performance on {bad}")
for f in ("avx2", "fma", "f16c"):
    if f not in flags:
        problems.append(f"CPU flag {f} is missing")
# nohz_full alone does not stop a run: it costs a 250 Hz or 1000 Hz tick on the pinned CPUs, and the report says so.
fatal = [p for p in problems if not p.startswith("nohz_full")]

state = {
    "time": time.strftime("%Y-%m-%d %H:%M:%S %z"), "host": os.uname().nodename,
    "cpu": (read("/proc/cpuinfo") or "").split("model name", 1)[-1].split("\n", 1)[0].strip(": \t"),
    "kernel": os.uname().release, "microcode": sh("sh", "-c", "grep -m1 microcode /proc/cpuinfo | sed 's/.*: //'"),
    "cmdline": cmdline, "cmdline_wanted": cmdline_add,
    "online": read(f"{CPU}/online"), "present": read(f"{CPU}/present"), "isolated": isolated, "nohz_full": nohz,
    "smt_control": read(f"{CPU}/smt/control"), "smt_active": read(f"{CPU}/smt/active") == "1",
    "scaling_driver": read(f"{CPU}/cpu0/cpufreq/scaling_driver"), "governors": governors,
    "epp": read(f"{CPU}/cpu{pinned[0]}/cpufreq/energy_performance_preference"),
    "boost_requested": boost_req, "boost": {"1": "on", "0": "off"}.get(boost or "", "unknown (no sysfs control)"),
    "freq_khz": {k: read(f"{CPU}/cpu{pinned[0]}/cpufreq/{k}") for k in ("cpuinfo_min_freq", "cpuinfo_max_freq", "scaling_cur_freq")},
    "idle_states_pinned": idle,
    "pin": {"base": int(pin_base), "workers": pinned[:3], "generator": pinned[3], "housekeeping": sorted(cpus(read(f"{CPU}/online")) - set(want))},
    "flags": {"avx2": "avx2" in flags, "fma": "fma" in flags, "f16c": "f16c" in flags,
              "avx512": sorted(f for f in flags if f.startswith("avx512")), "avx_vnni": "avx_vnni" in flags},
    "irqs_on_isolated": sorted(on_isolated, key=lambda r: r["irq"]),
    "thp": read("/sys/kernel/mm/transparent_hugepage/enabled"), "swap": sh("swapon", "--show", "--noheadings") or "off",
    "mem_total_kb": int((read("/proc/meminfo") or "MemTotal: 0").split()[1]),
    "loadavg": list(os.getloadavg()),
    "services_active": [u for u in ("unattended-upgrades", "snapd", "irqbalance", "fwupd", "cron", "systemd-timesyncd", "chrony")
                        if sh("systemctl", "is-active", u) == "active"],
    "toolchain": {"rustc": sh("rustc", "--version"), "cargo": sh("cargo", "--version"), "uv": sh("uv", "--version"),
                  "gcc": (sh("gcc", "--version") or "").split("\n")[0]},
    "git": sh("git", "rev-parse", "--short", "HEAD"),
    "tuned": not fatal, "reboot_needed": reboot_needed, "problems": problems,
}
if mode != "verify":
    os.makedirs("results", exist_ok=True)
    json.dump(state, open("results/machine_state.json", "w"), indent=1)
    with open("results/machine/state_history.jsonl", "a") as f:
        f.write(json.dumps({k: state[k] for k in ("time", "cmdline", "isolated", "nohz_full", "smt_active", "boost", "tuned", "problems")}) + "\n")
brief = {k: state[k] for k in ("cpu", "kernel", "microcode", "online", "isolated", "nohz_full", "smt_active", "scaling_driver", "boost", "pin")}
brief["governors"] = sorted(set(map(str, governors.values())))
brief["irqs_on_isolated"] = len(on_isolated)
print(json.dumps(brief, indent=1))
if problems:
    print("PROBLEMS: " + "; ".join(problems))
print("MACHINE " + ("TUNED" if not fatal else "REBOOT NEEDED" if reboot_needed else "NOT TUNED")
      + ("" if mode == "verify" else "  (results/machine_state.json written)"))
sys.exit(0 if not fatal else 3 if reboot_needed else 1)
EOF
if [ $rc = 3 ] && [ "$reboot" = 1 ]; then
    echo "rebooting in 5 s; log in again and run: scripts/cloud/remote_setup.sh --tune-only"
    sleep 5
    systemctl reboot
fi
exit $rc
