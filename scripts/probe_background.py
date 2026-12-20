"""Find what uses CPU besides the benchmark: idle vs a plain 10-core busy-loop load, no server.

Phases: idle; load with start/end snapshots only (what run_onnx.py does); load plus a psutil.process_iter()
sweep every 2 s. If WmiPrvSE rises only in the third, the sweep (the harness's method) causes it.
Usage: uv run python -m scripts.probe_background [--idle 30] [--load 60]
"""
import multiprocessing as mp
import subprocess
import sys
import time

import psutil

from scripts.run_onnx import cpu_seconds


def busy(core):
    psutil.Process().cpu_affinity([core])
    while True:
        pass


def phase(name, seconds, sweep, load_pids, names):
    before, t0 = cpu_seconds(), time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        time.sleep(2)
        if sweep:
            cpu_seconds()
    after, wall = cpu_seconds(), time.perf_counter() - t0
    for p in psutil.process_iter(["name"]):
        names[p.pid] = p.info["name"]
    by_name, pids = {}, {}
    for pid in before.keys() & after.keys():
        if pid not in load_pids and pid != 0:
            n = names.get(pid, "?")
            c = max(after[pid] - before[pid], 0.0) / wall
            by_name[n] = by_name.get(n, 0.0) + c
            if c >= 0.05:
                pids.setdefault(n, []).append(f"{pid}:{c:.2f}")
    top = sorted(by_name.items(), key=lambda kv: -kv[1])[:12]
    print(f"\n== {name} ({wall:.0f} s): total other {sum(by_name.values()):.2f} cores")
    for n, c in top:
        print(f"{c:6.2f}  {n}  {' '.join(pids.get(n, []))}")


def ps(cmd):
    r = subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True, timeout=120)
    return (r.stdout + r.stderr).strip()


def main():
    def arg(k, d):
        return int(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d

    idle_s, load_s = arg("--idle", 30), arg("--load", 60)
    names = {}
    for p in psutil.process_iter(["name"]):
        names[p.pid] = p.info["name"]
    phase("idle", idle_s, False, set(), names)
    procs = [mp.Process(target=busy, args=(c,), daemon=True) for c in range(10)]
    try:
        for p in procs:
            p.start()
        load_pids = {p.pid for p in procs} | {psutil.Process().pid}
        time.sleep(2)
        phase("load, start/end snapshots only", load_s, False, load_pids, names)
        phase("load + process_iter sweep every 2 s", load_s, True, load_pids, names)
        phase("load, start/end snapshots only (repeat)", load_s, False, load_pids, names)
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
        for p in procs:
            p.join(5)
    print("\nWmiPrvSE after (providers hosted):\n" + ps(
        "Get-CimInstance Win32_Process -Filter \"Name='WmiPrvSE.exe'\" | Select ProcessId,CommandLine | Format-List | Out-String"))
    print("\nWMI-Activity clients (last 200 events):\n" + ps(
        "try { Get-WinEvent -LogName Microsoft-Windows-WMI-Activity/Operational -MaxEvents 200 -ErrorAction Stop | "
        "ForEach-Object { $_.Properties[4].Value } | Group-Object | Sort Count -Desc | Select -First 10 | Out-String } "
        "catch { 'unreadable: ' + $_.Exception.Message }"))


if __name__ == "__main__":
    main()
