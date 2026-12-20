"""Plots for the Phase 6 experiments: medians over repeats from the CSVs scripts/run_experiments.py writes.

Rows with an error (failed or frozen runs) are left out. A missing CSV is skipped with a message.
Writes <dir>/plots/exp1_throughput_vs_users.png, exp2_batch_size.png, exp3_wait.png, exp4_backpressure.png,
exp5_backends.png. Accuracy for exp5 always comes from results/accuracy.csv (batch 8).

Usage: uv run python -m scripts.plot_results [--dir results]   (results/raw/quick for --quick runs)
"""
import argparse
import csv
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only, no window
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]  # fixed order, never cycled per chart
MODELS = ["resnet50", "distilbert"]


def load(path: Path) -> list[dict] | None:
    if not path.exists():
        print(f"skip {path.name}: not found", flush=True)
        return None
    with open(path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if not r.get("error")]
    if noisy := sum(float(r.get("other_cpu_cores") or 0) > 1 for r in rows):
        print(f"note {path.name}: {noisy} of {len(rows)} rows had other processes using over 1 core", flush=True)
    return rows


def medians(rows: list[dict], keys: list[str], value: str) -> dict[tuple, float]:
    """Median of `value` per distinct `keys` tuple; blank values are skipped."""
    by: dict[tuple, list[float]] = {}
    for r in rows:
        if r[value] != "":
            by.setdefault(tuple(r[k] for k in keys), []).append(float(r[value]))
    return {k: statistics.median(v) for k, v in by.items()}


def models_in(rows):
    return [m for m in MODELS if any(r["model"] == m for r in rows)]


def save(fig, out: Path, name: str):
    fig.tight_layout()
    fig.savefig(out / name, dpi=120)
    plt.close(fig)
    print(f"wrote {out / name}", flush=True)


def exp1(rows, out):
    order = {"naive": 0, "batched": 1, "batched-multi": 2}
    series = sorted({(r["mode"], r["batch_workers"]) for r in rows}, key=lambda s: (order[s[0]], int(s[1])))
    med = medians(rows, ["model", "mode", "batch_workers", "users"], "req_per_s")
    ms = models_in(rows)
    fig, axes = plt.subplots(1, len(ms), figsize=(6 * len(ms), 4.5), squeeze=False)
    for ax, model in zip(axes[0], ms):
        for color, (mode, w) in zip(COLORS, series):
            pts = sorted((int(u), v) for (m, mo, wo, u), v in med.items() if m == model and (mo, wo) == (mode, w))
            if pts:
                ax.plot(*zip(*pts), marker="o", lw=2, color=color,
                        label=f"batched-multi N={w}" if mode == "batched-multi" else mode)
        ax.set(title=model, xlabel="concurrent users", ylabel="throughput (req/s, median)", xscale="log")
        users = sorted({int(u) for (m, _, _, u) in med if m == model})
        ax.set_xticks(users, [str(u) for u in users])
        ax.grid(alpha=0.3)
        ax.legend()
    save(fig, out, "exp1_throughput_vs_users.png")


def exp2(rows, out):
    ms = models_in(rows)
    fig, axes = plt.subplots(2, len(ms), figsize=(6 * len(ms), 7), squeeze=False, sharex=True)
    for j, model in enumerate(ms):
        for i, (col, ylabel) in enumerate([("req_per_s", "throughput (req/s)"), ("p95_ms", "p95 latency (ms)")]):
            pts = sorted((int(b), v) for (m, b), v in medians(rows, ["model", "max_batch_size"], col).items() if m == model)
            ax = axes[i][j]
            ax.plot(*zip(*pts), marker="o", lw=2, color=COLORS[0])
            ax.set(ylabel=f"{ylabel}, median", xscale="log", title=model if i == 0 else "")
            ax.set_xticks([p[0] for p in pts], [str(p[0]) for p in pts])
            ax.grid(alpha=0.3)
        axes[1][j].set_xlabel("max_batch_size (wait 5 ms, 50 users)")
    save(fig, out, "exp2_batch_size.png")


def exp3(rows, out):
    ms = models_in(rows)
    thr, p95 = medians(rows, ["model", "max_wait_ms"], "req_per_s"), medians(rows, ["model", "max_wait_ms"], "p95_ms")
    fig, axes = plt.subplots(1, len(ms), figsize=(6 * len(ms), 4.5), squeeze=False)
    for ax, model in zip(axes[0], ms):
        pts = sorted((float(w), p95[(m, w)], v) for (m, w), v in thr.items() if m == model)
        ax.plot([p[1] for p in pts], [p[2] for p in pts], marker="o", lw=2, color=COLORS[0])
        for w, x, y in pts:
            ax.annotate(f"{w:g} ms", (x, y), textcoords="offset points", xytext=(6, 4), fontsize=9)
        ax.set(title=f"{model}: points labelled by max_wait_ms", xlabel="p95 latency (ms, median)",
               ylabel="throughput (req/s, median)")
        ax.grid(alpha=0.3)
    save(fig, out, "exp3_wait.png")


def exp4(rows, out):
    for r in rows:
        r["non_200"] = int(r["n_429"]) + int(r["n_err"])
    ms = models_in(rows)
    fig, axes = plt.subplots(2, len(ms), figsize=(6 * len(ms), 7), squeeze=False, sharex=True)
    for j, model in enumerate(ms):
        for i, (col, ylabel) in enumerate([("non_200", "non-200 answers per 10 s (429 + errors)"),
                                           ("p99_200_ms", "p99 of 200s (ms)")]):
            ax = axes[i][j]
            for color, lim in zip(COLORS, ["on", "off"]):
                pts = sorted((int(t), v) for (m, li, t), v in medians(rows, ["model", "limits", "t_s"], col).items()
                             if m == model and li == lim)
                if pts:
                    ax.plot(*zip(*pts), marker="o", lw=2, color=color, label=f"queue limits {lim}")
            ax.set(ylabel=f"{ylabel}, median", title=model if i == 0 else "")
            ax.grid(alpha=0.3)
            ax.legend()
        axes[1][j].set_xlabel("seconds into the measured window (open loop at 2x batched peak)")
    save(fig, out, "exp4_backpressure.png")


def exp5(rows, out):
    acc = {}
    for r in load(ROOT / "results" / "accuracy.csv") or []:
        if r["batch"] == "8":
            acc[(r["model"], {"onnx-fp32": "onnx"}.get(r["backend"], r["backend"]))] = float(r["top1_acc"])
    ms, backends = models_in(rows), ["torch", "onnx", "onnx-int8"]
    p50, p95 = medians(rows, ["model", "backend"], "p50_ms"), medians(rows, ["model", "backend"], "p95_ms")
    fig, axes = plt.subplots(1, len(ms), figsize=(6 * len(ms), 5), squeeze=False)
    for ax, model in zip(axes[0], ms):
        bs = [b for b in backends if (model, b) in p50]
        x = range(len(bs))
        ax.bar([i - 0.2 for i in x], [p50[(model, b)] for b in bs], 0.38, color=COLORS[0], label="p50")
        ax.bar([i + 0.2 for i in x], [p95[(model, b)] for b in bs], 0.38, color=COLORS[1], label="p95")
        ax.set_xticks(list(x), bs)
        ax.set(title=f"{model} (batched, 50 users)", ylabel="latency (ms, median)")
        ax.grid(alpha=0.3, axis="y")
        ax.legend()
        table = "top-1 accuracy (accuracy.csv, batch 8):\n" + "\n".join(
            f"  {b}: {acc[(model, b)]:.2%}" if (model, b) in acc else f"  {b}: n/a" for b in bs)
        ax.set_ylim(top=ax.get_ylim()[1] * 1.35)  # headroom so the table clears the bars
        ax.text(0.02, 0.97, table, transform=ax.transAxes, va="top", fontsize=9, family="monospace")
    save(fig, out, "exp5_backends.png")


def plot_all(d: Path) -> None:
    out = d / "plots"
    out.mkdir(parents=True, exist_ok=True)
    for name, fn in [("exp1_batching.csv", exp1), ("exp2_batch_size.csv", exp2), ("exp3_wait.csv", exp3),
                     ("exp4_backpressure_timeline.csv", exp4), ("exp5_backends.csv", exp5)]:
        rows = load(d / name)
        if rows:
            fn(rows, out)
        elif rows == []:
            print(f"skip {name}: no usable rows", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "results"))
    plot_all(Path(ap.parse_args().dir))


if __name__ == "__main__":
    main()
