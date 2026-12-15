"""Learning curve, checkpoint evaluation table and speed/effort plot for a multi-seed SAC run.

Example:
    python scripts/analyze_long_run.py --run-dir artifacts/runs/sac-long \
        --eval-dir artifacts/results/sac-long-eval --compare-dir artifacts/runs/sac-multi
"""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Two-sided 95% Student-t critical values by degrees of freedom (avoids a SciPy dependency).
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}

BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1f1f1e", "#6b6a64", "#e4e3dd"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def ci95(values: np.ndarray, axis: int = 0) -> np.ndarray:
    """Half-width of a Student-t 95% confidence interval across seeds."""
    n = values.shape[axis]
    if n < 2:
        return np.zeros(np.delete(values.shape, axis))
    return T975.get(n - 1, 1.96) * values.std(axis=axis, ddof=1) / np.sqrt(n)


def style(ax: plt.Axes) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def training_curves(run_dir: Path, window: int) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Return timesteps, smoothed returns (seeds x steps) and seed names."""
    seeds = sorted(p for p in run_dir.glob("seed-*") if (p / "training_metrics.csv").exists())
    curves = []
    steps = None
    for seed_dir in seeds:
        rows = read_csv(seed_dir / "training_metrics.csv")
        returns = np.array([float(r["return"]) for r in rows])
        smoothed = np.convolve(returns, np.ones(window) / window, mode="valid")
        curves.append(smoothed)
        steps = np.array([int(r["timesteps"]) for r in rows])[window - 1:]
    length = min(len(c) for c in curves)
    return steps[:length], np.array([c[:length] for c in curves]), [s.name for s in seeds]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=Path("artifacts/runs/sac-long"))
    parser.add_argument("--eval-dir", type=Path, default=Path("artifacts/results/sac-long-eval"))
    parser.add_argument("--compare-dir", type=Path, help="Earlier run to overlay (e.g. sac-multi).")
    parser.add_argument("--plot-dir", type=Path, default=Path("artifacts/plots"))
    parser.add_argument("--window", type=int, default=10, help="Moving-average window (episodes).")
    args = parser.parse_args()
    args.plot_dir.mkdir(parents=True, exist_ok=True)

    # ---- checkpoint evaluation table -------------------------------------------------
    by_step: dict[int, dict[str, list[float]]] = {}
    for path in sorted(args.eval_dir.glob("seed-*-step-*.csv")):
        step = int(path.stem.split("-step-")[1])
        rows = read_csv(path)
        entry = by_step.setdefault(step, {"return": [], "speed": [], "act2": [], "ret_std": []})
        returns = [float(r["return"]) for r in rows]
        entry["return"].append(np.mean(returns))
        entry["ret_std"].append(np.std(returns))
        entry["speed"].append(np.mean([float(r["mean_forward_velocity"]) for r in rows]))
        entry["act2"].append(np.mean([float(r["mean_squared_action"]) for r in rows]))
    eval_steps = np.array(sorted(by_step))
    table = []
    for step in eval_steps:
        e = {k: np.array(v) for k, v in by_step[step].items()}
        table.append({
            "timesteps": int(step),
            "seeds": len(e["return"]),
            "return_mean": e["return"].mean(),
            "return_std_across_seeds": e["return"].std(ddof=1),
            "return_ci95": float(ci95(e["return"])),
            "return_min_seed": e["return"].min(),
            "within_seed_episode_std": e["ret_std"].mean(),
            "speed_mean": e["speed"].mean(),
            "speed_std": e["speed"].std(ddof=1),
            "mean_squared_action": e["act2"].mean(),
            # Σ action² per metre (6 joints × mean action² per step / metres per step)
            "effort_per_metre": (6 * e["act2"] / (e["speed"] * 0.05)).mean(),
        })
    table_path = args.eval_dir / "summary.csv"
    with table_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print(f"Saved table: {table_path}")
    for row in table:
        print(f"{row['timesteps']:>8} | return {row['return_mean']:8.0f} ± {row['return_ci95']:5.0f} (95% CI)"
              f" | speed {row['speed_mean']:5.2f} m/s | act² {row['mean_squared_action']:.3f}"
              f" | effort/m {row['effort_per_metre']:.2f}")

    # ---- learning curve ----------------------------------------------------------------
    steps, curves, names = training_curves(args.run_dir, args.window)
    mean, half = curves.mean(axis=0), ci95(curves)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    style(ax)
    ax.fill_between(steps, mean - half, mean + half, color=BLUE, alpha=0.18, linewidth=0)
    ax.plot(steps, mean, color=BLUE, linewidth=2,
            label=f"SAC 1M, training return ({len(names)} seeds, {args.window}-ep. avg, 95% CI)")
    if args.compare_dir:
        c_steps, c_curves, _ = training_curves(args.compare_dir, args.window)
        ax.plot(c_steps, c_curves.mean(axis=0), color=ORANGE, linewidth=2, linestyle="--",
                label="SAC 100k from checkpoint 2 (before truncation fix)")
    eval_mean = np.array([r["return_mean"] for r in table])
    eval_ci = np.array([r["return_ci95"] for r in table])
    ax.errorbar(eval_steps, eval_mean, yerr=eval_ci, fmt="o", color=INK, markersize=6,
                capsize=3, linewidth=1.2, label="Deterministic evaluation, 10 held-out episodes (95% CI)")
    ax.annotate(f"{eval_mean[-1]:,.0f}".replace(",", " "), (eval_steps[-1], eval_mean[-1]),
                textcoords="offset points", xytext=(-8, 10), ha="right", fontsize=9, color=INK)
    ax.set_xlabel("Environment steps", color=INK)
    ax.set_ylabel("Episode return", color=INK)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v / 1e3:.0f}k"))
    ax.set_title("HalfCheetah-v5: SAC learning curve", loc="left", color=INK, fontsize=12)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.tight_layout()
    curve_path = args.plot_dir / "sac-long-learning.png"
    fig.savefig(curve_path, dpi=180)
    plt.close(fig)
    print(f"Saved plot: {curve_path}")

    # ---- per-seed curves (stability) -----------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 4.6))
    style(ax)
    seed_colors = [BLUE, ORANGE, "#1baf7a"]
    for curve, name, color in zip(curves, names, seed_colors):
        ax.plot(steps, curve, color=color, linewidth=1.6, label=name)
    ax.set_xlabel("Environment steps", color=INK)
    ax.set_ylabel("Episode return (10-ep. avg)", color=INK)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v / 1e3:.0f}k"))
    ax.set_title("Per-seed training curves", loc="left", color=INK, fontsize=12)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    seeds_path = args.plot_dir / "sac-long-per-seed.png"
    fig.savefig(seeds_path, dpi=180)
    plt.close(fig)
    print(f"Saved plot: {seeds_path}")

    # ---- speed vs control effort across training ------------------------------------------
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    speeds = np.array([r["speed_mean"] for r in table])
    effort = np.array([r["mean_squared_action"] for r in table])
    ax.plot(effort, speeds, color=MUTED, linewidth=1, zorder=1)
    ax.scatter(effort, speeds, s=60, color=BLUE, edgecolor="white", linewidth=2, zorder=2)
    for x, y, step in zip(effort, speeds, eval_steps):
        ax.annotate(f"{step / 1e3:.0f}k", (x, y), textcoords="offset points", xytext=(8, -4),
                    fontsize=9, color=MUTED)
    ax.set_xlabel("Mean squared action per joint", color=INK)
    ax.set_ylabel("Mean forward speed [m/s]", color=INK)
    ax.set_title("Speed vs. control effort during training", loc="left", color=INK, fontsize=12)
    fig.tight_layout()
    tradeoff_path = args.plot_dir / "sac-long-speed-vs-effort.png"
    fig.savefig(tradeoff_path, dpi=180)
    plt.close(fig)
    print(f"Saved plot: {tradeoff_path}")


if __name__ == "__main__":
    main()
