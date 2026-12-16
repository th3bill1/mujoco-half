"""Zero-shot transfer of trained policies to changed physics (no retraining).

Every model is evaluated deterministically on the nominal environment and on each
condition of a one-factor-at-a-time grid (``configs/transfer_grid.yaml``). Reward
weights stay at their stock values, so returns are comparable across conditions.

Outputs (``--output-dir``):
    episodes.csv        one row per model x condition x episode, incl. gait features
    per_model.csv       mean per model x condition (the unit of replication for statistics)
    summary.csv         mean and 95% CI across models per condition, incl. speed retained vs nominal
    summary.md          report-ready Markdown tables
    metadata.json       models, grid, eval seeds, command, git commit, runtime, wall-clock time
Plots (``--plot-dir``):
    transfer-speed-retention.png, transfer-gait-features.png

Example:
    python scripts/evaluate_transfer.py --models artifacts/runs/sac-long/seed-*/model_final.zip
"""

import argparse
import csv
import datetime as dt
import glob
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.envs import EnvironmentConfig, make_env  # noqa: E402
from src.utils import runtime_info, write_json  # noqa: E402

FACTORS = ["friction_scale", "mass_scale", "gear_scale", "stiffness_scale", "damping_scale"]
FACTOR_LABELS = {
    "friction_scale": "Floor friction",
    "mass_scale": "Body mass",
    "gear_scale": "Actuator strength (gear)",
    "stiffness_scale": "Joint stiffness",
    "damping_scale": "Joint damping",
}
FEATURES = ["return", "mean_speed", "speed_cv", "mean_squared_action", "effort_per_metre",
            "stride_hz", "stride_length", "back_duty", "front_duty", "torso_contact",
            "pitch_mean", "pitch_std", "flip_fraction", "joint_amplitude", "displacement"]
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
BLUE, INK, MUTED, GRID = "#2a78d6", "#1f1f1e", "#6b6a64", "#e4e3dd"


def model_label(path: Path) -> str:
    """e.g. artifacts/runs/sac-long/seed-47/model_final.zip -> sac-long/seed-47"""
    return f"{path.parent.parent.name}/{path.parent.name}"


def conditions(grid: dict[str, list[float]]) -> list[tuple[str, float]]:
    result = [("nominal", 1.0)]
    for factor in FACTORS:
        for value in grid.get(factor, []):
            if float(value) != 1.0:
                result.append((factor, float(value)))
    unknown = set(grid) - set(FACTORS)
    if unknown:
        raise ValueError(f"Unknown factors in grid: {sorted(unknown)}")
    return result


def run_job(job: dict[str, Any]) -> list[dict[str, Any]]:
    """Evaluate one model on one condition (executed in a worker process)."""
    import torch
    torch.set_num_threads(1)
    from src.gait import gait_features, rollout
    from src.sac import SACAgent

    base = EnvironmentConfig.from_yaml(job["env_config"])
    env_config = base if job["factor"] == "nominal" else replace(base, **{job["factor"]: job["scale"]})
    agent = SACAgent.load(job["model"], device="cpu")
    env = make_env(env_config, seed=job["eval_seed"])
    rows = []
    try:
        for episode in range(job["episodes"]):
            seed = job["eval_seed"] + episode
            trace = rollout(env, lambda obs: agent.predict(obs, deterministic=True), seed)
            rows.append({
                "model": job["label"], "factor": job["factor"], "scale": job["scale"],
                "episode": episode + 1, "eval_seed": seed, **gait_features(trace),
            })
    finally:
        env.close()
    return rows


def ci95(values: np.ndarray) -> float:
    values = values[np.isfinite(values)]
    n = len(values)
    if n < 2:
        return float("nan")
    return T975.get(n - 1, 1.96) * float(np.std(values, ddof=1)) / np.sqrt(n)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(episodes: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    keys = sorted({(r["model"], r["factor"], r["scale"]) for r in episodes})
    per_model = []
    for model, factor, scale in keys:
        subset = [r for r in episodes if (r["model"], r["factor"], r["scale"]) == (model, factor, scale)]
        row = {"model": model, "factor": factor, "scale": scale, "episodes": len(subset)}
        for feature in FEATURES:
            row[feature] = float(np.nanmean([r[feature] for r in subset]))
        row["speed_std_between_episodes"] = float(np.std([r["mean_speed"] for r in subset]))
        per_model.append(row)
    nominal_speed = {r["model"]: r["mean_speed"] for r in per_model if r["factor"] == "nominal"}
    nominal_effort = {r["model"]: r["effort_per_metre"] for r in per_model if r["factor"] == "nominal"}
    for row in per_model:
        row["speed_retained_pct"] = 100 * row["mean_speed"] / nominal_speed[row["model"]]
        row["effort_change_pct"] = 100 * (row["effort_per_metre"] / nominal_effort[row["model"]] - 1)

    summary = []
    order = conditions({f: sorted({r["scale"] for r in per_model if r["factor"] == f}) for f in FACTORS})
    for factor, scale in order:
        subset = [r for r in per_model if r["factor"] == factor and r["scale"] == scale]
        if not subset:
            continue
        row = {"factor": factor, "scale": scale, "models": len(subset)}
        for metric in ["speed_retained_pct", "effort_change_pct", *FEATURES]:
            values = np.array([r[metric] for r in subset], dtype=float)
            row[f"{metric}_mean"] = float(np.nanmean(values))
            row[f"{metric}_ci95"] = ci95(values)
        row["speed_min_model"] = float(min(r["mean_speed"] for r in subset))
        summary.append(row)
    return per_model, summary


def fmt(value: float, ci: float, digits: int = 1) -> str:
    if not np.isfinite(value):
        return "–"
    return f"{value:.{digits}f} ± {ci:.{digits}f}" if np.isfinite(ci) else f"{value:.{digits}f}"


def markdown(summary: list[dict[str, Any]], meta: dict[str, Any]) -> str:
    lines = [
        "# Zero-shot transfer to changed physics",
        "",
        f"Models: {', '.join(meta['models'])}  ",
        f"Episodes per model and condition: {meta['episodes']} (deterministic policy, eval seeds "
        f"{meta['eval_seed']}–{meta['eval_seed'] + meta['episodes'] - 1}, not used in training)  ",
        "Values: mean ± 95% CI across models (Student t, n = number of models). "
        "Speed retained = speed in condition / speed of the same model in the nominal environment.  ",
        "Effort/m = Σ action² over the episode / distance travelled (cost-of-transport proxy). "
        "Duty = fraction of steps in which the leg touches the floor. Flip = fraction of steps with |torso pitch| > 90°.  ",
        "Limitation: contacts are sampled once per action step (every 5 physics frames, 0.05 s), so short "
        "foot strikes are missed and duty factors are underestimated; compare them only relative to each other.",
        "",
    ]
    nominal = next(r for r in summary if r["factor"] == "nominal")
    header = ("| Scale | Speed [m/s] | Speed retained [%] | Return | Effort/m | Stride [Hz] "
              "| Back duty | Front duty | Pitch std [rad] | Flip [%] |")
    sep = "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"

    def line(r: dict[str, Any], label: str) -> str:
        return (f"| {label} | {fmt(r['mean_speed_mean'], r['mean_speed_ci95'], 2)} "
                f"| {fmt(r['speed_retained_pct_mean'], r['speed_retained_pct_ci95'])} "
                f"| {fmt(r['return_mean'], r['return_ci95'], 0)} "
                f"| {fmt(r['effort_per_metre_mean'], r['effort_per_metre_ci95'], 2)} "
                f"| {fmt(r['stride_hz_mean'], r['stride_hz_ci95'], 2)} "
                f"| {fmt(r['back_duty_mean'], r['back_duty_ci95'], 2)} "
                f"| {fmt(r['front_duty_mean'], r['front_duty_ci95'], 2)} "
                f"| {fmt(r['pitch_std_mean'], r['pitch_std_ci95'], 3)} "
                f"| {fmt(100 * r['flip_fraction_mean'], 100 * r['flip_fraction_ci95'], 1)} |")

    for factor in FACTORS:
        rows = sorted([r for r in summary if r["factor"] == factor] + [nominal], key=lambda r: r["scale"])
        if len(rows) == 1:
            continue
        lines += [f"## {FACTOR_LABELS[factor]} (`{factor}`)", "", header, sep]
        lines += [line(r, f"**×{r['scale']:g}**" if r["factor"] == "nominal" else f"×{r['scale']:g}")
                  for r in rows]
        lines.append("")
    return "\n".join(lines)


def style(ax: Any) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


# Physical bounds used to clip CI bands (t-intervals with n=3 can leave the valid range).
BOUNDS = {"back_duty": (0, 1), "front_duty": (0, 1), "flip_fraction": (0, 1), "stride_hz": (0, None),
          "effort_per_metre": (0, None), "pitch_std": (0, None), "mean_speed": (None, None),
          "speed_retained_pct": (None, None)}
LOG_METRICS = {"effort_per_metre"}


def plot_metric_grid(per_model, summary, metrics, path: Path, title: str, share_y: bool = True) -> None:
    import matplotlib.pyplot as plt

    factors = [f for f in FACTORS if any(r["factor"] == f for r in summary)]
    nominal = next(r for r in summary if r["factor"] == "nominal")
    models = sorted({r["model"] for r in per_model})
    fig, axes = plt.subplots(len(metrics), len(factors), figsize=(3.1 * len(factors), 2.5 * len(metrics)),
                             sharey="row" if share_y else False, squeeze=False)
    for col, factor in enumerate(factors):
        rows = sorted([r for r in summary if r["factor"] == factor] + [nominal], key=lambda r: r["scale"])
        scales = np.array([r["scale"] for r in rows])
        # Use a symlog-like position so that a 0.0 scale (no springs / no damping) can be shown.
        xpos = np.where(scales > 0, np.log2(np.maximum(scales, 1e-9)), np.log2(min(s for s in scales if s > 0)) - 1)
        for row_index, (metric, label, factor_y) in enumerate(metrics):
            ax = axes[row_index][col]
            style(ax)
            for model in models:
                values = []
                for r in rows:
                    match = [m for m in per_model if m["model"] == model and m["scale"] == r["scale"]
                             and (m["factor"] == factor or (m["factor"] == "nominal" and r["factor"] == "nominal"))]
                    values.append(match[0][metric] * factor_y if match else np.nan)
                ax.plot(xpos, values, color=MUTED, linewidth=0.8, alpha=0.6)
            mean = np.array([r[f"{metric}_mean"] for r in rows]) * factor_y
            ci = np.array([r[f"{metric}_ci95"] for r in rows]) * factor_y
            low, high = BOUNDS.get(metric, (None, None))
            scale_low = None if low is None else low * factor_y
            scale_high = None if high is None else high * factor_y
            band_low = np.clip(mean - ci, scale_low, scale_high) if scale_low is not None or scale_high is not None else mean - ci
            band_high = np.clip(mean + ci, scale_low, scale_high) if scale_low is not None or scale_high is not None else mean + ci
            if metric in LOG_METRICS:
                ax.set_yscale("log")
                from matplotlib.ticker import FuncFormatter, LogLocator
                ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
                ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
                ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
                band_low = np.maximum(band_low, np.nanmin(mean) * 0.5)
            ax.fill_between(xpos, band_low, band_high, color=BLUE, alpha=0.18, linewidth=0)
            ax.plot(xpos, mean, color=BLUE, linewidth=2, marker="o", markersize=5,
                    markeredgecolor="white", markeredgewidth=1.5)
            nominal_x = xpos[list(scales).index(1.0)]
            ax.axvline(nominal_x, color=MUTED, linewidth=0.8, linestyle=":")
            if metric == "speed_retained_pct":
                ax.axhline(100, color=MUTED, linewidth=0.8, linestyle="--")
            ax.set_xticks(xpos)
            ax.set_xticklabels([f"×{s:g}" for s in scales], rotation=45)
            if col == 0:
                ax.set_ylabel(label, color=INK, fontsize=9)
            if row_index == 0:
                ax.set_title(FACTOR_LABELS[factor], color=INK, fontsize=10, loc="left")
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=12)
    fig.text(0.01, 0.005, "Blue: mean ± 95% CI across models (n = 3, clipped to valid range); grey: individual models; dotted: stock value.",
             color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=["artifacts/runs/sac-long/seed-*/model_final.zip"],
                        help="Model files or glob patterns.")
    parser.add_argument("--env-config", default="configs/environment.yaml")
    parser.add_argument("--grid", default="configs/transfer_grid.yaml")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--eval-seed", type=int, default=100000,
                        help="First evaluation seed; must not overlap training reset seeds.")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/results/transfer-sac-long"))
    parser.add_argument("--plot-dir", type=Path, default=Path("artifacts/plots/transfer-sac-long"))
    args = parser.parse_args()

    models = sorted({Path(p) for pattern in args.models for p in (glob.glob(pattern) or [pattern])})
    missing = [str(m) for m in models if not m.exists()]
    if missing:
        raise FileNotFoundError(f"Models not found: {missing}")
    grid = yaml.safe_load(Path(args.grid).read_text(encoding="utf-8"))
    condition_list = conditions(grid)
    jobs = [{"model": str(m), "label": model_label(m), "factor": f, "scale": s, "episodes": args.episodes,
             "eval_seed": args.eval_seed, "env_config": args.env_config}
            for m in models for f, s in condition_list]
    print(f"{len(models)} models x {len(condition_list)} conditions x {args.episodes} episodes "
          f"= {len(jobs) * args.episodes} episodes on {args.workers} workers")

    start = time.time()
    episodes: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for done, rows in enumerate(pool.map(run_job, jobs), start=1):
            episodes.extend(rows)
            if done % max(1, len(jobs) // 10) == 0 or done == len(jobs):
                print(f"  {done}/{len(jobs)} jobs ({time.time() - start:.0f} s)", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.plot_dir.mkdir(parents=True, exist_ok=True)
    per_model, summary = aggregate(episodes)
    write_csv(args.output_dir / "episodes.csv", episodes)
    write_csv(args.output_dir / "per_model.csv", per_model)
    write_csv(args.output_dir / "summary.csv", summary)

    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=REPO, capture_output=True,
                                    text=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = "unknown", None
    meta = {
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "command": " ".join([Path(sys.executable).name, *sys.argv]),
        "git_commit": commit, "git_dirty": dirty,
        "models": [model_label(m) for m in models], "model_paths": [str(m) for m in models],
        "environment": EnvironmentConfig.from_yaml(args.env_config).as_dict(),
        "grid": grid, "episodes": args.episodes, "eval_seed": args.eval_seed,
        "deterministic_policy": True, "wall_clock_seconds": round(time.time() - start, 1),
        "runtime": runtime_info(),
    }
    write_json(args.output_dir / "metadata.json", meta)
    (args.output_dir / "summary.md").write_text(markdown(summary, meta), encoding="utf-8")

    plot_metric_grid(per_model, summary, [("speed_retained_pct", "Speed retained [%]", 1.0),
                                          ("mean_speed", "Speed [m/s]", 1.0)],
                     args.plot_dir / "transfer-speed-retention.png",
                     "Zero-shot transfer: forward speed under changed physics")
    plot_metric_grid(per_model, summary, [("effort_per_metre", "Effort per metre (log)", 1.0),
                                          ("stride_hz", "Stride frequency [Hz]", 1.0),
                                          ("back_duty", "Back-leg duty factor", 1.0),
                                          ("pitch_std", "Torso pitch std [rad]", 1.0),
                                          ("flip_fraction", "Upside-down [% steps]", 100.0)],
                     args.plot_dir / "transfer-gait-features.png",
                     "Zero-shot transfer: gait features under changed physics", share_y=False)
    print(f"Results: {args.output_dir}  Plots: {args.plot_dir}  ({time.time() - start:.0f} s)")


if __name__ == "__main__":
    main()
