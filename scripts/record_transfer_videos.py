"""Record labelled videos of a trained policy under changed physics (zero-shot transfer).

Single clips show one condition; comparison clips put several conditions (or models)
side by side, stepping in lockstep from the same initial state. Every frame carries
the condition, model, live speed, distance and an "upside down" warning.

Example:
    python scripts/record_transfer_videos.py
Outputs: artifacts/videos/transfer/*.mp4 (+ .json sidecars) and an index README.md.
"""

import argparse
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.envs import EnvironmentConfig, make_env  # noqa: E402
from src.record import _render_centered  # noqa: E402
from src.utils import write_json  # noqa: E402

FACTOR_PL = {
    "nominal": "Normalne warunki",
    "friction_scale": "Tarcie podłoża",
    "mass_scale": "Masa ciała",
    "gear_scale": "Siła mięśni (gear)",
    "stiffness_scale": "Sprężyny w stawach",
    "damping_scale": "Amortyzatory w stawach",
}
MODEL = "artifacts/runs/sac-long/seed-{seed}/model_final.zip"

# (file name, [(seed, factor, scale), ...], short Polish description for the index)
CLIPS = [
    ("01-normalne-seed47", [(47, "nominal", 1.0)], "Punkt odniesienia: agent w warunkach treningowych."),
    ("02-tarcie-x0.1-lod-seed47", [(47, "friction_scale", 0.1)], "Bardzo ślisko (lód): nogi się ślizgają, bieg wolniejszy, ale stabilny."),
    ("03-tarcie-x4-seed47", [(47, "friction_scale", 4.0)], "Bardzo przyczepne podłoże: nogi się „zakleszczają”, gepard koziołkuje."),
    ("04-masa-x0.5-lekki-seed47", [(47, "mass_scale", 0.5)], "Lżejsze ciało = za dużo mocy: przewraca się na plecy."),
    ("05-masa-x2-ciezki-seed47", [(47, "mass_scale", 2.0)], "Cięższe ciało = za mało mocy: stabilnie, ale wolno, drobne kroki."),
    ("06-miesnie-x0.5-slabe-seed47", [(47, "gear_scale", 0.5)], "Słabsze mięśnie: bardzo wolno, szybkie drobne kroki, noga długo na ziemi."),
    ("07-miesnie-x1.5-silne-seed47", [(47, "gear_scale", 1.5)], "Silniejsze mięśnie: za dużo mocy, niestabilnie, przewraca się."),
    ("08-sprezyny-x0-brak-seed47", [(47, "stiffness_scale", 0.0)], "Bez sprężyn w stawach: gepard prawie stoi w miejscu."),
    ("09-sprezyny-x2-seed47", [(47, "stiffness_scale", 2.0)], "Dwa razy sztywniejsze stawy: niestabilnie, częściowo na plecach."),
    ("10-amortyzatory-x0-brak-seed47", [(47, "damping_scale", 0.0)], "Bez tłumienia: ruch się „rozkręca”, gepard się przewraca."),
    ("11-amortyzatory-x2-seed47", [(47, "damping_scale", 2.0)], "Dwa razy mocniejsze tłumienie: stabilnie, ale wolno, jak w smole."),
    ("20-porownanie-masa-lekki-normalny-ciezki", [(47, "mass_scale", 0.5), (47, "nominal", 1.0), (47, "mass_scale", 2.0)],
     "O3: dwa tryby zawodzenia. Lewo: za dużo mocy (przewraca się). Środek: normalnie. Prawo: za mało mocy (wolno)."),
    ("21-porownanie-miesnie-slabe-normalne-silne", [(47, "gear_scale", 0.5), (47, "nominal", 1.0), (47, "gear_scale", 1.5)],
     "O3 / H2: to samo zjawisko dla siły mięśni; słabe mięśnie wyglądają jak ciężkie ciało."),
    ("22-porownanie-seedy-amortyzatory-x0.5", [(123, "damping_scale", 0.5), (47, "damping_scale", 0.5)],
     "O4: te same warunki, dwa agenci z prawie identycznym wynikiem w normie. Seed 123 biegnie, seed 47 się przewraca."),
]


EPISODES_CSV = REPO / "artifacts/results/transfer-sac-long/episodes.csv"


def representative_seed(seed: int, factor: str, scale: float, default: int) -> int:
    """Eval seed of the episode closest to this model's mean speed and upside-down fraction.

    Uses the 10 evaluation episodes from scripts/evaluate_transfer.py so that a single
    recorded clip shows typical, not lucky or unlucky, behaviour.
    """
    import csv
    if not EPISODES_CSV.exists():
        return default
    with EPISODES_CSV.open(newline="", encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle)
                if r["model"].endswith(f"seed-{seed}") and r["factor"] == factor and float(r["scale"]) == scale]
    if not rows:
        return default
    speed = np.array([float(r["mean_speed"]) for r in rows])
    flip = np.array([float(r["flip_fraction"]) for r in rows])
    distance = ((speed - speed.mean()) / max(speed.std(), 0.1)) ** 2 + ((flip - flip.mean()) / max(flip.std(), 0.05)) ** 2
    return int(rows[int(np.argmin(distance))]["eval_seed"])


def load_font(size: int) -> Any:
    from PIL import ImageFont
    for path in ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/System/Library/Fonts/Helvetica.ttc",
                 "C:/Windows/Fonts/arialbd.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def scale_label(factor: str, scale: float) -> str:
    return FACTOR_PL[factor] if factor == "nominal" else f"{FACTOR_PL[factor]} x{scale:g}".replace(".", ",")


def annotate(frame: np.ndarray, lines: list[str], warning: bool, fonts: tuple[Any, Any]) -> np.ndarray:
    from PIL import Image, ImageDraw
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image, "RGBA")
    big, small = fonts
    draw.rectangle((0, 0, image.width, 58), fill=(255, 255, 255, 200))
    draw.text((8, 4), lines[0], fill=(31, 31, 30), font=big)
    draw.text((8, 32), lines[1], fill=(80, 80, 76), font=small)
    if warning:
        draw.rectangle((0, image.height - 34, image.width, image.height), fill=(200, 40, 40, 220))
        draw.text((8, image.height - 30), "NA PLECACH", fill=(255, 255, 255), font=big)
    return np.asarray(image)


def record(name: str, panels: list[tuple[int, str, float]], description: str, *, out_dir: Path,
           base: EnvironmentConfig, steps: int, fps: int, eval_seed: int) -> dict[str, Any]:
    import imageio.v2 as imageio
    import torch
    from src.sac import SACAgent

    torch.set_num_threads(2)
    fonts = (load_font(20), load_font(15))
    envs, agents, observations, start_x = [], [], [], []
    episode_seeds = [representative_seed(seed, factor, scale, eval_seed) for seed, factor, scale in panels]
    for (seed, factor, scale), episode_seed in zip(panels, episode_seeds):
        config = base if factor == "nominal" else replace(base, **{factor: scale})
        env = make_env(config, render_mode="rgb_array", seed=episode_seed)
        obs, _ = env.reset(seed=episode_seed)
        envs.append(env)
        agents.append(SACAgent.load(REPO / MODEL.format(seed=seed), device="cpu"))
        observations.append(obs)
        start_x.append(float(env.unwrapped.data.qpos[0]))
    dt = float(envs[0].unwrapped.dt)
    upside_steps = [0] * len(panels)
    speeds: list[list[float]] = [[] for _ in panels]
    path = out_dir / f"{name}.mp4"

    def frame_for(index: int, step: int, speed: float) -> np.ndarray:
        env = envs[index]
        seed, factor, scale = panels[index]
        x = float(env.unwrapped.data.qpos[0]) - start_x[index]
        pitch = (float(env.unwrapped.data.qpos[2]) + np.pi) % (2 * np.pi) - np.pi
        lines = [scale_label(factor, scale),
                 f"seed {seed}  |  {speed:5.1f} m/s  |  {x:6.1f} m  |  t = {step * dt:4.1f} s"]
        return annotate(_render_centered(env), lines, abs(pitch) > np.pi / 2, fonts)

    def compose(frames: list[np.ndarray]) -> np.ndarray:
        gap = np.full((frames[0].shape[0], 6, 3), 255, dtype=np.uint8)
        parts = []
        for i, frame in enumerate(frames):
            parts += ([gap] if i else []) + [frame]
        return np.concatenate(parts, axis=1)

    try:
        with imageio.get_writer(path, fps=fps, macro_block_size=1) as writer:
            writer.append_data(compose([frame_for(i, 0, 0.0) for i in range(len(panels))]))
            for step in range(1, steps + 1):
                frames = []
                for i, env in enumerate(envs):
                    action = agents[i].predict(observations[i], deterministic=True)
                    observations[i], _, _, _, info = env.step(action)
                    speed = float(info["x_velocity"])
                    speeds[i].append(speed)
                    pitch = (float(env.unwrapped.data.qpos[2]) + np.pi) % (2 * np.pi) - np.pi
                    upside_steps[i] += abs(pitch) > np.pi / 2
                    frames.append(frame_for(i, step, speed))
                writer.append_data(compose(frames))
    finally:
        for env in envs:
            env.close()

    summary = [{
        "seed": seed, "factor": factor, "scale": scale, "label": scale_label(factor, scale),
        "mean_speed": round(float(np.mean(speeds[i])), 2),
        "distance": round(float(envs[i].unwrapped.data.qpos[0]) - start_x[i], 1),
        "upside_down_pct": round(100 * upside_steps[i] / steps, 1),
        "episode_seed": episode_seeds[i],
    } for i, (seed, factor, scale) in enumerate(panels)]
    write_json(path.with_suffix(".json"), {
        "description": description, "panels": summary, "environment_steps": steps,
        "simulated_seconds": steps * dt, "fps": fps, "deterministic": True,
        "base_environment": base.as_dict(), "command": " ".join([Path(sys.executable).name, *sys.argv]),
    })
    print(f"{path.name}: " + "; ".join(f"{p['label']} s{p['seed']}: {p['mean_speed']} m/s, "
                                       f"{p['upside_down_pct']}% na plecach" for p in summary), flush=True)
    return {"file": path.name, "description": description, "panels": summary}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env-config", default="configs/environment.yaml")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/videos/transfer"))
    parser.add_argument("--steps", type=int, default=600, help="Environment steps per clip (0.05 s each).")
    parser.add_argument("--fps", type=int, default=20, help="20 fps = real time for HalfCheetah.")
    parser.add_argument("--eval-seed", type=int, default=100000)
    parser.add_argument("--only", nargs="*", help="Record only clips whose name contains one of these strings.")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    base = EnvironmentConfig.from_yaml(args.env_config)
    clips = [c for c in CLIPS if not args.only or any(s in c[0] for s in args.only)]

    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(record, name, panels, desc, out_dir=args.output_dir, base=base,
                               steps=args.steps, fps=args.fps, eval_seed=args.eval_seed)
                   for name, panels, desc in clips]
        results = [f.result() for f in futures]

    lines = ["# Filmiki: agent SAC (1M kroków) w zmienionej fizyce", "",
             f"Kazdy klip: {args.steps} kroków = {args.steps * 0.05:g} s symulacji, odtwarzane w czasie rzeczywistym "
             f"({args.fps} fps). Polityka deterministyczna. Dla każdego panelu wybrano ten z 10 epizodów ewaluacji "
             "(seedy 100000–100009), który jest najbliższy średniej danego agenta (prędkość i % czasu na plecach), "
             "czyli klip pokazuje typowe, a nie wyjątkowe zachowanie. "
             "Agent NIE był dotrenowywany w zmienionych warunkach. Czerwony pasek 'NA PLECACH' = |nachylenie tułowia| > 90 °", "",
             "Liczby poniżej dotyczą tylko tego jednego nagranego klipu; średnie z 10 epizodow sa w "
             "`artifacts/results/transfer-sac-long/summary.md`.", "",
             "| Plik | Co widać | Wynik w klipie |", "|---|---|---|"]
    for r in results:
        stats = "<br>".join(f"{p['label']} (seed {p['seed']}, epizod {p['episode_seed']}): {p['mean_speed']} m/s, "
                            f"{p['upside_down_pct']}% na plecach"
                            for p in r["panels"])
        lines.append(f"| `{r['file']}` | {r['description']} | {stats} |")
    (args.output_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Index: {args.output_dir / 'README.md'}")


if __name__ == "__main__":
    main()
