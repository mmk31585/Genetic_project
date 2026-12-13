from pathlib import Path

import numpy as np
from PIL import Image

from config import SIZE
from genetic_algorithm import run, gaussian_mutation, uniform_mutation
from visualization import save_image, save_gif, save_csv, plot_convergence

ROOT = Path(__file__).resolve().parent.parent
IMAGES = ROOT / "images"
RESULTS = ROOT / "results"


def load_target(path):
    if not path.exists():
        raise SystemExit(f"Put your target image here: {path}")
    original = Image.open(path).convert("RGBA")
    white = Image.new("RGBA", original.size, "white") 
    flat = Image.alpha_composite(white, original).convert("RGB")
    small = flat.resize((SIZE, SIZE), Image.LANCZOS)
    small.save(IMAGES / "target_100.png")
    return np.array(small, dtype=np.int32)


def main():
    RESULTS.mkdir(exist_ok=True)
    target = load_target(IMAGES / "target.png")

    history_a, snapshots_a = run(target, "gaussian", gaussian_mutation)
    history_b, snapshots_b = run(target, "uniform", uniform_mutation)

    for gen in (100, 500, 1500):
        save_image(snapshots_a[gen], IMAGES / f"generation_{gen}.png")
    save_image(snapshots_a[max(snapshots_a)], RESULTS / "final_gaussian.png")
    save_image(snapshots_b[max(snapshots_b)], RESULTS / "final_random.png")

    save_gif(snapshots_a, RESULTS / "evolution.gif")
    save_csv(history_a, RESULTS / "gaussian_fitness.csv")
    save_csv(history_b, RESULTS / "random_fitness.csv")
    plot_convergence({"gaussian": history_a, "uniform": history_b},
                     RESULTS / "convergence.png")
    print("Done.")


if __name__ == "__main__":
    main()
