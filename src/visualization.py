import csv

import matplotlib.pyplot as plt
from PIL import Image

from rendering import render


def save_image(chromosome, path):
    render(chromosome).save(path)


def save_gif(snapshots, path):
    frames = [render(ch).resize((300, 300), Image.NEAREST)
              for ch in snapshots.values()]
    frames[0].save(path, save_all=True, append_images=frames[1:],
                   duration=150, loop=0)


def save_csv(history, path):
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["generation", "best", "average"])
        writer.writerows(history)


def plot_convergence(histories, path):
    plt.figure(figsize=(9, 5))
    for name, history in histories.items():
        generations, best, average = zip(*history)
        plt.plot(generations, best, label=f"{name} - best")
        plt.plot(generations, average, "--", alpha=0.5, label=f"{name} - average")
    plt.xlabel("Generation")
    plt.ylabel("Fitness (negative SSD)")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
