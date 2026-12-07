import csv, time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw

SIZE = 100

N_TRI = 50  # number of triangles
SEED = 42
LOW  = np.array([0, 0, 0, 0, 0, 0,   0,   0,   0,  20])
HIGH = np.array([100]*6 + [255, 255, 255, 150])

P_MUT, P_SWAP = 0.05, 0.05

raw = Image.open("target.png")
small = raw.convert("RGB").resize((SIZE, SIZE), Image.LANCZOS)
target = np.array(small,dtype=np.int32)

print(target.shape,target[50,50])


def random_chromosome(rng):
    return rng.integers(LOW, HIGH+1, size=(N_TRI, 10), dtype=np.int32)
def render(ch):
    img = Image.new("RGBA", (SIZE, SIZE), (255, 255, 255, 255))
    draw = ImageDraw.Draw(img, "RGBA")
    for g in ch.tolist():
        draw.polygon(g[:6], fill=tuple(g[6:]))
    bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
    img = Image.alpha_composite(bg, img).convert("RGB")
    return img
def fitness(ch,target):
    diff = target - np.array(render(ch),dtype=np.int32)
    return -int(np.sum(diff**2))  

def mutate(ch, rng, mode="gaussian"):
    child = ch.copy()
    for i in range(N_TRI):
        if rng.random() >= P_MUT:
            continue
        vertex  = rng.integers(3)
        channel = rng.integers(4)
        x_col = 2 * vertex
        y_col = 2 * vertex + 1
        c_col = 6 + channel
        cols  = [x_col, y_col, c_col]
        if mode == "gaussian":
            std = np.array([10, 10, 25])
            new_vals = child[i, cols] + rng.normal(0, std, size=3)
            new_vals = np.rint(new_vals)
        else:                                
            new_vals = rng.integers(LOW[cols], HIGH[cols] + 1, size=3)
        child[i, cols] = np.clip(new_vals, LOW[cols], HIGH[cols])
    if rng.random() < P_SWAP:
        a, b = rng.choice(N_TRI, size=2, replace=False)
        child[[a, b]] = child[[b, a]]

    return child

rng = np.random.default_rng(SEED)
best = random_chromosome(rng)
best_fit = fitness(best, target)
for step in range(50001):
    child = mutate(best, rng)
    f = fitness(child, target)
    if f > best_fit:
        best, best_fit = child, f
    if step % 1000 == 0:
        print(step, best_fit)
render(best).resize((400, 400)).show()