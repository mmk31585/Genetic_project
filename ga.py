import csv, time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import matplotlib.pyplot as plt

SIZE = 100

N_TRI = 50  # number of triangles
SEED = 42
LOW  = np.array([0, 0, 0, 0, 0, 0,   0,   0,   0,  20])
HIGH = np.array([100]*6 + [255, 255, 255, 150])

P_MUT, P_SWAP = 0.05, 0.05

POP, K, ELITE = 50, 3, 2

GENS = 1500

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

def tournament(pop, fits, rng):
    idx = rng.choice(len(pop), size=K, replace=False)
    return pop[max(idx, key=lambda i: fits[i])]

def crossover(p1, p2, rng):
    mask = rng.random(N_TRI) < 0.5    
    return np.where(mask[:, None], p1, p2)


def run(target, mode, out):
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    pop = [random_chromosome(rng) for _ in range(POP)]
    history, frames, start = [], [], time.time()

    for gen in range(GENS + 1):
        fits = [fitness(ch, target) for ch in pop]
        order = np.argsort(fits)[::-1]         
        best = pop[order[0]]
        history.append((gen, fits[order[0]], float(np.mean(fits))))

        if gen % 50 == 0:
            frames.append(render(best).resize((300, 300), Image.NEAREST))
        if gen in (0, 1, 2, 3, 4, 5, 10, 20, 50, 100, 200, 500, 1000):
            render(best).save(out / f"generation_{gen}.png")
            print(mode, gen, fits[order[0]], f"{time.time()-start:.0f}s")
        if gen == GENS:
            break

        new_pop = [pop[i].copy() for i in order[:ELITE]]    # elitism
        while len(new_pop) < POP:
            p1 = tournament(pop, fits, rng)
            p2 = tournament(pop, fits, rng)
            new_pop.append(mutate(crossover(p1, p2, rng), rng, mode))
        pop = new_pop

    with open(out / "fitness.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["generation", "best", "average"])
        w.writerows(history)
    frames[0].save(out / "evolution.gif", save_all=True,
                   append_images=frames[1:], duration=150, loop=0)
    return history
results = {m: run(target, m, Path("results") / m) for m in ("gaussian", "uniform")}

plt.figure(figsize=(9, 5))
for mode, h in results.items():
    gens, best, avg = zip(*h)
    plt.plot(gens, best, label=f"{mode} best")
    plt.plot(gens, avg, "--", alpha=0.5, label=f"{mode} average")
plt.xlabel("Generation")
plt.ylabel("Fitness")
plt.legend()
plt.savefig("results/convergence.png", dpi=150)