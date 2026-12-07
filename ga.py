import csv, time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw

SIZE = 100

N_TRI = 50  # number of triangles
SEED = 42
LOW  = np.array([0, 0, 0, 0, 0, 0,   0,   0,   0,  20])
HIGH = np.array([100]*6 + [255, 255, 255, 150])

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
print(fitness(random_chromosome(np.random.default_rng(SEED)),target[50,50]))