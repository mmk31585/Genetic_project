import csv, time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw

SIZE = 100

N_TRI = 50  # number of triangles
SEED = 42 
LOW  = np.array([0, 0, 0, 0, 0, 0,   0,   0,   0,  20])
HIGH = np.array([100]*6 + [255, 255, 255, 150])

# small = Image.open("target.png").convert("RGB").resize((SIZE,SIZE))

raw = Image.open("target.png")
small = raw.convert("RGB").resize((SIZE, SIZE), Image.LANCZOS)
target = np.array(small,dtype=np.int32)

print(target.shape,target[50,50])

img = Image.new("RGBA", (SIZE, SIZE), (255, 255, 255, 255))
draw = ImageDraw.Draw(img, "RGBA")
draw.polygon([10, 10, 80, 20, 40, 80], fill=(255,0,0,128))
draw.polygon([20, 20, 90, 30, 50, 90], fill=(0,255,0,128))

bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
img = Image.alpha_composite(bg, img).convert("RGB")

img.resize((400,400)).show()