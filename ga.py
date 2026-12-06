import csv, time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
SIZE = 100
small = Image.open("target.png").convert("RGB").resize((SIZE,SIZE))
target = np.array(small,dtype=np.int32)
print(target.shape,target[50,50])
