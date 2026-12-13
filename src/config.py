import numpy as np

SIZE = 100             # image width and height
N_TRI = 50             # triangles per chromosome
SEED = 42

POP = 50               # population size
GENS = 1500            # number of generations
K = 5                  # tournament size (3 or 5)
ELITE = 2              # best individuals copied unchanged

P_MUT = 0.05           # mutation probability for each triangle
P_SWAP = 0.05          # layer swap probability for each child (our choice)
COORD_STD = 10
COLOR_STD = 25

# gene = x1, y1, x2, y2, x3, y3, R, G, B, A
LOW = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 20])
HIGH = np.array([SIZE] * 6 + [255, 255, 255, 150])
