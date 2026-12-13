import numpy as np

from rendering import render


def fitness(chromosome, target):
    generated = np.array(render(chromosome), dtype=np.int32)
    return -int(np.sum((target - generated) ** 2))
