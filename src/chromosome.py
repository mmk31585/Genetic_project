from config import N_TRI, LOW, HIGH


def random_chromosome(rng):
    return rng.integers(LOW, HIGH + 1, size=(N_TRI, 10))


def initial_population(size, rng):
    return [random_chromosome(rng) for _ in range(size)]
