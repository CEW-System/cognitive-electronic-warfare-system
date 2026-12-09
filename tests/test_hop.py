import numpy as np
from hop_transformer import gen, N_CH, L


def test_hop_gen_valid():
    X = gen(100, np.random.default_rng(0))
    assert X.shape == (100, L+1)
    assert X.min() >= 0 and X.max() < N_CH
