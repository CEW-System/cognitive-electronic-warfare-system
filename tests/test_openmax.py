import numpy as np
from openmax import OpenMax, SNRConditionedOpenMax


def test_openmax_probs_sum_to_one():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(200, 6)).astype(np.float32)
    y = rng.integers(0, 6, size=200)
    om = OpenMax(tail=10, alpha=3).fit(logits, y)
    probs = om.predict(rng.normal(size=(30, 6)).astype(np.float32))
    assert probs.shape == (30, 7)
    assert np.allclose(probs.sum(1), 1.0, atol=1e-5)
    assert (probs >= 0).all()


def test_snr_conditioned_openmax():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(300, 6)).astype(np.float32)
    y = rng.integers(0, 6, size=300)
    snr = rng.choice([-10, 0, 10, 20], size=300)
    om = SNRConditionedOpenMax(bins=[(-20,-1),(0,9),(10,30)], tail=10, alpha=3).fit(logits, y, snr)
    test_logits = rng.normal(size=(20,6)).astype(np.float32)
    test_snr = np.array([ -10,0,10,20]*5)
    probs = om.predict(test_logits, test_snr)
    assert probs.shape == (20,7)
    assert np.allclose(probs.sum(1), 1.0, atol=1e-5)
