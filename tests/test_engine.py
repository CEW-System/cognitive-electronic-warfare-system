import numpy as np
from decision_engine import Engine


def test_engine_process_smoke():
    # uses ckpt produced by smoke run in repo root; test assumes run from repo.
    eng = Engine(ckpt='ckpt')
    rng = np.random.default_rng(0)
    iq = (rng.normal(size=1024) + 1j*rng.normal(size=1024)).astype(np.complex64)
    r = eng.process(iq)
    for k in ['ts','kind','cls','conf','p_unknown','threat','action','class_probs','latency_ms','hop_rate','next_channel']:
        assert k in r
    assert 0 <= r['p_unknown'] <= 1
    assert r['threat'] in (0,1,2)
    assert r['action'] in ('IGNORE','MONITOR','ALERT','COUNTER')
    # class_probs contains known-class probs only; total + p_unknown ~= 1
    s = sum(r['class_probs'].values()) + r['p_unknown']
    assert abs(s - 1.0) < 0.05
