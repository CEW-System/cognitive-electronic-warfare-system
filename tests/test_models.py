import numpy as np
import torch
from common import ResNet1D
from hop_transformer import HopTransformer, N_CH, L
from threat_lstm import ThreatLSTM, D, T


def test_resnet_shape():
    m = ResNet1D(k=20)
    x = torch.randn(4, 2, 1024)
    y = m(x)
    assert y.shape == (4, 20)


def test_hop_shape():
    m = HopTransformer()
    x = torch.randint(0, N_CH, (3, L))
    y = m(x)
    assert y.shape == (3, L, N_CH)


def test_threat_shape():
    m = ThreatLSTM()
    x = torch.randn(5, T, D)
    y = m(x)
    assert y.shape == (5, 3)
