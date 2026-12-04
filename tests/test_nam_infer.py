"""nam_infer.process() works in chunks; the result must equal one full-length pass."""
import numpy as np
import torch

import nam_infer
from param_train import ParametricA2, RECEPTIVE_FIELD_SAMPLES


def test_chunked_output_matches_a_single_pass(monkeypatch):
    assert nam_infer.CONTEXT >= RECEPTIVE_FIELD_SAMPLES + 64
    torch.manual_seed(0)
    model = ParametricA2(4, 2).eval()
    audio = np.random.default_rng(0).uniform(-0.5, 0.5, 40000).astype(np.float32)
    monkeypatch.setattr(nam_infer, "CHUNK", 9000)
    chunked = nam_infer.process(model, audio, [0.3, 0.7], torch.device("cpu"))
    with torch.no_grad():
        full = model(torch.from_numpy(audio).reshape(1, 1, -1),
                     torch.tensor([[0.3, 0.7]])).reshape(-1).numpy()
    np.testing.assert_allclose(chunked, full, rtol=0, atol=1e-5)
