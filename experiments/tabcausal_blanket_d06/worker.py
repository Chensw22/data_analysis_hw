"""Isolated native PyTorch inference on prepared training-only panels."""

from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
import torch

ART = Path(__file__).resolve().parents[2] / "artifacts/tabcausal_blanket_d06"
sys.path.insert(0, str(ART / "source"))
from tabcausal import TabCausalPredictor


if __name__ == "__main__":
    torch.set_num_threads(1)
    folder = Path(sys.argv[1])
    model = TabCausalPredictor(ART / "tabcausal-v3.pt", device="cpu", use_amp=False, strict=True)
    assert model.load_report == {"missing": [], "unexpected": []}
    graphs = []
    for i, panel in enumerate(np.load(folder / "input.npy")):
        # The native pairwise module explicitly draws jitter to break rank ties,
        # even in eval mode. Share that draw across the real and control graphs.
        probabilities = []
        for x in panel:
            torch.manual_seed(67191 + i)
            probabilities.append(model.predict_proba(x)[0])
        graph = np.stack(probabilities)
        if i == 0:
            x = panel[0]
            col = np.random.default_rng(8231).permutation(x.shape[1])
            reverse = np.argsort(col)
            torch.manual_seed(67191)
            np.testing.assert_array_equal(graph[0], model.predict_proba(x)[0])
            native_draw = torch.randn_like
            def permuted_jitter(tensor):
                return native_draw(tensor.contiguous())[:, :, col]
            torch.manual_seed(67191)
            with patch.object(torch, "randn_like", permuted_jitter):
                again = model.predict_proba(x[:, col, :])[0][np.ix_(reverse, reverse)]
            assert np.isfinite(again).all() and ((again >= 0) & (again <= 1)).all()
            np.save(folder / "permuted.npy", again)
        graphs.append(graph)
    np.save(folder / "output.npy", graphs)
