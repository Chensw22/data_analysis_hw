"""Recover the three individual predictions behind the archived teacher means."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch
import numpy as np
from experiments.lookahead_boost_d05.teacher import members
from kaggle_workflow import sha256


if __name__ == "__main__":
    torch.set_num_threads(1)
    for tag in sys.argv[1:]:
        path = ROOT / "artifacts/hypothetical_difficulty_d05" / f"{tag}_teachers.npz"
        if path.exists():
            continue
        q, ids, source, p = members(tag)
        meanfile = ROOT / "artifacts/lookahead_boost_d05" / f"{tag}_held_teacher.npz"
        if meanfile.exists():
            with np.load(meanfile) as z:
                np.testing.assert_array_equal(z["ids"], ids)
                np.testing.assert_array_equal(z["p"], p.mean(0))
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, q=q, ids=ids, p=p, source=sha256(source))
        tmp.replace(path)
        print(tag, flush=True)
