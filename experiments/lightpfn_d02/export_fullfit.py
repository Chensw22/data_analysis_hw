"""Export official 8,693-row Causilo fit and preserve the separate split-trained predictions."""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from run import ROOT, load_manifest, model_factory


def digest(path):
    with path.open("rb") as infile:
        return hashlib.file_digest(infile, "sha256").hexdigest()


def run():
    model = model_factory("causilo_full")()
    features, y, groups, ids = load_manifest()
    n = len(y)
    data = ROOT / "data/official"
    np.testing.assert_array_equal(ids[n:], pd.read_csv(data / "sample_submission.csv").PassengerId)
    assert (n, len(ids)-n) == (8693, 4277)
    assert not np.intersect1d(groups[:n], groups[n:]).size
    destination = ROOT / "artifacts/causilo_fullfit_d02"
    destination.mkdir(exist_ok=True)
    reportdir = ROOT / "reports/causilo_fullfit_d02"
    reportdir.mkdir(exist_ok=True)
    frames = []
    scores = {}
    cache = ROOT / "artifacts/causilo_full_d02/aligned.npz"
    with np.load(cache) as validation:
        np.testing.assert_array_equal(ids, validation["ids"])
        scores["reserved_order_cv"] = validation["causilo_full"][n:]
    torch.set_num_threads(3)
    start = time.monotonic()
    model.fit(features.iloc[:n], y)
    scores["full_fit"] = model.predict_proba(features.iloc[n:])[:, 1]
    for name, p in scores.items():
        assert p.shape == (4277,) and np.isfinite(p).all() and np.all((p>=0)&(p<=1))
        path = destination / f"{name}_probabilities.csv"
        pd.DataFrame({"PassengerId":ids[n:], "probability":p}).to_csv(path,index=False)
        frames.append(path)
    submission = destination / "full_fit_submission.csv"
    pd.DataFrame({"PassengerId":ids[n:], "Transported":scores["full_fit"]>.5}).to_csv(submission,index=False)
    readback = pd.read_csv(submission)
    assert readback.columns.tolist() == ["PassengerId","Transported"] and readback.PassengerId.is_unique
    np.testing.assert_array_equal(readback.PassengerId, ids[n:])
    np.testing.assert_array_equal(readback.Transported, scores["full_fit"]>.5)
    files = [data/"train.csv",data/"test.csv",data/"sample_submission.csv",ROOT/"artifacts/causilo_d02/model.safetensors",
             ROOT/"artifacts/causilo_d02/config.json",cache,*frames,submission,Path(__file__),Path(__file__).with_name("run.py")]
    result = {"model":"Causilo 1.5 classifier","package":"causilo==1.5.1","weights_revision":"4ca2275bae85014a19422e8c18fcf8f24c5c14e1",
              "mode":"default","members":4,"seed":441,"train_rows":n,"train_orders":int(len(set(groups[:n]))),
              "test_rows":len(ids)-n,"test_orders":int(len(set(groups[n:]))),"feature_names":list(features),
              "test_class_differences_vs_split_trained":int(np.sum((scores["full_fit"]>.5)!=(scores["reserved_order_cv"]>.5))),
              "fit_and_export_seconds":time.monotonic()-start,"files_sha256":{str(p.relative_to(ROOT)):digest(p) for p in files}}
    (reportdir/"manifest.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result),flush=True)


if __name__ == "__main__":
    run()
