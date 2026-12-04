"""Built with PriorLabs-TabPFN. Estimate its retrieval increment on the six fixed TabICL regions."""
import json
import os
from pathlib import Path
import resource
import sys

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TABPFN_NO_BROWSER"] = "1"
os.environ["TABPFN_MODEL_VERSION"] = "v2"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import numpy as np
import torch
from tabpfn import TabPFNClassifier
from tabpfn.constants import ModelVersion
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.tabicl_v11_context_d04.run import evaluate
from kaggle_workflow import sha256
from scored_context_incumbent import ART

OUT = ART/"tabpfn_v2_matched_regions_d04"
REPORT = ROOT/"reports"/OUT.name
WEIGHT = ART/"pretrained/tabpfn-v2-classifier-v2_default.ckpt"
METADATA = ROOT/"reports/tabpfn_checkpoint.json"


def native(path, x, y, ids, support, query):
    digest = json.loads(METADATA.read_text())["sha256"]
    if not path.exists():
        probabilities = np.empty(len(query))
        if len(query):
            categorical = [x.columns.get_loc(c) for c in ("HomePlanet","Destination","Deck","Side","CryoSleep","VIP")]
            model = TabPFNClassifier.create_default_for_version(
                ModelVersion.V2, model_path=WEIGHT, n_estimators=4, device="mps",
                random_state=441, n_preprocessing_jobs=1, categorical_features_indices=categorical)
            model.fit(x.iloc[support],y[support])
            np.testing.assert_array_equal(model.classes_,[0,1])
            for i in range(0,len(query),256):
                rows = query[i:i+256]
                probabilities[i:i+len(rows)] = model.predict_proba(x.iloc[rows])[:,1]
            del model
            torch.mps.empty_cache()
        assert np.isfinite(probabilities).all() and ((probabilities>=0)&(probabilities<=1)).all()
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, ids=ids[query], q=query, support=ids[support], labels=y[support],
                            p=probabilities, checkpoint=digest, device="mps", members=4,
                            peak_cpu_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)
        tmp.replace(path)
    with np.load(path) as z:
        for key,value in (("ids",ids[query]),("q",query),("support",ids[support]),("labels",y[support])):
            np.testing.assert_array_equal(z[key],value)
        assert z["checkpoint"].item()==digest
        return z["p"]


if __name__=="__main__":
    for folder in (REPORT, OUT):
        folder.mkdir(exist_ok=True)
    assert sha256(WEIGHT)==json.loads(METADATA.read_text())["sha256"]
    torch.mps.set_per_process_memory_fraction(.5)
    with threadpool_limits(1):
        evaluate(native, OUT, REPORT,
                 "Built with PriorLabs-TabPFN, original local v2 default checkpoint. Fixed four members, seed 441 and the identical 15 fields for the ordinary and six native-representation supports. Average its within-family regional-minus-ordinary log odds with the corresponding TabICLv2 contrast at equal weights, keeping the original half coefficient.",
                 "rank_first_paired_tabpfnv2_retrieval", "TabPFN v2")
