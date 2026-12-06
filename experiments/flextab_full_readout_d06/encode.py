"""Extract target-independent row embeddings for bookings outside each fixed FlexTab context."""

import json
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/flextab_d06"))
from probe import OUT as RELEASE, FlexTabClassifier, load_manifest, np, pd, torch
from cached import apply_layer, blocks
from flextab.data.tokenizer import Tokenizer
from flextab.model.torch_model import FlexTab
from kaggle_workflow import sha256

OUT = ROOT / "artifacts/flextab_full_readout_d06"
REPORT = ROOT / "reports/flextab_full_readout_d06"
PIN = ROOT / "reports/flextab_d06/source.json"
BLOCK = 512


class Encoder(FlexTabClassifier):
    """Keep SAP's fit and tokenizer methods; load only the CPU weights used by forward_encoder."""

    def __init__(self):
        spec = json.loads(PIN.read_text())
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=RELEASE / "source", text=True
        ).strip()
        assert commit == spec["code"]["revision"]
        subprocess.run(
            ["git", "diff", "--quiet", "HEAD", "--", "flextab"], cwd=RELEASE / "source", check=True
        )
        weights = spec["weights"]["SAP/FlexTab"]
        weight = RELEASE / "hub/models--SAP--FlexTab/snapshots" / weights["revision"] / "flextab_v1_0_0.pt"
        assert sha256(weight) == weights["files"][weight.name]
        with torch.device("meta"):
            self.model = FlexTab()
        del self.model.in_context_decoder, self.model.heads
        keys = self.model.state_dict().keys()
        mapped = torch.load(weight, map_location="cpu", weights_only=True, mmap=True)
        selected = {k: mapped["module." + k].to(torch.float32) for k in keys}
        self.model.load_state_dict(selected, assign=True)
        self.model.eval()
        self.seed = 42
        self.device = torch.device("cpu")
        self.bagging = 1
        self.max_context_size = 2048
        self.is_drop_constant_columns = True
        self.tokenizer = Tokenizer(random_seed=self.seed, sentence_embedder_batch_size=32, is_valid=True)

    @torch.inference_mode()
    def represent(self, x, block=64):
        table = self.get_one_tokenized_data(x, 0)
        n = table["num_context_rows"]
        total = n + table["num_query_rows"]
        net = self.model
        width = net.config.hidden_size
        ncols = table["data"]["text_embeddings"].shape[2] - 1 + net.num_row_tokens
        hidden = torch.empty(1, total, ncols, width)
        for row in blocks(total, block):
            data = {k: v if k == "column_embeddings" else v[:, row] for k, v in table["data"].items()}
            features, _ = net.apply_embeddings(data, table["task_type"])
            hidden[:, row, : -net.num_row_tokens] = features
            hidden[:, row, -net.num_row_tokens :] = net.row_token
        del table
        outputs = []
        for layer, compress in zip(net.in_context_encoder, net.compression_layers, strict=True):
            apply_layer(layer, hidden, n, block, ncols - net.num_row_tokens)
            tokens = hidden[:, :, -net.num_row_tokens :]
            outputs.append(torch.stack([op(tokens[:, :, i]) for i, op in enumerate(compress)], dim=2))
        del hidden
        return net.up_proj(torch.stack(outputs).sum(0))[0, :, 0].numpy()


def close_archive(value, recorded):
    # The old full-precision computation was archived after FP16 rounding.
    np.testing.assert_allclose(value, recorded.astype(np.float32), rtol=8e-4, atol=6e-5)
    return float(np.max(np.abs(value - recorded.astype(np.float32))))


def main(tag):
    start = perf_counter()
    OUT.mkdir(exist_ok=True)
    directory = OUT / tag
    directory.mkdir(exist_ok=True)
    ordinary = ROOT / "artifacts/tabicl_cluster_context_d02" / f"{tag}_ordinary.npz"
    core = RELEASE / (tag + ".npz")
    source = ordinary if tag == "full" else core
    if tag == "full" and not core.exists():
        core = directory / "core.npz"
    archived = None
    if core.exists():
        with np.load(core) as z:
            s, q, archived = z["s"], z["q"], z["embedding"]
            rid, slabel, sid = z["ids"], z["labels"], z["support_ids"]
    if tag == "full":
        with np.load(ordinary) as z:
            if archived is not None:
                for key, value in (("support", s), ("ask", q), ("support_ids", sid), ("query_ids", rid)):
                    np.testing.assert_array_equal(z[key], value)
            s, q, sid, rid, slabel = (
                z["support"],
                z["ask"],
                z["support_ids"],
                z["query_ids"],
                z["support_labels"],
            )
    x, y, groups, ids = load_manifest()
    for col in x.select_dtypes(include="string"):
        x[col] = x[col].astype(object).where(x[col].notna(), np.nan)
    np.testing.assert_array_equal(ids[s], sid)
    np.testing.assert_array_equal(ids[q], rid)
    np.testing.assert_array_equal(y[s], slabel)
    fold = "fold4" if tag == "benchmark" else tag
    geometry = ROOT / "artifacts/tabicl_hierarchical_regions_d04" / f"{fold}_geometry.npz"
    with np.load(geometry) as z:
        t = z["train"]
        assert np.isin(q, z["q"]).all()
    assert np.isin(s, t).all() and not np.intersect1d(groups[t], groups[q]).size
    model = Encoder()
    model.fit(x.iloc[s], pd.Series(y[s], index=x.index[s], name="Transported"))
    if tag == "benchmark":
        pick = np.arange(0, len(q), 4)
        extra = np.sort(np.random.default_rng(61647).choice(np.setdiff1d(t, s), 32, replace=False))
        initial = model.represent(x.iloc[np.r_[q[pick], extra]])
        v = initial[: len(s) + len(pick)]
        extra_path = directory / "block0.npz"
        tmp = extra_path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, r=extra, ids=ids[extra], embedding=initial[-len(extra) :].astype(np.float16))
        tmp.replace(extra_path)
        support_error = close_archive(v[: len(s)], archived[: len(s)])
        query_error = close_archive(v[len(s) :], archived[len(s) + pick])
        order = np.random.default_rng(61644).permutation(len(s))
        model.fit(x.iloc[s[order]], pd.Series(y[s[order]], index=x.index[s[order]], name="Transported"))
        reversed_result = model.represent(x.iloc[q[pick[::-1]]])
        single = model.represent(x.iloc[q[pick[:1]]])
        np.testing.assert_allclose(reversed_result[len(s) :][::-1], v[len(s) :], rtol=2e-4, atol=2e-5)
        np.testing.assert_allclose(reversed_result[: len(s)], v[: len(s)][order], rtol=2e-4, atol=2e-5)
        np.testing.assert_allclose(single[-1], v[len(s)], rtol=2e-4, atol=2e-5)
        result = dict(
            rows=len(s),
            queries=len(pick),
            additional=len(extra),
            hashes={extra_path.name: sha256(extra_path)},
            support_max_archive_difference=support_error,
            query_max_archive_difference=query_error,
            support_and_query_reorder_max_difference=float(
                abs(reversed_result[len(s) :][::-1] - v[len(s) :]).max()
            ),
            singleton_max_difference=float(abs(single[-1] - v[len(s)]).max()),
        )
    else:
        additional = np.setdiff1d(t, s)
        signature = dict(
            source=sha256(source),
            geometry=sha256(geometry),
            protocol=sha256(REPORT / "protocol.json"),
            encoder=sha256(Path(__file__)),
            inputs=sha256(PIN),
        )
        expected, pending, hashes = [], [], {}
        for i, group in enumerate(blocks(len(additional), BLOCK)):
            rows = additional[group]
            path = directory / f"block{i}.npz"
            expected.append(rows)
            if path.is_file():
                with np.load(path) as z:
                    for key, value in (("r", rows), ("ids", ids[rows]), *signature.items()):
                        np.testing.assert_array_equal(z[key], value)
                    assert z["embedding"].shape == (len(rows), 768)
                hashes[path.name] = sha256(path)
            else:
                pending.append((path, rows))
        assert np.array_equal(np.concatenate(expected), additional)
        result = dict(rows=len(s), additional=len(additional), held=len(q), block_size=BLOCK, hashes=hashes)
        if pending or archived is None:
            check = np.unique(np.linspace(0, len(q) - 1, 8, dtype=int))
            landmarks = q if archived is None else q[check]
            ask = np.concatenate([landmarks, *[r for _, r in pending]])
            encoded = model.represent(x.iloc[ask])
            assert np.isfinite(encoded).all()
            cursor = len(s) + len(landmarks)
            if archived is None:
                verification = model.represent(x.iloc[q[check]])
                np.testing.assert_allclose(verification[: len(s)], encoded[: len(s)], rtol=2e-4, atol=2e-5)
                np.testing.assert_allclose(
                    verification[len(s) :], encoded[len(s) + check], rtol=2e-4, atol=2e-5
                )
                result["query_max_forward_difference"] = float(
                    np.max(abs(verification[len(s) :] - encoded[len(s) + check]))
                )
                tmp = core.with_suffix(".tmp.npz")
                np.savez_compressed(
                    tmp,
                    s=s,
                    q=q,
                    ids=rid,
                    support_ids=sid,
                    labels=slabel,
                    embedding=encoded[:cursor].astype(np.float16),
                    **signature,
                )
                tmp.replace(core)
            else:
                result["support_max_archive_difference"] = close_archive(
                    encoded[: len(s)], archived[: len(s)]
                )
                result["query_max_archive_difference"] = close_archive(
                    encoded[len(s) : cursor], archived[len(s) + check]
                )
            for path, r in pending:
                chunk = encoded[cursor : cursor + len(r)].astype(np.float16)
                tmp = path.with_suffix(".tmp.npz")
                np.savez_compressed(tmp, r=r, ids=ids[r], embedding=chunk, **signature)
                tmp.replace(path)
                hashes[path.name] = sha256(path)
                cursor += len(r)
            assert cursor == len(encoded)
        elif (REPORT / f"{tag}_encoder.json").is_file():
            existing = json.loads((REPORT / f"{tag}_encoder.json").read_text())
            assert existing["hashes"] == hashes
            return
    result["core_sha256"] = sha256(core)
    result.update(
        seconds=perf_counter() - start,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
    )
    (REPORT / f"{tag}_encoder.json").write_text(json.dumps(result, indent=2) + "\n")
    print(tag, {k: v for k, v in result.items() if k != "hashes"}, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    main(sys.argv[1])
