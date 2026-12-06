"""Recover the author's inference weights by HTTP range, omitting optimizer state."""
from collections import OrderedDict
import hashlib
import io
import json
from pathlib import Path
import pickle
import zipfile

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/iced_density_d06"
REPORT = ROOT / "reports/iced_density_d06"
ENCODER = ROOT / "artifacts/pretrained/tabicl-classifier-v2-20260212.ckpt"
REV = "8580c8bfe2fad7d80c0295c613cd69d2473f6a0e"
URL = "https://drive.usercontent.google.com/download?id=1iD28qjrxoxgEIA5HHtn197zJ-GnBjpjm&export=download&authuser=0&confirm=t"
SIZE = 433181969
MODULES = ("src/configs.py", "src/model/encoders.py", "src/model/iced.py", "src/model/icl_encoder.py",
           "src/model/layer.py", "src/model/model_utils.py", "legal/LICENSE.txt", "legal/NOTICE.txt")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Metadata(pickle.Unpickler):
    def find_class(self, module, name):
        return {("collections","OrderedDict"): OrderedDict, ("torch","FloatStorage"): "float32",
                ("torch._utils","_rebuild_tensor_v2"): lambda store,offset,shape,stride,*_: (store,offset,shape,stride)}[module,name]

    def persistent_load(self, item):
        return item


def records(z):
    prefix = z.namelist()[0].split("/")[0]
    return Metadata(io.BytesIO(z.read(prefix+"/data.pkl"))).load(), lambda t: z.getinfo(prefix+"/data/"+t[0][2])


def fetch_part(session, remote, start, end):
    tag = f"bytes {start}-{end}/{SIZE}"
    with session.get(URL+"&section="+str(start), headers={"Range":f"bytes={start}-{end}", "Accept-Encoding":"identity"},
                     timeout=(12,60),stream=True) as r:
        r.raise_for_status()
        assert r.status_code == 206 and r.headers["Content-Range"] == tag, tag
        remote.seek(start)
        for buf in r.iter_content(512*1024):
            remote.write(buf)
        assert remote.tell() == end+1


def main():
    OUT.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    session = requests.Session()
    wheel_hash = "cb4405cc93335c688bc9bcb703c7944032fcf542b43ebb66820f1a5acb5651b1"
    index = session.get("https://pypi.org/pypi/tabicl/2.1.1/json", timeout=20).json()
    wheel = next(f for f in index["urls"] if f["digests"]["sha256"] == wheel_hash)
    download = session.get(wheel["url"], timeout=30)
    download.raise_for_status()
    assert hashlib.sha256(download.content).hexdigest() == wheel_hash
    with zipfile.ZipFile(io.BytesIO(download.content)) as library:
        for name in library.namelist():
            if name.startswith("tabicl/"):
                library.extract(name, OUT/"packages")
    source = OUT/"upstream"
    included = {}
    for member in MODULES:
        p = source/member
        p.parent.mkdir(parents=True, exist_ok=True)
        r = session.get(f"https://raw.githubusercontent.com/gmum/iced/{REV}/{member}", timeout=30)
        r.raise_for_status()
        p.write_bytes(r.content)
        included[member] = digest(p)
    official = source/"checkpoints/tabicl/tabicl-classifier-v2-20260212.ckpt"
    official.parent.mkdir(parents=True,exist_ok=True)
    if not official.exists():
        official.symlink_to(ENCODER)
    sparse = OUT/"release.sparse"
    with sparse.open("wb") as f:
        f.truncate(SIZE)
        fetch_part(session,f,0,524287)
        fetch_part(session,f,SIZE-131072,SIZE-1)
    with zipfile.ZipFile(sparse) as release, zipfile.ZipFile(ENCODER) as encoder:
        data, entry = records(release)
        base, original = records(encoder)
        state, remaining = data["model"], {}
        shared = []
        for name,tensor in state.items():
            if name.startswith("icl_encoder.model."):
                other = base["state_dict"][name.removeprefix("icl_encoder.model.")]
                a, b = entry(tensor), original(other)
                if (a.CRC, a.file_size, tensor[1:]) == (b.CRC, b.file_size, other[1:]):
                    assert a.CRC and len(encoder.read(b)) == b.file_size
                    shared.append(name)
                    continue
            remaining[name] = tensor
        ranges = []
        for info in sorted((entry(t) for t in remaining.values()),key=lambda item:item.header_offset):
            start, end = info.header_offset, info.header_offset + info.file_size + 255
            if ranges and start < ranges[-1][1] + 65536:
                ranges[-1][1] = max(ranges[-1][1],end)
            else:
                ranges.append([start,end])
        assert sum(b-a+1 for a,b in ranges) < 111_000_000
        with sparse.open("r+b") as remote:
            for a,b in ranges:
                print("fetching inference bytes", a, b,flush=True)
                for offset in range(a,b+1,8*1024*1024):
                    fetch_part(session,remote,offset,min(b,offset+8*1024*1024-1))
        compact = OUT/"inference_delta.npz"
        with zipfile.ZipFile(compact,"w",allowZip64=True) as dest:
            for name,t in remaining.items():
                blob = release.read(entry(t))  # Python verifies the released CRC.
                store, offset, shape, stride = t
                a = np.frombuffer(blob,dtype="<f4")
                assert offset == 0 and a.size == np.prod(shape) and store[1] == "float32"
                array = np.ndarray(shape, "<f4", a, strides=tuple(4*s for s in stride))
                with dest.open(name+".npy","w") as out:
                    np.lib.format.write_array(out,array)
        summary = dict(commit=REV, sources=included, tabicl_wheel_sha256=wheel_hash,
                       release_bytes=SIZE, downloaded_ranges=ranges,
                       bytes_in_requested_ranges=sum(b-a+1 for a,b in ranges)+655360, official_url=URL,
                       encoder_sha256=digest(ENCODER), inference_delta_sha256=digest(compact),
                       keys_in_author_state=len(state), identical_encoder_keys=shared,
                       recovered_changed_encoder_keys=sum(n.startswith("icl_encoder.model.") for n in remaining),
                       recovered_other_keys=sum(not n.startswith("icl_encoder.model.") for n in remaining),
                       data_policy="All model keys covered by matching published ZIP tensor shape, stride, dtype, byte size and CRC or reading the original bytes with CRC verification. Optimizer and scheduler omitted.")
        (REPORT/"release.json").write_text(json.dumps(summary,indent=2)+"\n")
    sparse.unlink()
    print(len(shared),len(remaining),digest(compact),flush=True)


if __name__ == "__main__":
    main()
