"""Obtain the public author inference files and classification checkpoint by immutable revision."""
from pathlib import Path
import hashlib, io, json, shutil, tarfile, urllib.request
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"artifacts/retro_d06"
REPORT = ROOT/"reports/retro_d06"
CODE = "772c11ee2cf023325fc035c4297ea15eaa2722b6"
HF = "c467a0df1e3cf75abc14c729a56a429711990156"
WEIGHT = "7e29ba95006837583919952b98db563c2f7eaa07b7c8ac7e37e176d7f0f85c1a"
def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def get(url):
    return urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"retro-inference-research/1.0"}),timeout=90)
if __name__ == '__main__':
    hfmeta=json.load(get(f'https://huggingface.co/api/models/LAMDA-Tabular/Retro/revision/{HF}?blobs=true'))
    assert hfmeta['cardData']['license']=='cc-by-nc-sa-4.0'
    cls=next(s for s in hfmeta['siblings'] if s['rfilename']=='retro_cls.ckpt')
    assert cls['lfs']['sha256']==WEIGHT
    with get(f'https://codeload.github.com/LAMDA-Tabular/Retro/tar.gz/{CODE}') as f: archive=f.read()
    code=OUT/'author'; files={}
    with tarfile.open(fileobj=io.BytesIO(archive),mode='r:gz') as tar:
        for m in tar.getmembers():
            rel=Path(m.name).relative_to(f'Retro-{CODE}')
            if not m.isfile() or '..' in rel.parts or not (str(rel).startswith('src/retro/') or str(rel) in ('README.md','pyproject.toml','infer.py','LICENSE')):continue
            p=code/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(tar.extractfile(m).read())
            files[str(rel)]=sha(p)
    assert 'src/retro/_sklearn/classifier.py' in files
    p=OUT/'retro_cls.ckpt'
    if not p.exists():
        tmp=p.with_suffix('.part')
        with get(f'https://huggingface.co/LAMDA-Tabular/Retro/resolve/{HF}/retro_cls.ckpt') as src,tmp.open('wb') as dest:shutil.copyfileobj(src,dest,1024*1024)
        assert tmp.stat().st_size==cls['size'] and sha(tmp)==WEIGHT
        tmp.replace(p)
    assert sha(p)==WEIGHT
    source=dict(code=f'https://github.com/LAMDA-Tabular/Retro/tree/{CODE}',code_revision=CODE,source_archive_sha256=hashlib.sha256(archive).hexdigest(),files=files,
                hub=f'https://huggingface.co/LAMDA-Tabular/Retro/tree/{HF}',revision=HF,weights_license=hfmeta['cardData']['license'],size=p.stat().st_size,
                classifier_sha256=WEIGHT,old_cls_hashes=dict(tabswift='16e324177be2ab9e2bac15e5edf7867329e6595e134a5c4c9b6d79d3b657b363',
                lattice_tiny='bcc6c0a3b397111ad5b9f2bfa18666f4ca41affadf07757e5d5f1e4c3489d091',lattice_standard='f9a08e55e7b17a216ed11c22d2f684fc2d26a4abe0040c68862a1d52f6eb80fb'))
    assert WEIGHT not in source['old_cls_hashes'].values()
    (REPORT/'release.json').write_text(json.dumps(source,indent=2)+'\n')
    print(len(files),p.stat().st_size,WEIGHT,flush=True)
