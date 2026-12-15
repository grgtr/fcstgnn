"""Audit all completed jobs without training or updating any model."""
import settings
import json
from pathlib import Path
import argparse
import numpy as np
from settings import ORDER,CONFIG
from preprocess import split,CACHE

def load(path): return json.loads(path.read_text())
def check(path):
    d=path.parent
    result=load(path)
    name,seed=result["name"],result["seed"]
    assert d==Path("runs")/name/str(seed)
    cfg=load(d/"config.json")
    assert cfg["params"]==CONFIG[name]
    assert cfg["data"]==load(CACHE/f"{name}.json")
    assert (d/"last.pt").stat().st_size>0
    with np.load(d/"indices.npz") as idx:
        for key,expected in zip(("train","validation","test"),split(name,cfg["data"]["lengths"],seed)):
            np.testing.assert_array_equal(idx[key],expected)
        test=idx["test"]
    hist=load(d/"epochs.json")
    assert [r["epoch"] for r in hist]==list(range(1,42))
    rul=name.startswith("FD")
    val=np.array([r["validation"] for r in hist])*(1 if rul else -1)
    assert np.isfinite(val).all() and np.isfinite([r["loss"] for r in hist]).all()
    improved=np.flatnonzero(val<np.minimum.accumulate(np.r_[np.inf,val[:-1]]))
    assert improved.tolist()==[i for i,h in enumerate(hist) if "test" in h]
    assert result["validation_only"]["epoch"]==val.argmin()+1
    best=min(improved,key=lambda i:hist[i]["test"]["rmse"]) if rul else val.argmin()
    assert result["github"]["epoch"]==best+1
    with np.load(CACHE/f"{name}.npz") as f: target=f["y"][test].flatten()*(125 if rul else 1)
    for i in improved:
        assert (d/f"epoch-{i+1}.pt").stat().st_size>0
        with np.load(d/f"epoch-{i+1}.npz") as entry:
            np.testing.assert_array_equal(entry["y"],target)
            assert np.isfinite(entry["p"]).all()
    return len(improved)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--full",action="store_true")
    args=p.parse_args()
    state=load(Path("runs/queue.json"))
    seen=set()
    count=0
    for path in sorted(Path("runs").glob("*/*/result.json")):
        count+=check(path)
        key=str(path.parent.relative_to("runs"))
        assert state["jobs"][key]["status"]=="done"
        seen.add(key)
    if args.full:
        assert seen=={f"{n}/{i}" for i in range(10) for n in ORDER}
        assert state["phase"]=="done" and state["used"]<=state["budget"]
    print(f"Verified {len(seen)} runs, {41*len(seen)} epochs, {count} improving checkpoints")
