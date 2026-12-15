import settings
from settings import CONFIG, ORDER
from download import reserve
import argparse, random, json, hashlib
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split

RAW=Path("data/raw")
CACHE=Path("data/processed")
CHANNELS=["C3_A2","C4_A1","F3_A2","F4_A1","O1_A2","O2_A1","LOC_A2","ROC_A1","X1","X2"]

def rul(name):
    from data_loader_RUL import CMPDataIter
    # The upstream iterator keeps the original unshuffled windows too.
    it=CMPDataIter(str(RAW),name,125,CONFIG[name]["window_sample"],1)
    x=np.concatenate([np.asarray(it.train_x),np.asarray(it.test_x)])
    y=np.concatenate([np.asarray(it.train_y),np.asarray(it.test_y)]).astype("float32")
    expected=np.minimum(np.loadtxt(RAW/"CMAPSSData"/f"RUL_{name}.txt"),125)
    np.testing.assert_allclose(y[len(it.train_x):,0]*125,expected,atol=1e-5)
    assert y.min()>=0 and y.max()<=1
    return x.transpose(0,2,1),y,[len(it.train_x),len(it.test_x)]

def har():
    xs,ys=[],[]
    for role in ("train","test"):
        folder=RAW/"UCI HAR Dataset"/role
        cols=[np.loadtxt(folder/"Inertial Signals"/f"{signal}_{axis}_{role}.txt")
              for signal in ["body_acc","body_gyro","total_acc"] for axis in "xyz"]
        xs.append(np.stack(cols,1).astype("float32"))
        ys.append(np.loadtxt(folder/f"y_{role}.txt",dtype="int64")-1)
    return np.concatenate(xs),np.concatenate(ys),list(map(len,xs))

def isruc():
    from scipy.io import loadmat
    from scipy.signal import resample
    folder=RAW/"ISRUC"
    xs,ys=[],[]
    for i in range(1,11):
        y=np.loadtxt(folder/f"{i}_1.txt",dtype="int64")[:-30]
        y[y==5]=4
        mat=loadmat(folder/f"subject{i}.mat",variable_names=CHANNELS)
        x=np.empty((len(y),10,300),dtype="float32")
        for j,key in enumerate(CHANNELS):
            x[:,j]=resample(mat[key],3000,axis=-1)[:,::10]
        print("ISRUC",i,x.shape,np.bincount(y))
        xs.append(x)
        ys.append(y)
        del mat
    return np.concatenate(xs),np.concatenate(ys),list(map(len,xs))

def split(name,lengths,seed):
    if name.startswith("FD"):
        n,t=lengths
        ind=list(range(n))
        random.Random(seed).shuffle(ind)
        a,b,c=ind[n//5:],ind[:n//5],np.arange(n,n+t)
    elif name=="HAR":
        n,t=lengths
        a,b=train_test_split(np.arange(n),test_size=.2,random_state=42)
        c=np.arange(n,n+t)
    else:
        import data_loader_ISRUC as ssc
        np.random.seed(seed)
        groups=np.split(np.arange(sum(lengths)),np.cumsum(lengths)[:-1])
        a,_,b,_,c,_=ssc.data_preparation(groups,groups)
    result=tuple(np.asarray(g,dtype=np.int64) for g in (a,b,c))
    np.testing.assert_array_equal(np.sort(np.concatenate(result)),np.arange(sum(lengths)))
    return result

def prepare(name):
    reserve()
    CACHE.mkdir(exist_ok=True,parents=True)
    x,y,lengths={"HAR":har,"ISRUC":isruc}.get(name,lambda:rul(name))()
    cfg=CONFIG[name]
    assert x.shape==(len(y),cfg["num_sensor"],cfg["window_sample"])
    assert np.isfinite(x).all() and np.isfinite(y).all()
    ids=split(name,lengths,0)
    if cfg["n_class"]>1:
        assert list(map(len,ids))==([5881,1471,2947] if name=="HAR" else [5149,1712,1728])
        for ind in ids: assert np.array_equal(np.unique(y[ind]),np.arange(cfg["n_class"]))
    tmp=CACHE/(name+".tmp.npz")
    np.savez(tmp,x=x,y=y,lengths=lengths)
    with tmp.open("rb") as f: digest=hashlib.file_digest(f,"sha256").hexdigest()
    info=dict(shape=x.shape,split=list(map(len,ids)),lengths=lengths,sha256=digest)
    print(name,info,flush=True)
    tmp.replace(CACHE/f"{name}.npz")
    (CACHE/f"{name}.json").write_text(json.dumps(info,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("datasets",nargs="*")
    failures=[]
    for name in p.parse_args().datasets or ORDER:
        try: prepare(name)
        except Exception:
            import traceback
            traceback.print_exc()
            failures.append(name)
    if failures: raise SystemExit(f"Failed {failures}")
