"""One sequential training job using the published PyTorch classes."""
import settings
from settings import CONFIG, ORDER
from preprocess import CACHE, split
from download import reserve
import argparse, json, math, os, random, time, shutil
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
import psutil
from sklearn.metrics import f1_score
import Model

def make_model(name):
    c=SimpleNamespace(**CONFIG[name])
    factory={"HAR":Model.FC_STGNN_HAR,"ISRUC":Model.FC_STGNN_SSC}.get(name,Model.FC_STGNN_RUL)
    args=[c.patch_size,c.conv_out,c.lstmhidden_dim,c.lstmout_dim,c.conv_kernel,
          c.hidden_dim,c.time_denpen_len,c.num_sensor,c.num_windows,c.moving_window,
          c.stride,c.decay,c.pool_choice,c.n_class]
    if name=="ISRUC": args.append(c.dropout)
    return factory(*args).cuda()

def datasets(name,seed):
    cfg=CONFIG[name]
    with np.load(CACHE/f"{name}.npz") as f:
        x,y,lengths=f["x"],f["y"],f["lengths"].tolist()
    indices=split(name,lengths,seed)
    x=torch.from_numpy(x).reshape(len(x),cfg["num_sensor"],cfg["time_denpen_len"],cfg["patch_size"]).transpose(1,2)
    y=torch.from_numpy(y)
    sets=[]
    for j,idx in enumerate(indices):
        a,b=x[idx],y[idx]
        if name.startswith("FD"):
            # Original RUL trainer uses a fixed order and a single test batch.
            a,b=a.cuda(),b.cuda()
            sz=len(idx) if j==2 else cfg["batch_size"]
            sets.append(list(zip(a.split(sz),b.split(sz))))
        else:
            sets.append(DataLoader(TensorDataset(a,b),batch_size=cfg["batch_size"],shuffle=j==0,num_workers=0))
    return sets,indices

def metrics(y,p,rul):
    if rul:
        d=p.astype(np.float64)-y.astype(np.float64)
        return dict(rmse=float(np.sqrt((d*d).mean())),score=float(np.expm1(np.where(d<0,-d/13,d/10)).sum()))
    return dict(accuracy=float(100*np.mean(p==y)),macro_f1=float(100*f1_score(y,p,average="macro")))

@torch.no_grad()
def evaluate(model,loader,rul):
    model.eval()
    ys,ps=[],[]
    loss=0.
    for x,y in loader:
        z=model(x.cuda())
        if rul:
            loss+=torch.nn.functional.mse_loss(z,y).item()
            z=z.flatten()*125
            y=y.flatten()*125
        else:
            z=z.argmax(-1)
        ys.append(y.cpu())
        ps.append(z.cpu())
    y,p=torch.cat(ys).numpy(),torch.cat(ps).numpy()
    return (loss if rul else float(100*np.mean(p==y))),y,p

def atomic(path,content):
    tmp=path.with_suffix(path.suffix+".tmp")
    if path.suffix==".pt": torch.save(content,tmp)
    else: tmp.write_text(json.dumps(content,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)

def run(name,seed,out,deadline=None,stop_epoch=None):
    if (out/"result.json").exists(): return 0
    start=time.monotonic()
    out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.reset_peak_memory_stats()
    cfg=CONFIG[name]
    rul=name.startswith("FD")
    (train,val,test),ids=datasets(name,seed)
    net=make_model(name)
    opt=torch.optim.Adam(net.parameters(),lr=cfg["lr"])
    lossfn=torch.nn.MSELoss() if rul else torch.nn.CrossEntropyLoss()
    config=dict(dataset=name,seed=seed,params=cfg,torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),
                trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
                data=json.loads((CACHE/f"{name}.json").read_text()))
    last=out/"last.pt"
    history=[]
    best_val, best_test=None,None
    elapsed=0.
    if last.exists():
        # Locally produced checkpoint only, including Python and NumPy RNG states.
        state=torch.load(last,map_location="cpu",weights_only=False)
        assert state["config"]==config
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        history=state["history"]
        best_val,best_test=state["val"],state["test"]
        random.setstate(state["py"])
        np.random.set_state(state["np"])
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["gpu"])
        elapsed=history[-1]["elapsed"]
    else:
        atomic(out/"config.json",config)
        np.savez(out/"indices.npz",train=ids[0],validation=ids[1],test=ids[2])
    print(name,seed,config["trainable"],"parameters, epochs done",len(history),flush=True)
    for epoch in range(len(history)+1,cfg["epoch"]+1):
        reserve()
        if deadline and time.time()>=deadline: return 75
        epoch_start=time.monotonic()
        net.train()
        train_loss=0.
        for x,y in train:
            opt.zero_grad()
            loss=lossfn(net(x.cuda()),y.cuda())
            loss.backward()
            opt.step()
            train_loss+=loss.item()
        v,_,_=evaluate(net,val,rul)
        if not math.isfinite(v+train_loss): raise ValueError("Non-finite training or validation")
        row=dict(epoch=epoch,loss=train_loss/len(train),validation=v)
        if best_val is None or (v<best_val["validation"] if rul else v>best_val["validation"]):
            _,y,p=evaluate(net,test,rul)
            result=metrics(y,p,rul)
            row["test"]=result
            best_val=dict(epoch=epoch,validation=v,**result)
            # Save each improving snapshot independently, so interruption cannot
            # replace an earlier best checkpoint before last.pt is committed.
            atomic(out/f"epoch-{epoch}.pt",net.state_dict())
            np.savez(out/f"epoch-{epoch}.npz",y=y,p=p)
            if not rul or best_test is None or result["rmse"]<best_test["rmse"]:
                best_test=best_val
        row.update(seconds=time.monotonic()-epoch_start,elapsed=elapsed+time.monotonic()-start,
                   peak_cuda_mib=torch.cuda.max_memory_allocated()/2**20,
                   rss_mib=psutil.Process().memory_info().rss/2**20,
                   available_ram_mib=psutil.virtual_memory().available/2**20,
                   free_gpu_mib=torch.cuda.mem_get_info()[0]/2**20,
                   free_disk_gib=shutil.disk_usage(".").free/2**30)
        history.append(row)
        atomic(last,dict(config=config,model=net.state_dict(),opt=opt.state_dict(),history=history,
                         val=best_val,test=best_test,py=random.getstate(),np=np.random.get_state(),
                         cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state()))
        atomic(out/"epochs.json",history)
        print(json.dumps(row),flush=True)
        if stop_epoch==epoch: return 75
    atomic(out/"result.json",dict(name=name,seed=seed,github=best_test,validation_only=best_val,
           seconds=elapsed+time.monotonic()-start,epochs=len(history),peak_cuda_mib=max(h["peak_cuda_mib"] for h in history)))
    return 0

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("name",choices=ORDER)
    parser.add_argument("seed",type=int)
    parser.add_argument("--deadline",type=float)
    args=parser.parse_args()
    raise SystemExit(run(args.name,args.seed,Path("runs")/args.name/str(args.seed),args.deadline))
