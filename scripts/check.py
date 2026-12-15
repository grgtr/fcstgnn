import settings
from train import *
from tempfile import TemporaryDirectory
import main_HAR, main_RUL, main_ISRUC
from sklearn.metrics import accuracy_score, confusion_matrix

def checks():
    torch.set_num_threads(2)
    torch.manual_seed(123)
    score=metrics(np.array([13,0,20]),np.array([0,10,20]),True)
    np.testing.assert_allclose(score["score"],2*np.expm1(1.))
    np.testing.assert_allclose(score["rmse"],np.sqrt(269/3))
    a=np.array([1,1,0,2])
    b=np.array([0,1,0,2])
    cm=confusion_matrix(a,b)
    np.testing.assert_allclose(list(metrics(a,b,False).values()),[100*accuracy_score(a,b),100*np.mean(2*cm.diagonal()/(cm.sum(0)+cm.sum(1)))])
    for name in ORDER:
        cfg=CONFIG[name]
        mod={"HAR":main_HAR,"ISRUC":main_ISRUC}.get(name,main_RUL)
        class Empty:
            def __init__(self,*args,**kwargs):
                for key in ["out","test","cross_val"]:
                    for item in ["x","ops","y"]:
                        setattr(self,key+"_"+item,np.zeros((2,2,2,2)))
        mod.CMPDataIter_graph=Empty
        mod.data_generator=lambda *a,**kw:(None,None,None)
        trainer=mod.Train(SimpleNamespace(**cfg))
        orig=trainer.net.eval()
        m=make_model(name).eval()
        m.load_state_dict(orig.state_dict(),strict=True)
        if (CACHE/f"{name}.npz").exists():
            loaders,ids=datasets(name,0)
            x,y=next(iter(loaders[0]))
            x=x.cuda()
        else:
            x=torch.randn(100,cfg["time_denpen_len"],cfg["num_sensor"],cfg["patch_size"],device="cuda")
        with torch.no_grad(): torch.testing.assert_close(m(x),orig(x),rtol=0,atol=0)
        m.train()
        m(x).square().mean().backward()
        assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
        print(name,sum(p.numel() for p in m.parameters()),"OK",flush=True)
        if name.startswith("FD"):
            p=torch.tensor([[0.],[.5],[1.]])
            y=torch.tensor([[.1],[.5],[.9]])
            np.testing.assert_allclose(trainer.scoring_function(p,y).item(),metrics(y.numpy()*125,p.numpy()*125,True)["score"],rtol=1e-5)
    with TemporaryDirectory() as d:
        # Keep test jobs outside the experiment registry. Exercise two epochs only.
        cfg=CONFIG["HAR"]
        cfg["epoch"]=2
        out=Path(d)/"paused"
        assert run("HAR",73,out,stop_epoch=1)==75
        assert run("HAR",73,out)==0
        assert run("HAR",73,out)==0
        assert len(json.loads((out/"epochs.json").read_text()))==2
        assert (out/"epoch-1.pt").exists()
        cfg["epoch"]=41
    print("All checks passed")
if __name__=="__main__": checks()
