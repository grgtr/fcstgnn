"""Cross-check cached inputs with original loaders, without accessing the GPU."""
import settings
import random
from pathlib import Path
import numpy as np
from settings import CONFIG, ORDER
from preprocess import RAW,CACHE,split
from data_loader_RUL import CMPDataIter_graph
from types import SimpleNamespace
import data_loader_HAR,data_loader_ISRUC
import torch
import subprocess,sys,tempfile

class Reference(CMPDataIter_graph):
    # torch 2.11 enforces IterableDataset.__iter__. Only its arrays are needed here.
    def __iter__(self):
        return iter(zip(self.out_x,self.out_y))

def check(name):
    c=SimpleNamespace(**CONFIG[name])
    with np.load(CACHE/f"{name}.npz") as z:
        x,y,lengths=z["x"],z["y"],z["lengths"].tolist()
    ids=split(name,lengths,0)
    x=x.reshape(len(x),c.num_sensor,c.time_denpen_len,c.patch_size).transpose(0,2,1,3)
    if name.startswith("FD"):
        random.seed(0)
        ref=Reference(str(RAW),name,125,c.patch_size,c.time_denpen_len,c.window_sample,1)
        for group,idx in zip(["out","cross_val","test"],ids):
            np.testing.assert_array_equal(x[idx],getattr(ref,group+"_x").transpose(0,1,3,2))
            np.testing.assert_array_equal(y[idx],np.array(getattr(ref,group+"_y"),dtype=np.float32))
    elif name=="HAR":
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/"a"/"b"
            folder.mkdir(parents=True)
            (folder/"UCI HAR Dataset").symlink_to((RAW/"UCI HAR Dataset").resolve(),target_is_directory=True)
            dest=Path(tmp)/"data"/"HAR"
            dest.mkdir(parents=True)
            subprocess.run([sys.executable,settings.SOURCE/"Data_preprocessing"/"preprocess_UCI_HAR.py"],cwd=folder,check=True)
            for idx,part in zip(ids,["train","val","test"]):
                ref=data_loader_HAR.Load_Dataset(torch.load(dest/f"{part}.pt",weights_only=True),c)
                np.testing.assert_array_equal(x[idx],ref.x_data.numpy())
                np.testing.assert_array_equal(y[idx],ref.y_data.numpy())
    else:
        from scipy.io import loadmat
        from scipy.signal import resample
        from preprocess import CHANNELS
        mat=loadmat(RAW/"ISRUC"/"subject1.mat")
        inp=np.stack([resample(mat[key][:100],3000,axis=-1) for key in CHANNELS],axis=1)
        ref=data_loader_ISRUC.Load_Dataset(inp,np.eye(5)[y[:100]],c)
        np.testing.assert_array_equal(x[:100],ref.x_data.numpy())
        np.testing.assert_array_equal(y[:100],ref.y_data.numpy())
    print(name,"OK",flush=True)
if __name__=="__main__":
    import sys
    for name in sys.argv[1:] or ORDER: check(name)
