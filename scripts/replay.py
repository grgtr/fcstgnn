"""Re-run inference on all selected checkpoints, never optimize or select weights."""
import settings
from train import make_model,datasets,evaluate,ORDER
from pathlib import Path
import numpy as np
import torch,json
torch.set_num_threads(2)
count=0
for name in ORDER:
    model=make_model(name)
    for seed in range(10):
        d=Path("runs")/name/str(seed)
        result=json.loads((d/"result.json").read_text())
        sets,_=datasets(name,seed)
        for ep in {result[k]["epoch"] for k in ("github","validation_only")}:
            model.load_state_dict(torch.load(d/f"epoch-{ep}.pt",weights_only=True))
            _,y,p=evaluate(model,sets[2],name.startswith("FD"))
            with np.load(d/f"epoch-{ep}.npz") as ref:
                np.testing.assert_array_equal(y,ref["y"])
                np.testing.assert_allclose(p,ref["p"],rtol=1e-5,atol=1e-4 if name.startswith("FD") else 0)
            count+=1
        del sets
    print(name,"OK",flush=True)
print("Replayed",count,"selected snapshots")
