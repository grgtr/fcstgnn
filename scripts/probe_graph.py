"""One FD001 batch. Local inference diagnostics, without edits to upstream or runs."""
from contextlib import ExitStack
from pathlib import Path
import csv
import inspect
import json

import numpy as np
import torch

from train import datasets, make_model, metrics


def lift(s):
    """Directed sensor graph to two patches, before the original decay mask."""
    if s.shape != (14, 14) or not torch.isfinite(s).all() or (s < 0).any():
        raise ValueError("Expected finite non-negative weights of shape (14,14)")
    eye = torch.eye(14, device=s.device, dtype=s.dtype)
    s = s.clone()
    s.fill_diagonal_(0)
    row = torch.cat((s, s + eye), dim=1)
    w = torch.cat((row, row.roll(14, dims=1)), dim=0)
    return torch.eye(28, device=s.device, dtype=s.dtype) + w / w.sum(-1, keepdim=True)


def trace(model, x, sensor_graph=None):
    """Install temporary hooks on both graph constructors and record actual MPNN inputs."""
    records = []
    fixed = None if sensor_graph is None else lift(sensor_graph.to(x))
    with ExitStack() as stack:
        def tap(module, name, data):
            def capture(_, args, output):
                data[name] = (args, output)
            stack.callback(module.register_forward_hook(capture).remove)

        def replace(_, args, output):
            return fixed.expand_as(output)

        for block in (model.MPNN1, model.MPNN2):
            rec = {}
            records.append(rec)
            if fixed is not None:
                stack.callback(block.graph_construction.register_forward_hook(replace).remove)
            tap(block, "branch", rec)
            tap(block.graph_construction, "graph", rec)
            tap(block.MPNN, "mpnn", rec)
            tap(block.MPNN.theta[0], "linear", rec)
        pred = model(x).flatten() * 125
    for block, rec in zip((model.MPNN1, model.MPNN2), records):
        (z,), pooled = rec["branch"]
        (u,), before_decay = rec["graph"]
        (h, a), messages = rec["mpnn"]
        (aggregated,), _ = rec["linear"]
        # Reconstruct the order of local nodes independently of F.unfold.
        windows = torch.stack([z[:, t:t+2] for t in range(0, 5, block.stride)], 1)
        torch.testing.assert_close(u, windows.reshape(-1, 28, 16))
        time_index = torch.arange(28, device=x.device) // 14
        decay = 0.7 ** (time_index[:, None] - time_index[None, :]).abs().float()
        torch.testing.assert_close(block.pre_relation, decay)
        if fixed is None:
            v = block.graph_construction.mapping(u)
            eye = torch.eye(28, device=x.device)
            score = torch.nn.functional.leaky_relu(v @ v.transpose(1, 2) - 1e8 * eye)
            expected = score.softmax(dim=-1) + eye
        else:
            expected = fixed.expand_as(a)
        torch.testing.assert_close(before_decay, expected)
        torch.testing.assert_close(a, expected * decay)
        torch.testing.assert_close(aggregated, a @ h)
        torch.testing.assert_close(block.MPNN(h, a), messages)
        torch.testing.assert_close(pooled, messages.reshape(len(x), -1, 2, 14, 8).mean(2))
    return pred, records


def diff(p, q):
    d = (p - q).abs()
    return dict(mean_abs=d.mean().item(), max_abs=d.max().item(),
                count_gt_1e_4=int((d > 1e-4).sum()))


@torch.inference_mode()
def main():
    directory = Path("runs/FD001/0")
    prefix = directory / "epoch-9"
    model = make_model("FD001").eval()
    model.load_state_dict(torch.load(prefix.with_suffix(".pt"), weights_only=True))
    (_, _, test), ids = datasets("FD001", 0)
    [(x, y)] = test
    assert list(x.shape) == [100, 6, 14, 5]
    np.testing.assert_array_equal(ids[2], np.load(directory / "indices.npz")["test"])
    result = dict(checkpoint=str(prefix.with_suffix(".pt")), torch=str(torch.__version__),
                  device=torch.cuda.get_device_name(), batch=list(x.shape),
                  model_forward=str(inspect.signature(model.forward)),
                  block_forward=str(inspect.signature(model.MPNN1.forward)),
                  mpnn_forward=str(inspect.signature(model.MPNN1.MPNN.forward)))
    ring = torch.eye(14, device=x.device).roll(1, dims=0)
    try:
        model(x, adj=ring)
    except TypeError as exc:
        if "unexpected keyword argument 'adj'" not in str(exc):
            raise
        result["native_adj_call"] = str(exc)
    else:
        raise AssertionError("Recheck API: native model now accepts adj")
    base, ref = trace(model, x)
    with np.load(prefix.with_suffix(".npz")) as saved:
        np.testing.assert_allclose(base.cpu().numpy(), saved["p"], rtol=1e-5, atol=1e-4)
        np.testing.assert_array_equal(y.flatten().cpu().numpy()*125, saved["y"])
    direct, fwd = trace(model, x, ring)
    reverse, rev = trace(model, x, ring.T)
    restored = model(x).flatten()*125
    torch.testing.assert_close(base, restored, rtol=0, atol=0)
    result["branches"] = []
    for orig, r, s in zip(ref, fwd, rev):
        h, a = orig["mpnn"][0]
        for case in (r,s):
            torch.testing.assert_close(case["mpnn"][0][0], h, rtol=0, atol=0)
        # Native lower-level MPNN accepts the effective A as a positional argument.
        block = (model.MPNN1, model.MPNN2)[len(result["branches"])]
        custom = (lift(ring) * block.pre_relation).expand_as(a)
        torch.testing.assert_close(block.MPNN(h, custom), r["mpnn"][1])
        torch.testing.assert_close(r["mpnn"][0][1].sum(-1), s["mpnn"][0][1].sum(-1))
        assert not torch.allclose(r["mpnn"][1], s["mpnn"][1])
        m = a.reshape(100, -1, 28, 28)
        result["branches"].append(dict(
            stride=block.stride, graph_shape=list(a.shape), output=list(orig["branch"][1].shape),
            row_sum_range=[a.sum(-1).min().item(), a.sum(-1).max().item()],
            max_asymmetry=(a-a.transpose(1,2)).abs().max().item(),
            max_change_first_two_inputs=(m[0,0]-m[1,0]).abs().max().item(),
            max_change_first_two_windows=(m[0,0]-m[0,1]).abs().max().item(),
            first_window_edge_1_from_0=[t["mpnn"][0][1][0,1,0].item() for t in (orig,r,s)]))
    result["baseline"] = metrics((125*y.flatten()).cpu().numpy(), base.cpu().numpy(), True)
    result["differences_in_cycles"] = {
        "native_vs_ring":diff(base,direct), "native_vs_reverse":diff(base,reverse),
        "ring_vs_reverse":diff(direct,reverse), "native_vs_restored":diff(base,restored)}
    assert not torch.allclose(direct, reverse)
    result["checks"] = "passed"
    out=Path("reports")
    with (out/"graph_predictions.csv").open("w") as f:
        writer=csv.writer(f)
        writer.writerow(["test_engine","native_cycles","ring_cycles","reverse_cycles","restored_cycles"])
        writer.writerows(zip(range(1,101),base.tolist(),direct.tolist(),reverse.tolist(),restored.tolist()))
    text=json.dumps(result,indent=2,ensure_ascii=False)
    (out/"graph_probe.json").write_text(text+"\n")
    print(text)


if __name__=="__main__":
    main()
