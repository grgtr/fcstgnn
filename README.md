# FC-STGNN reproduction

This repository reproduces the FC-STGNN results from Tables 1–3 of [Wang et al., AAAI 2024](2309.05305v3.pdf). It covers remaining useful life estimation on NASA C-MAPSS (FD001–FD004), activity recognition on UCI-HAR, and sleep staging on ISRUC-S3. Each of the six configurations was trained with 10 random seeds, for 60 runs in total.

## Reports

The reports and the [setup and reproduction guide](ABOUT.md) are in Russian.

| Document | Contents |
| --- | --- |
| [Two-page overview (PDF)](reports/FCSTGNN_GRAPH.pdf) · [Markdown](reports/FCSTGNN_GRAPH.md) | Model inputs, training settings, published and reproduced scores, and a one-batch graph experiment. |
| [Full reproduction report](reports/REPRODUCTION.md) | Results across seeds, training curves, error analysis, and the effect of selecting checkpoints by test or validation performance. |
| [Graph and temporal processing](reports/FCSTGNN_GRAPH_DETAILS.md) | How FC-STGNN constructs graphs, how to supply custom edges, and which temporal components can be replaced. |

The [per-run metrics](reports/metrics.csv) include two checkpoint selection rules for each training run. The [graph experiment summary](reports/graph_probe.json) and [predictions for 100 engines](reports/graph_predictions.csv) show how reversing edges affected the FD001 predictions.

## Repository layout

| Path | Contents |
| --- | --- |
| [`upstream/`](upstream/) | Original model, data loaders, and training code from the [authors’ repository](https://github.com/Frank-Wang-oss/FCSTGNN/tree/93f2387feff4457b17016b33931a7dc6ec757719). |
| [`configs/`](configs/) | Model settings, reference scores from the paper, and SHA-256 checksums for the data and original code. |
| [`scripts/`](scripts/) | Data preparation, training queue, evaluation, verification, graph experiment, and report generation. |
| [`runs/`](runs/) | Queue state, per-run configurations, epoch metrics, training logs, final checkpoints, and selected model weights. |
| [`reports/`](reports/) | Reports, figures, result tables, and the [PDF rendering script](reports/print_graph.py). |
| [`requirements.lock`](requirements.lock) | Pinned Python dependencies for the experiments. |

## Reading a run

Each run is stored under `runs/<dataset>/<seed>/`. For example, [FD001, seed 0](runs/FD001/0/) contains a [configuration](runs/FD001/0/config.json), [epoch history](runs/FD001/0/epochs.json), [training log](runs/FD001/0/train.log), and [results](runs/FD001/0/result.json). The results identify the selected `epoch-N.pt` weights for each rule. The `last.pt` checkpoint stores the final training state for resuming a run.

The [guide](ABOUT.md) describes the full local workspace. Dataset files in `data/`, execution logs in `logs/`, and the Python environment in `.venv/` are created locally. Split indices and per-epoch prediction arrays (`.npz`) are also local. The published reports can be read directly, while replay and full verification require those local artifacts.
