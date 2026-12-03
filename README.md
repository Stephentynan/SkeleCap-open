# SkeleCap-open

The free, open base pose model behind [SkeleCap](https://www.mybotsai.com/): video in, rig-ready 3D skeleton out.

**Status: early scaffold. There are no trained weights yet and no release.** This repository holds the model code and the
documentation that every release will ship with. Weights will be added here only after training and evaluation.

## What this is

- A family pose model: a DINOv3 ViT-L/16 backbone, a deconvolution neck, one token per keypoint, and heads for SimCC 2D
  coordinates, depth bins, visibility and per-keypoint uncertainty, conditioned on a body-plan embedding.
- Trained only on openly licensed data and our own labelled Blender renders. See [DATA_CARD.md](DATA_CARD.md).
- A commercial hosted layer (SkeleCap) is built on top of this base. It is not part of this repository.

## What is in the repo

| Path | Contents |
|---|---|
| `pose/model.py` | The pose model |
| `pose/loss.py` | Loss and depth-bin helpers the model imports |
| `configs/model_example.yaml` | Example model settings (no data paths) |
| `MODEL_CARD.md`, `DATA_CARD.md` | What the model is, how it was trained, limits |
| `LICENSE`, `LICENSE-DINOv3.md`, `NOTICE` | Licences (see below) |

The keypoint definition, training pipeline and dataset tools are not published yet.

## Licences

- Our own code in this repository: Apache License 2.0 (`LICENSE`).
- Trained weights, when released, are derived from DINOv3 and will be distributed under the **DINOv3 License**
  (`LICENSE-DINOv3.md`). They are open weights, not "open source" in the Open Source Initiative's sense.
- **Built with DINOv3.**

## Install (code only)

```bash
pip install torch timm numpy
```

## Contact

mybotsai@gmail.com
