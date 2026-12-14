# Third-Party Notices

## Slot predictor

The shared slot-transformer backbone in `src/slot_predictor.py` is a checkpoint-compatible adaptation of the slot predictor from *Causal-JEPA: Learning World Models through Object-Level Latent Interventions* by Heejeong Nam, Quentin Le Lidec, Lucas Maes, Yann LeCun, and Randall Balestriero. The public upstream repository does not provide a license for that source file. [Upstream predictor](https://github.com/galilai-group/cjepa/blob/main/src/cjepa_predictor.py) · [Paper](https://arxiv.org/abs/2602.11389)

## VideoSAUR and dependencies

The VideoSAUR code under `src/third_party/videosaur/` retains the [upstream MIT license](src/third_party/videosaur/LICENSE). The Push-T simulator, stable-pretraining, stable-worldmodel, and other separately installed packages retain their providers' terms. See [Installation](DEPENDENCIES.md).

## Data and checkpoints

The CLEVRER, Push-T, and Kubric MOVi-C datasets, and the DINOv2 and VideoSAUR weights remain subject to their providers' terms. See [Data and Checkpoints](DATA.md) for origins and required assets.
