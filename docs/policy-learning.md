# Policy learning

Training a policy on the generated demonstrations. This is a **separate environment**: the
training code pins `torch==2.7.0`, while generation is held at `2.6.0+cu124` by Isaac Sim.

## Setup

```bash
conda env create -f env/environment-il.yml      # creates momasplat_il
conda activate momasplat_il
python install.py --il
```

## Build a dataset from generated demonstrations

```bash
python third_party/imitation/scripts/rename_h5_files.py  --input <run>/h5_saved
python third_party/imitation/scripts/create_dataset.py   --input <run>/h5_saved --output data.h5
```

!!! note "Filenames matter"
    `create_dataset.py` expects `demo_<N>.h5`. Generation writes
    `demo_<demo>_pose_<label>.h5`, which it cannot parse — that is what the rename step is for.

## Train

```bash
python -m imitation.scripts.train --config <your-config> --data data.h5
```

## Two things that fail quietly

**Observation keys get dropped silently.** `create_dataset.py` skips keys that are absent or have
zero variance. Two matter here: `base` is a *viewpoint label*, so including it leaks the
viewpoint into a novel-view experiment; `base_velocity` is identically zero and divides by zero
during normalisation.

**`requirements.txt` does not describe the environment that works.** It pins `numpy==1.22.4` and
`wandb==0.13.1`; the environment that trains runs numpy 2.2.6 and wandb 0.28.2, and numpy 1.22
and 2.x are not compatible. Use `env/environment-il.yml`.
