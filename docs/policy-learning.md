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

Two steps: renumber the episodes, then preprocess them into one training file.

```bash
# 1. renumber into demo_<N>.h5. --original_dir is optional; give it to put your real
#    demonstrations first, keeping their names, with the generated ones appended after.
python third_party/pipeline-momasplat/utility_scripts/rename_h5_files.py \
    --augmented_dir <run>/h5_saved \
    --out_dir       <work>/merged

# 2. preprocess -> <work>/processed/data_0_to_<N>.h5
python third_party/pipeline-momasplat/create_dataset.py \
    --data_path <work>/merged \
    --save_path <work>/processed
```

!!! note "Filenames matter"
    `create_dataset.py` parses `demo_<N>.h5`. Generation writes
    `demo_<demo>_pose_<label>.h5`, which it cannot parse — that is what step 1 is for. Step 1
    makes symlinks, so it costs no disk, but it does write an `original_demo_name` attribute
    into each episode it points at.

Step 2 writes one file per `--group_size` episodes (default 100), named
`data_<first>_to_<last>.h5`. Add `--viz` to get a frame collage per demo, which is the quickest
way to confirm the episodes are what you think they are.

## Train

The training config is a **Python file**, not YAML. Copy one from
`third_party/imitation/imitation/config/model/` and change two things — the upstream copies point
at their author's machine:

| field | set it to |
|---|---|
| `data_config.data` | a list holding your `data_<first>_to_<last>.h5` |
| `train_config.output_dir` | where checkpoints and visualisations go |

```bash
python -m imitation.scripts.train --config <your_config>.py --exp_name <run_name>
```

Checkpoints land in `<output_dir>/<exp_name>/` as `weights_ep<N>.pth`, alongside a per-epoch
training visualisation. `--resume <checkpoint>.pth` continues from one.

## Two things that fail quietly

**Observation keys get dropped silently.** `create_dataset.py` skips keys that are absent or have
zero variance. Two matter here: `base` is a *viewpoint label*, so including it leaks the
viewpoint into a novel-view experiment; `base_velocity` is identically zero and divides by zero
during normalisation.

**`requirements.txt` does not describe the environment that works.** It pins `numpy==1.22.4` and
`wandb==0.13.1`; the environment that trains runs numpy 2.2.6 and wandb 0.28.2, and numpy 1.22
and 2.x are not compatible. Use `env/environment-il.yml`.
