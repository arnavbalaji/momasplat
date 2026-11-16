# MoMaSplat

**Generate new robot manipulation demonstrations from ones you already have, seen from camera
viewpoints that were never recorded.** A scene and the manipulated object are reconstructed as
3D Gaussian splats, the robot is re-rendered in simulation from a new base pose, and the three
layers are composited into a new demonstration. The same pipeline and the same commands run on
both simulated and real captures.

## Installation

Two conda environments: `momasplat_gen` for everything up to generation, `momasplat_il` for
policy learning.

`momasplat_gen` starts with Isaac Sim and OmniGibson, which own their own install, so it is
built in steps rather than from a single file. **Follow [INSTALL.md](INSTALL.md)** — it is
eight short sections and takes about an hour, most of it compiling CUDA extensions.

```bash
git clone git@github.com:arnavbalaji/momasplat.git
cd momasplat
# then follow INSTALL.md to build momasplat_gen
conda activate momasplat_gen
```

> **A fresh clone has no `third_party/`.** The thirteen upstream repositories are not yet
> submodules, so what you just cloned is the CLI, the configs, the patches and the docs — not
> the pipeline code they drive. Both environments below install *from* `third_party/`, so
> populate it first: [INSTALL.md §0](INSTALL.md) says how, and
> [docs/GIT_SETUP.md](docs/GIT_SETUP.md) lists every repository with its upstream URL and the
> exact commit to check out.

The second environment does come from a file:

```bash
conda env create -f env/environment-il.yml        # momasplat_il
pip install -e third_party/imitation              # needs third_party/ -- see the note above
```

Check the first one worked:

```bash
python scripts/list_demos.py --domain real
```

> Isaac Sim will not install on every machine. If you are choosing hardware, settle that first.

## Reconstruction

Everything takes `--domain sim` or `--domain real`; the commands are otherwise identical.
Run the stages one at a time the first time through — the scene stage costs hours, and the
cheap stages before it are where mistakes are easiest to catch.

```bash
python scripts/preprocess.py   --domain real   # raw demo_*.h5 -> frames + merged video
python scripts/segment.py      --domain real   # GroundingDINO; stops so you can check the masks
python scripts/track.py        --domain real   # SAM-2 through every frame
python scripts/scene_splat.py  --domain real   # scene COLMAP + 3DGS  (hours; run detached)
python scripts/object_splat.py --domain real   # object VGGT + Sim(3) + 3DGS
```

Or all of it in one command, stopping only at the mask check:

```bash
python scripts/reconstruct.py --domain real --step all
```

## Generation

Per demo: fit the odometry-to-scene transform, build the object's trajectory, then generate.

```bash
python scripts/fit_bridge.py   --domain real --demo demo_59 --offset 22821 --scale 16.97
python scripts/object_poses.py --domain real --demo demo_59
python scripts/generate.py     --domain real --demo demo_59 --samples 3 --gpu 0
```

Check the result and export it:

```bash
python scripts/verify.py       --run real_demo_59
python scripts/export_video.py --run real_demo_59
```

> Each script's `--help` opens with what it reads, what to look at, and where its outputs land.

While a run is going, from another shell:

```bash
python scripts/status.py --run real_demo_59      # a generation run
python scripts/status.py --recon scratch_real    # a reconstruction, where the hours go
```

## Documentation

- [INSTALL.md](INSTALL.md) — the two environments, step by step
- [docs/SECOND_MACHINE.md](docs/SECOND_MACHINE.md) — running on a machine that cannot install Isaac Sim; what works there and what does not
- [docs/PIPELINE.md](docs/PIPELINE.md) — every stage, every flag, configuration, troubleshooting
- [docs/REVIEWING.md](docs/REVIEWING.md) — how to check this pipeline rather than take our word for it
- [docs/DEVIATIONS.md](docs/DEVIATIONS.md) — where the code differs from the paper, and why
- [docs/KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md) — what is open
- [docs/IL_PIPELINE.md](docs/IL_PIPELINE.md) — training policies on the generated demonstrations

## Acknowledgements

MoMaSplat builds on [BEHAVIOR-1K / OmniGibson](https://behavior.stanford.edu/),
[gsplat](https://github.com/nerfstudio-project/gsplat),
[WildGaussians](https://github.com/jkulhanek/wild-gaussians),
[COLMAP](https://colmap.github.io/), [VGGT](https://github.com/facebookresearch/vggt),
[Grounded-SAM-2](https://github.com/IDEA-Research/Grounded-SAM-2) and
[cuRobo](https://curobo.org/).
