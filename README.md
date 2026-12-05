# MoMaSplat

### Dynamic Novel-View Demonstration Augmentation for Mobile Manipulation

[**Website**](https://robin-lab.cs.utexas.edu/momasplat) · [**Paper**](https://arxiv.org/abs/2611.08372) · [**Documentation**](https://arnavbalaji.github.io/momasplat/)

Visuomotor policies are highly sensitive to camera viewpoint, and on a mobile manipulator the
camera moves with the base. MoMaSplat turns one recorded demonstration into many, each seen from
a base pose the robot never occupied — carrying the object interaction across, not just the
static background.

The scene and the manipulated object are reconstructed as 3D Gaussian splats, the robot is
re-rendered by inverse kinematics from the new base pose, and the three layers are composited
into a new demonstration. Simulated and real captures run the same stages with the same commands.

## Install

```bash
git clone --recurse-submodules https://github.com/arnavbalaji/momasplat.git
cd momasplat
export PATH="$PWD/bin:$PATH"
```

`--recurse-submodules` is not optional — the pipeline code is twelve submodules under
`third_party/`, and a plain clone leaves them empty. Then install Isaac Sim through
BEHAVIOR-1K's own script and the rest with `install.py`:

```bash
conda create -n momasplat_gen python=3.10 pip setuptools -c conda-forge -y && conda activate momasplat_gen
(cd third_party/BEHAVIOR-1K && ./setup.sh --omnigibson --bddl --dataset --cuda-version 12.4)

python install.py --dry-run      # every command, run none of them
python install.py --fix-torch    # drop --fix-torch if torch is already 2.6.0+cu124
momasplat check                  # what is missing, and what for
```

`--fix-torch` is needed almost every time: BEHAVIOR-1K installs the pinned
`torch==2.6.0+cu124` only under `--new-env`, so an environment you created yourself ends up on
whatever `isaacsim` resolves — measured at 2.14.1+cu130, with `torch.cuda.is_available()`
False. `install.py` refuses to build against it and that flag puts the pin back.

**[Full instructions →](https://arnavbalaji.github.io/momasplat/install/)** ·
[Quickstart](https://arnavbalaji.github.io/momasplat/quickstart/) ·
[Troubleshooting](https://arnavbalaji.github.io/momasplat/troubleshooting/)

## Citation

```bibtex
@article{kumar2026momasplat,
  title   = {MoMaSplat: Dynamic Novel-View Demonstration Augmentation for Mobile Manipulation},
  author  = {Kumar, Sateesh and Balaji, Arnav and Bahety, Arpit and Peri, Skand and
             Pavlakos, Georgios and Mart{\'i}n-Mart{\'i}n, Roberto},
  journal = {arXiv preprint arXiv:2611.08372},
  year    = {2026}
}
```

## Acknowledgements

MoMaSplat builds on [BEHAVIOR-1K / OmniGibson](https://behavior.stanford.edu/),
[gsplat](https://github.com/nerfstudio-project/gsplat),
[WildGaussians](https://github.com/jkulhanek/wild-gaussians),
[VGGT](https://github.com/facebookresearch/vggt),
[COLMAP](https://colmap.github.io/) and
[Grounded SAM 2](https://github.com/IDEA-Research/Grounded-SAM-2).
