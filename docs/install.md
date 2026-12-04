# Installation

## Prerequisites

- **Conda / Miniconda**
- **One CUDA GPU.** An IK lane holds about 19 GB, so a 48 GB card fits two.
- **Disk.** Measured on a clean run of the steps below:

    | | |
    |---|---|
    | the environment, with Isaac | **21 GB** |
    | the environment, without Isaac (reconstruction only) | **7.6 GB** |
    | model weights (SAM-2 + GroundingDINO 2.5 GB, VGGT tracker 4.7 GB) | **7.5 GB** |
    | BEHAVIOR-1K's `--dataset` (the Tiago assets) | theirs, not measured here |

    Captures and run outputs are far larger than any of it — a scene splat's checkpoints alone
    run to a few GB per tree.
- Isaac Sim's own prerequisites, which are in the
  [BEHAVIOR-1K](https://github.com/StanfordVL/BEHAVIOR-1K) documentation.

!!! warning "Settle Isaac Sim first"
    Isaac will not install on every machine, and it is the only hard part here. If you are
    choosing hardware, resolve it before anything else.

    **You do not have to stop if it will not install.** Isaac is needed by exactly one step — the
    inverse kinematics inside generation. Every reconstruction stage runs without it, which is
    the slow, GPU-hungry half. [`notes/second-machine.md`](https://github.com/arnavbalaji/momasplat/blob/main/notes/second-machine.md) has that
    environment recipe and a table of what runs where.

## 1. Clone the repository

```bash
git clone --recurse-submodules https://github.com/arnavbalaji/momasplat.git
cd momasplat
export PATH="$PWD/bin:$PATH"        # so `momasplat ...` works from anywhere
```

`--recurse-submodules` matters: the pipeline code lives in `third_party/` as twelve submodules,
pinned at the commits this was run with. A plain clone leaves them empty and nothing works. If
you already cloned without it:

```bash
git submodule update --init --recursive
```

`install.py` checks this before doing anything, because the first symptom of an empty submodule
is a pip failure on a path that exists but holds nothing.

## 2. Install the simulator

Isaac Sim and OmniGibson own their own install, and BEHAVIOR-1K's own script does it. Make the
environment yourself so it has the name the rest of this uses, then let that script fill it:

```bash
conda create -n momasplat_gen python=3.10 pip setuptools -c conda-forge -y
conda activate momasplat_gen

cd third_party/BEHAVIOR-1K
./setup.sh --omnigibson --bddl --dataset --cuda-version 12.4
cd ../..
```

!!! warning "`pip` is not optional on that line"
    `conda create ... python=3.10 -c conda-forge` installs **python and nothing else**. The
    setup script below calls a bare `pip`, which then resolves to another environment's and
    installs there — silently, with no error. `install.py` refuses an interpreter without pip,
    but by then the damage is done, so put it on the create line.

`--bddl` is not optional — `--omnigibson` refuses without it. `--dataset` is what downloads the
Tiago robot assets, which generation renders. Add `--accept-conda-tos --accept-nvidia-eula
--accept-dataset-tos` to run it unattended; see `./setup.sh --help` for the rest.

### Expect the wrong torch, and fix it

`setup.sh` exits 0 and leaves **the wrong torch behind** — not sometimes, every time you follow
the order above. The pinned `torch==2.6.0+cu124` lives inside `if [ "$NEW_ENV" = true ]` in
`setup.sh`, so it is installed **only** when you let that script create its own `behavior`
environment. You created the environment yourself, so that step is skipped, and `isaacsim` —
which asks for nothing more specific than `torch>=2.5.1` — pulls the newest torch there is.

Measured on a clean run of exactly these commands: **torch 2.14.1+cu130, with
`torch.cuda.is_available()` False**, because cu130 wheels cannot drive a CUDA 12.x installation.

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
# if this is not 2.6.0+cu124 True:
python install.py --fix-torch        # installs the pin, then carries on with the install
```

`install.py` refuses to build anything on a torch it was not pinned against, and names that
flag when it does. Correcting torch *after* Isaac is installed is safe — verified: `omnigibson`
still imports and `torch.cuda.is_available()` comes back True.

Doing it by hand works just as well, and either order is fine — `isaacsim` is satisfied by
2.6.0, so installing the pin *before* `setup.sh` means pip leaves it alone:

```bash
python -m pip install torch==2.6.0+cu124 torchvision==0.21.0+cu124 \
    --index-url https://download.pytorch.org/whl/cu124
```

!!! note "Using BEHAVIOR-1K's own environment instead"
    `./setup.sh --new-env ...` creates one called `behavior`. That works too — set
    `MOMASPLAT_ENV=behavior` and everything here uses it.

Check it before going on:

```bash
python -c "import omnigibson, torch; print(torch.__version__, torch.cuda.is_available())"
# expect: 2.6.0+cu124 True
```

## 3. Install MoMaSplat

```bash
python install.py --dry-run    # see every command first, run nothing
python install.py
```

That installs splatting, COLMAP, segmentation and object reconstruction into the environment
that owns the interpreter you ran it with, applies our changes to the upstream repositories we
cannot fork, downloads the SAM-2 and GroundingDINO weights (~2.5 GB — `--no-checkpoints` skips
them and lists them as deferred rather than failing the install), and verifies each step. It is ordered so a failure stops before the next one can confuse
it.

Every `pip install` is constrained to `torch==2.6.0+cu124`: `transformers`, `timm` and `kornia`
will each happily pull a newer torch, which silently breaks Isaac and gsplat.

It stops at the first step that fails, because that step's own error is the one worth reading.
Run it again after fixing it; what already succeeded is skipped or cheap to repeat.

Four of the steps compile CUDA extensions — `fused-ssim`, the WildGaussians rasteriser,
`simple_knn` and curobo — so expect a few minutes each with no output. Those are the only parts
that build from source, and the scene splat and the IK respectively will not run without them.
They are skipped on a re-run once they import, so fixing a later failure does not pay for them
again. Use `--rebuild` to force them — and do that if you ever change the torch version, since
an extension compiled against a different torch keeps importing until it is rebuilt.

They need a CUDA **toolkit**, not just a driver: `nvcc`. BEHAVIOR-1K's `--cuda-version` only
chooses the torch wheel, so if there is no system CUDA `install.py` installs
`cuda-nvcc=12.4` + `cuda-cudart-dev=12.4` + `cuda-cudart=12.4` + `cuda-cccl=12.4` into the
environment and exports `CUDA_HOME` for the builds. Set `CUDA_HOME` yourself to use a toolkit
you already have.

!!! warning "Pin `cuda-cudart` as well as `cuda-cudart-dev`, or nothing links"
    All four of those pins matter, and `cuda-cudart` is the one that is easy to leave off.
    `cuda-cudart-dev=12.4` ships `lib/libcudart.so` as a symlink to `libcudart.so.12.4.127`,
    while an unpinned `cuda-cudart` floats to whatever `cuda-version` pulls — 12.9.79 when this
    was measured. The development symlink then points at a file nothing provides, and every
    CUDA extension fails at the **link** step:

    ```
    ld: cannot find -lcudart: No such file or directory
    ```

    It reads like a missing toolkit, and `find` shows three `libcudart` files sitting right
    there. If you install the toolkit by hand, pin all four to the same minor.

!!! note "Installing where there is no GPU"
    Building works on a machine with no visible device, but torch then cannot detect which
    architectures to compile for and fails with a bare `IndexError`. `install.py` sets
    `TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;8.9+PTX"` when it finds no device; set it yourself for a
    card outside that range. With a GPU visible it is left alone, which builds for that card
    only and is faster.

!!! tip "If `python` is Python 2 on your machine"
    It still is on many. `install.py` will say so and tell you to use `python3 install.py`
    rather than failing with a syntax error.

## 4. Check the install

```bash
momasplat check                # or: python install.py --check
```

It reports every component the pipeline imports and, for anything missing, what that component
is needed for. Two of the checks are worth knowing about, because a missing package is not the
only way this goes wrong:

- **`pipeline imports`** imports the pipeline's own entry points, which catches a repo that is
  present but not where a stage looks for it.
- **`object splat loader`** imports `object-gsplat`'s `simple_trainer.py` the way the pipeline
  does — through `importlib`, on a path built at runtime. Generation rebuilds the splat from
  that file, so it executes those imports on every run, and nothing else here reaches it.
  A gap shows up minutes into a run, after the sampler, rather than at install time.

A clean run prints *"Everything the pipeline imports is present."*

`momasplat check` answers "can I run the pipeline", so it counts a missing GPU and a missing
Isaac. The install itself does not: it ends by listing the same components, but **only what
`install.py` installs sets its exit code**, with the two it does not install printed under
*"things install.py does not install"*. So a complete install on a machine with no GPU visible,
or one where you are installing Isaac separately as above, still exits 0.

Then run one small thing end to end before trusting a batch — a few demos through `prep` and
`segment`, and **look at the masks**.

## Where your data lives

Every config inherits one `root:` — the directory holding captures and run outputs. It is the
only value that cannot be right on two different machines, so set it once rather than editing
eleven YAML files:

```bash
export MOMASPLAT_ROOT=/path/to/your/data
```

`bin/momasplat` runs every command inside the environment for you. It finds conda in the usual
places; if yours is somewhere else, either `conda activate momasplat_gen` first or set
`MOMASPLAT_CONDA=/path/to/bin/conda`.

Leave it unset and the config's own `root:` is used. Point it at a directory that does not exist
and every command stops immediately and says so.

## The second environment: policy learning

Training a policy on the generated demonstrations is a separate environment, and that is
deliberate: the training repository pins `torch==2.7.0` while generation is held at
`2.6.0+cu124` by Isaac Sim.

```bash
conda env create -f env/environment-il.yml      # creates momasplat_il
conda activate momasplat_il
python install.py --il
```

!!! note "Why two environments"
    The training repository pins `torch==2.7.0`; generation is held at `2.6.0+cu124` by Isaac
    Sim. `--il` therefore installs without the generation constraint file.

See [Policy learning](policy-learning.md).

---

When something here goes wrong, [Troubleshooting](troubleshooting.md) has the specific causes —
most of this stack fails quietly and surfaces hours later somewhere unrelated.
