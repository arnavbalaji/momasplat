# The MoMaSplat pipeline in detail

Generate new robot demonstrations from a handful of real or simulated ones, seen from camera
viewpoints that were never recorded.

A demonstration is replayed as the same physical event from a different place: the object's
trajectory is unchanged in the world, the end effector is held at the same world pose, and only
the robot's base — and therefore its camera — moves. The frame you see is three layers composited
by per-pixel depth: a Gaussian-splat **scene**, a Gaussian-splat **object**, and the **robot**
rendered in simulation.

This repository is the whole path from raw capture to generated demonstrations. **Sim and real
run the same commands**; only `--domain` changes.

---


## Three ways to run the same thing

Every command below is the same code; pick whichever suits you. They cannot drift apart —
the scripts and the wrapper both dispatch into `momasplat/cli.py`.

```bash
# 1. per-task scripts, conventional for a research codebase
conda activate momasplat_gen
python scripts/generate.py --domain real --variant real_scratch --demo demo_59 --samples 3

# 2. the package as a module
conda activate momasplat_gen
python -m momasplat generate --domain real --variant real_scratch --demo demo_59 --samples 3

# 3. the wrapper, which needs no activation
bin/momasplat generate --domain real --variant real_scratch --demo demo_59 --samples 3
```

**One script per stage.** Each one's `--help` opens with what it reads, what to look at
before and after, where its outputs land, and roughly how long it takes.

| script | equivalent subcommand | what it does | time |
|---|---|---|---|
| `scripts/preprocess.py` | `reconstruct --step prep` | raw `demo_*.h5` -> frames + merged video | minutes |
| `scripts/segment.py` | `reconstruct --step segment` | GroundingDINO; **stops for you to check** | ~10 min |
| `scripts/track.py` | `reconstruct --step track` | SAM2 through every frame | ~30 min |
| `scripts/scene_splat.py` | `reconstruct --step scene` | scene COLMAP + 3DGS | **hours** |
| `scripts/scene_poses.py` | `reconstruct --step poses` | finish the scene step without retraining | minutes |
| `scripts/object_splat.py` | `reconstruct --step object` | object VGGT + Sim(3) + 3DGS | ~1-2 h |
| `scripts/fit_bridge.py` | `bridge` | the odometry->scene Sim(3), per demo | seconds |
| `scripts/object_poses.py` | `object-poses` | object trajectory + placement overlay | ~1 min |
| `scripts/generate.py` | `generate` | novel-viewpoint demos for one source demo | ~15 min/pose |
| `scripts/verify.py` | `verify` | object/robot coupling at novel poses | seconds |
| `scripts/export_video.py` | `video` | export episodes as H.264 mp4 | ~1 min |

and three that only read:

| script | equivalent subcommand | what it does |
|---|---|---|
| `scripts/list_demos.py` | `demos` | which demos can actually be generated |
| `scripts/status.py` | `status` | intermediate results for a run or a tree |
| `scripts/show_config.py` | `show` | the fully resolved config a run will read |

`scripts/reconstruct.py --step <name>` is the same six reconstruction stages behind one
script, and `--step all` runs them in order. Use whichever you prefer; they are the same code.

★ **Activate the environment for options 1 and 2.** A bare `python` on some machines — this one
included — resolves to the SYSTEM interpreter (2.7 or 3.8), which cannot parse this package.
`bin/momasplat` exists precisely so that cannot happen; if you call the scripts directly,
activating the env is what replaces that safety net.

## Install

See **[INSTALL.md](../INSTALL.md)**. One conda environment, `momasplat_gen`, covers every step here.
Budget about an hour, most of it compiling CUDA extensions.

Quick check that things are wired up:

```bash
python scripts/list_demos.py --domain real      # which demos can actually be generated
```

> Activate the env and use `scripts/`, or run everything through `bin/momasplat`, which finds
> the conda environment for you. Either way the point is the same — a bare
> `python` is often the *system* python (2.7 on our machine), which fails in confusing ways.
> If you prefer a bare `momasplat`, put `bin/` on your `PATH`.

---

## The pipeline in one picture

```
raw demo_*.h5
     │
     ├─ prep       frames, videos, per-demo frame ranges          (CPU, ~1.5 min/demo)
     ├─ segment    GroundingDINO finds the object  → YOU LOOK AT THE MASKS
     ├─ track      SAM2 propagates the masks through every frame  (GPU, ~10 min/demo)
     ├─ scene      COLMAP + WildGaussians → the scene splat       (hours; see note)
     ├─ object     VGGT + gsplat → the object splat               (GPU, ~1 h)
     │              …and the object→scene Sim(3) (the paper's §6.3)
     │
     ├─ bridge         the odometry→scene Sim(3), per demo         (seconds)
     ├─ object-poses   the object's trajectory, per demo           (~10 min; it searches
     │                  orientations and positions against the recorded mask, and reports
     │                  the IoU it achieved. No gripper anchor.
     │
     └─ generate       sample novel base poses, solve IK,
                       composite, write demo h5 + video
                              │
                           verify     is the gripper actually on the object
                                      at each novel viewpoint?        (seconds)
                           video      export the demos as H.264
```

> **Two different Sim(3)s, and it matters.** `object` builds the **object→scene** bridge — that
> is §6.3 and it is part of reconstruction. `bridge` builds the **odometry→scene** one, which
> maps the *robot's* frame to the scene so the sampler and the IK know where the object is.
> Nothing in the original pipeline produced the second; on the real capture it was a file made
> by hand, fitted on one demo and reused for another, and that put the object centroid 5 m from
> where it physically was. It is per demo, because odometry resets each episode.

Each stage is its own command, so you can stop, look at what came out, and continue.

**How long the scene stage really takes.** Measured here on 258 registered frames: COLMAP
feature-extraction and matching are minutes, the incremental mapper ~22 min, and splat training
runs at ~1.95 it/s — so the full 50,000 iterations is about **7 hours**. You usually do not need
all of it: checkpoints are written every 5,000 iterations, and the scene splat this project
shipped with used **checkpoint-15000** (~2 h). Point `scene_checkpoint` in the domain config at
whichever checkpoint you want and carry on.

---

## Running it

Everything takes `--domain sim` or `--domain real`. The commands are otherwise identical.

**Reconstruction runs either way, your choice.** One script per stage, so you can stop and look
at each one's output before paying for the next -- or `reconstruct.py --step all` for the whole
lot in order. Same code; the stage scripts just supply `--step` for you. Going one by one is
worth it the first time, because the scene stage costs hours and the stages before it are where
the silent mistakes live (a colour swap, a mask on the wrong object).

```bash
# ---- reconstruction, one stage at a time (walkthrough Steps 0-3) ----
python scripts/preprocess.py   --domain real
python scripts/segment.py      --domain real      # stops; go look at the masks
python scripts/track.py        --domain real
python scripts/scene_splat.py  --domain real      # HOURS -- run this one detached
python scripts/object_splat.py --domain real

# `scene_poses` is the scene step's post-training work on its own. You need it only if
# scene_splat trained a splat and then failed afterwards -- re-running scene_splat would
# retrain from zero. The stage tells you which half failed.
python scripts/scene_poses.py  --domain real

# ---- or all of it in one command, stopping only at the mask check ----
python scripts/reconstruct.py --domain real --step all
#   --assume-verified  walks through that check too, for a tree you have already looked at
#   --step <name>      runs any single stage, same as the scripts above

# ---- per demo: the odometry->scene bridge, then the object's trajectory ----
python scripts/fit_bridge.py       --domain real --demo demo_59 --offset 22821 --scale 9.71
python scripts/object_poses.py --domain real --demo demo_59

# ---- generation ----
python scripts/generate.py --domain real --demo demo_59 --samples 3

# ---- while it runs, from another shell ----
python scripts/status.py --run real_demo_59

# the same for a RECONSTRUCTION, which is where the hours actually go. Reads the files on disk --
# COLMAP image/point counts, the newest splat checkpoint, how many frames the object BA
# registered, and how many cameras agree with the 6.3 Sim(3).
python scripts/status.py --recon scratch_real

# ---- check for the defects the origin pose cannot show ----
python scripts/verify.py --run real_demo_59

# ---- turn the finished demos into playable mp4s ----
python scripts/export_video.py --run real_demo_59
```

### Always run `verify` before trusting a novel viewpoint

At `dx=dy=dyaw=0` a generated demo should reproduce the recording, so the origin pose is easy to
check and easy to over-trust. Two classes of defect are **exactly zero at the origin and grow
with the size of the viewpoint change**, so neither the origin nor robot-coverage statistics can
see them — the gripper ends up reaching past the object while every number looks healthy.

`verify` measures the distance from the rendered object's centroid to the nearest rendered robot
pixel, using the compositor's own object layer, and calibrates against the origin pose rather
than an invented threshold:

```
 rendered yaw  object px   gap px   verdict
         0.0°      70480       12   reference
         4.5°      67520       23   coherent
       -11.3°      52194      434   ★ DECOUPLED -- the gripper is not on the object
```

### Why `segment` and `track` are separate

`segment` runs the object detector and then **stops** and tells you where the masks are. Every
later stage inherits those masks, so a wrong detection is cheapest to catch here — a bad mask
costs you a scene splat and an object splat before you notice. Look at them, then run `track`.

`--step all` stops at the same place. If you have already checked and want it to run straight
through, add `--assume-verified`.

### Re-running a stage

Stages **skip work whose output already exists**. That is what you want when resuming, and is a
trap when you have just changed a config — you get the old result and a log that looks fine. Use
`--force` to clear that stage's outputs first:

```bash
python scripts/reconstruct.py --domain real --step prep --force
```

### Useful flags

| flag | what it does |
|---|---|
| `--gpu 3` | pin a stage to one GPU |
| `--dry-run` | print the command and the resolved config, run nothing |
| `--force` | delete this stage's outputs and redo it |
| `--assume-verified` | walk through the mask-verification stop |
| `--set KEY=VALUE` | override one config key (generation) |
| `--variant NAME` | merge an extra config layer over the domain (see below) |

### Running against your own reconstruction

`configs/real.yaml` points at the artefacts this project built over months — including, honestly,
**one file no stage of the pipeline produces**: an object-pose file with a hand-authored vertical
correction in it. That count was three until 2026-10-21, and the other two came off for reasons
worth stating rather than hiding:

- the **Sim(3)** was fitted on a *different demo* (demo_20, used for demo_59, which put the object
  centroid 5.19 m from the bottle). `python scripts/fit_bridge.py` derives it per demo from the scene
  camera and proprioception, and that is what the config names now.
- the **scene-pose file** turned out not to be a hack at all. `reconstruct --step poses` on that
  same tree writes a file that is *bit-identical* to the hand-made one — same 158 frame indices,
  `camtoworld` max difference `0.0000000000`. It had been written by hand only because no stage
  existed to write it. The config now names the pipeline's own output.

The object-pose file **cannot** be cleaned in that tree, and the reason is in the data: no object
reconstruction there covers demo_59's carry at all (every one was run over a different part of the
capture, with zero frames inside `[23207, 23364]`). `configs/real_scratch.yaml` below is the path
with nothing hand-made in it.

`--variant` is a third config layer over `base` + `<domain>`, so the *same* domain can be pointed
at artefacts **your** from-scratch run produced. `configs/real_scratch.yaml` does exactly that and
contains no hand-made file:

```bash
python scripts/reconstruct.py   --domain scratch_real --step all --assume-verified
python scripts/fit_bridge.py        --domain real --variant real_scratch --demo demo_59 --offset 664 --scale 16.97
python scripts/object_poses.py  --domain real --variant real_scratch --demo demo_59
python scripts/generate.py      --domain real --variant real_scratch --demo demo_59 --samples 4
```

`configs/sim_scratch.yaml` is the same thing for simulation, and the commands differ only in the
names:

```bash
python scripts/reconstruct.py   --domain scratch_sim --step all --assume-verified
python scripts/fit_bridge.py        --domain sim --variant sim_scratch --demo demo_8 --offset 0 --scale 8.1
python scripts/object_poses.py  --domain sim --variant sim_scratch --demo demo_8
python scripts/generate.py      --domain sim --variant sim_scratch --demo demo_8 --samples 2
```

> **One honest note about these two files, because it is the clearest statement of what "one
> pipeline" means here.** `configs/sim.yaml` sets `metric_cam: false` and points at an identity
> Sim(3); `configs/sim_scratch.yaml` sets `metric_cam: true` and needs a real one. That is not a
> sim/real difference — it follows the *scene reconstruction*. The live simulation tree's scene
> poses are forward-kinematic cameras already expressed in the simulator's own metric world
> frame, so odometry and scene are the same frame there. Reconstruct the scene with COLMAP, as a
> from-scratch run does, and the scene is in arbitrary units with an arbitrary up-axis — exactly
> like the real one — so simulation needs the bridge and the metric novel camera too. The flags
> follow the data, not the domain name.

> **`reconstruct` will refuse to write into a directory that already holds a reconstruction.**
> That is deliberate: each domain's `recon_*.yaml` points at the *live* tree that generation
> consumes, so re-running `prep` there rebuilds it in place and `--force` deletes stage outputs
> first. `configs/recon_scratch_real.yaml` and `configs/recon_scratch_sim.yaml` are the worked
> examples of pointing a copy at a throwaway directory. `MOMASPLAT_ALLOW_INPLACE=1` overrides
> when you genuinely mean to rebuild. A tree that `reconstruct` built itself carries a
> `.momasplat_tree.json` stamp and is **not** refused, so `--force` works normally on your own
> scratch runs.

**Simulation needs both captures staged together.** Its manipulation demos and its *navigation*
demos are separate captures — `v20_processed/metadata.json` gives all 90 manipulation demos no
`task_type`, so the object step refuses (§6.2.2 needs navigation frames for scale) and it is
right to. `configs/recon_scratch_sim.yaml` stages two navigation clips from `nav_e/` alongside
two manipulation demos, with a `metadata.json` carrying **both** schemas the pipeline's two
readers expect. Check the `(nav)` / `(man)` tags in `prep`'s output — with the wrong schema every
demo silently becomes `man`.

`object-poses` rebuilds the object trajectory with **no gripper anchor** — rotation from VGGT,
position from the ray through the recorded mask centroid, placement from §6.3. It prints the
gauge camera's own alignment residual and warns when that camera is an outlier in the §6.3 fit,
which it is for a parked-base demo that contributes only one frame.

It also writes **`placement_<domain>_<demo>.jpg`** beside the object checkpoint — the recorded
mask in green, the placed model in red, outlines only — and prints the path. Look at it. The IoU
it reports is a single number and cannot tell "slightly too small" from "right size, wrong
place"; the overlay can, and the two standing rules of this project are to look at the output and
to verify against the *recorded* mask rather than against a prediction.

Two numbers there are per-capture and you have to supply them; both are explained in
[docs/KNOWN_ISSUES.md](troubleshooting.md).

- **`--offset`** maps this demo's local frame numbers to the merged video's global ones
  (`local = global - offset`). It differs between trees because the frame numbering does:
  demo_59 is `[1050,1207]` in the 4-demo subset and `[23207,23364]` in the full capture. It
  cannot be derived from frame counts — the merged frames are **padded**, not concatenated
  (1533 extracted frames occupy 1614 global indices). A wrong offset is silent.
- **`--scale`** is COLMAP units per metre *at this demo*, and on the real capture it is not one
  number for the reconstruction. Its two navigation demos give **16.00** and **21.28** units/m by
  the same measurement (registered COLMAP camera centres against the robot's own camera position
  from proprioception), and demo_59's support-plane object height independently implies **16.97**
  — so ~30% navigation-to-navigation spread, with two methods agreeing to 6% near demo_59.
  Measured on the from-scratch *sim* reconstruction the two clips give 8.08 and 7.78 — a 3.7%
  spread — so the drift is a property of that capture, not of the method. See
  [docs/KNOWN_ISSUES.md](troubleshooting.md).

---

## Configuration

Configs are layered, so there is one place to change a shared setting:

```
configs/base.yaml          ~90 keys shared by sim and real (image size, sampler, IK, output)
configs/sim.yaml           sim roots + the flags that genuinely differ
configs/real.yaml          real roots + likewise
configs/recon_base.yaml    reconstruction defaults shared by both
configs/recon_{sim,real}.yaml
configs/{real,sim}_scratch.yaml        generation against YOUR from-scratch artefacts (--variant)
configs/recon_scratch_{real,sim}.yaml  reconstruction into a throwaway tree, not the live one
```

A live sim config and a live real config were measured to have **identical key sets** — zero keys
unique to either. Only data roots and three behavioural flags differ. It was always one pipeline;
it simply had no shared defaults, which is how an earlier tree accumulated ~1,580 near-identical
YAML files.

See the resolved result before running anything:

```bash
python scripts/show_config.py --domain real
```

---

## Watching a run

Generation takes hours and produces intermediate results the whole time.

```bash
python scripts/status.py --run real_demo_59
```

reports per pose: base delta, whether IK was reachable, how many robot frames exist, whether the
h5 and video are written, and when each last changed — so a stalled pose is visible immediately
rather than at the end. `--json` gives the raw numbers instead.

```bash
python scripts/export_video.py --run real_demo_59
```

writes one mp4 per generated demo into `<run>/demo_videos/`.

> **The mp4s already under `<run>/videos/` are not the generated demos** — they are the
> simulator's own render. The generated demo is the three-layer composite stored in the h5 under
> `obs/tiago_head_image`, which is what `video` exports. You can tell them apart at a glance: a
> generated frame has a blurry splat background behind a sharp simulated arm, while the sim
> render is uniformly sharp. If the background is crisp, it is not a generated demo.
>
> `video` always re-encodes to H.264/yuv420p. Writing these frames with OpenCV's `mp4v` fourcc
> produces a file that plays as a **green screen** in most players — that mistake once shipped
> fourteen videos. Nothing is drawn on the frames; diagnostics stay in the terminal.

```bash
python scripts/list_demos.py --domain real
```

lists the demos that can actually be generated. Not every demo can: generation needs object poses,
and a demo without them produces **nothing while exiting 0**. The pre-flight refuses such a demo up
front and prints the ones that are covered.

---

## Where things are

```
bin/momasplat        the entry point
momasplat/           the CLI: config resolution, stage runners, progress
configs/             layered YAML  (base + domain + optional variant)
third_party/         the upstream repositories this pipeline drives
patches/             our changes to those repositories  (see docs/MODIFICATIONS.md)
tools/               refresh_patches.sh -- regenerate and verify patches/
env/                 environment exports: generation and policy learning
docs/                deviations from the paper, known issues, git setup, IL pipeline
```

**Two environments, and only two.** `momasplat_gen` covers everything from raw capture to
generated demonstrations; `momasplat_il` trains policies on them. Their torch pins conflict —
Isaac Sim holds generation at `2.6.0+cu124`, the training repo pins `2.7.0` — so merging them
would mean relaxing one pin and re-validating both halves. We did not. See
[INSTALL.md](../INSTALL.md).

---

## Before you trust a result

Two habits that this project learned expensively, and that the paper's numbers depend on:

- **Look at the output, not only at the metric.** A fit once improved mask overlap from 0.36 to
  0.67 while the object slid sideways instead of being lifted. A median over frames where the
  object is visible cannot see an object that has left the frame.
- **Verify a placement against the recorded mask**, never against your own prediction. Render the
  object's mask and compare it to the segmentation mask: IoU plus centroid offset in pixels.
- **Calibrate any check on a case you already know is good, before you believe it on a new one.**
  A check that fires on everything and one that fires on nothing are the same failure, and you
  cannot tell which you have built from a single run. Two of this repository's checks only earn
  their keep because they were pinned this way: the object-size check scores the known-good real
  reconstruction at 6.3% of the scene and the suspect one at 0.13%, and `verify`'s threshold is
  set from the origin pose, which is independently verifiable against the recording. A check
  invented on the failing case alone has told us the wrong thing more than once.

`docs/DEVIATIONS.md` lists where this implementation knowingly differs from the paper, and why.
`docs/KNOWN_ISSUES.md` lists what is currently broken or unverified — read it before concluding
that a bad result is your data.
