# Quickstart

This page takes a capture from raw recordings to a generated demonstration. It assumes
[Install](install.md) is done and the `momasplat_gen` environment activates.

Every command is `bin/momasplat <stage>`. The same commands run on simulated and real captures —
only `--domain` changes.

## Check the install

```bash
conda activate momasplat_gen
python install.py --check             # every component the pipeline imports
bin/momasplat --help                  # 10 stages
bin/momasplat demos --domain sim      # which demos can actually be generated, and why not
```

`demos` is worth reading before anything else: it reports which demonstrations have object
trajectories, and says plainly when a trajectory came from somewhere other than this pipeline.

## Reconstruct

Four stages, in order. The scene stage costs hours; the cheap stages before it are where
mistakes are easiest to catch, so run them one at a time the first time through.

```bash
bin/momasplat reconstruct --domain <config> --step prep      # raw h5 -> frames + merged video
bin/momasplat reconstruct --domain <config> --step segment   # GroundingDINO; stops for the mask check
bin/momasplat reconstruct --domain <config> --step track     # SAM-2 through every frame
bin/momasplat reconstruct --domain <config> --step scene     # scene COLMAP + 3DGS (hours; detach)
bin/momasplat scene-up    --domain <config>                  # scene vertical + metric scale (seconds)
bin/momasplat reconstruct --domain <config> --step object    # object VGGT + Sim(3) + 3DGS
```

!!! warning "`--step segment` stops on purpose"
    It writes the masks and waits, because SAM-2 and every stage after it inherit them. Look at
    the masks it names, then run `--step track`. `--assume-verified` walks through the gate for
    an unattended run.

!!! note "Run `scene-up` after every scene reconstruction"
    A new scene COLMAP is a new arbitrary gauge, so the `scene_up` and `scene_units_per_metre` in
    an existing config are stale even though nothing visible changed. The command derives both
    and **refuses rather than guessing** when its precondition fails.

Long stages must be detached, or they die with your shell:

```bash
setsid nohup bash -c 'bin/momasplat reconstruct --domain <config> --step scene --gpu 0' \
  > scene.log 2>&1 < /dev/null & disown
```

## Place the object

```bash
bin/momasplat bridge       --domain sim --variant <variant> --demo demo_8 --offset <N> --scale <u/m>
bin/momasplat object-poses --domain sim --variant <variant> --demo demo_8
```

`object-poses` prints the placement overlap against the recorded mask and writes an overlay
beside the object checkpoint — the recorded mask in green, the placed model in red, outlines
only. **Look at it.** An overlap figure cannot tell you the model is a spray of blobs; the
overlay shows it at a glance.

Then score the trajectory the way the compositor consumes it, across the whole episode:

```bash
python scripts/check_object_poses.py --domain sim --variant <variant> --demo demo_8 \
       --overlay traj.jpg
```

## Generate

```bash
bin/momasplat generate --domain sim --variant <variant> --demo demo_8 --samples 4 --gpu 0
bin/momasplat verify   --run <run_name>
bin/momasplat video    --run <run_name>
```

`generate` draws novel base poses, rejects the ones the arm cannot reach, renders the robot from
each, and composites the scene, object and robot layers. `verify` scores every pose against the
origin and refuses to judge the ones where the arm fills the frame. `video` exports H.264.

Expect roughly **one usable novel pose in three**. Sampling more and scoring them is cheaper and
more reliable than predicting which will be good.

## While a run is going

```bash
bin/momasplat status --run <run_name>       # a generation run
bin/momasplat status --recon <config>       # a reconstruction, and where the hours are going
bin/momasplat show   --domain sim --variant <variant>   # the fully resolved config
```

## What to read next

[Reproducing a capture](reproduce.md) walks the same path on your own data and names the number
to check at every stage, and what it means when that number is wrong.
