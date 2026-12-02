# Quickstart

From raw recordings to a generated demonstration. Assumes [Install](install.md) is done.

## 1. Check the install

```bash
conda activate momasplat_gen
export PATH="$PWD/bin:$PATH"       # once, from the repository root

momasplat check                    # is anything missing, and what for
export MOMASPLAT_ROOT=/path/to/your/data
```

`MOMASPLAT_ROOT` is where captures and run outputs live. Every config inherits it.

!!! note "`momasplat demos` comes later"
    It lists the demos that have an object trajectory, so it needs a finished reconstruction —
    the shipped configs name ours, not yours. Run it after the object stage; it will tell you so if
    you run it before.

## 2. Stage the capture

Two things go in `$MOMASPLAT_ROOT/runs/<name>/raw/` — the recordings as `demo_*.h5` (symlinks are
fine) and a `metadata.json` saying which are navigation clips:

```json
{"demos": {"demo_0": {"task_type": "nav"}, "demo_1": {"task_type": "man"}},
 "nav": ["demo_0"], "man": ["demo_1"]}
```

Both schemas, because different stages read different ones. Navigation demos are not optional:
the object stage needs them for scale and the object-to-scene bridge needs them for shared
cameras. `prep` refuses and says so if either is missing.

Then copy a `configs/recon_*.yaml` for your capture. Six keys are yours, and three of them
produce a wrong result rather than an error if left at someone else's values:

| key | |
|---|---|
| `raw_h5`, `input_dir` | where the capture is and where prep writes |
| `domain` | `sim` or `real` |
| **`class_name`** | the text prompt GroundingDINO segments with — `"milk bottle"` here |
| **`source_bgr`** | `true` for real recordings, `false` for simulated. Wrong, and red and blue swap through every stage |
| **`intrinsics`** | your camera. A focal 3% off cost this project 4.9 dB of scene quality and 16 hours of training |

Stage manipulation demos **across viewpoints** — a capture sampled from one parked position
gives an object model with no angular baseline, whatever else you do.

## 3. Reconstruct the capture

Once per capture. The scene stage takes hours — run it detached.

```bash
momasplat reconstruct --domain <config> --step prep
momasplat reconstruct --domain <config> --step segment    # stops; look at the masks
momasplat reconstruct --domain <config> --step track
momasplat reconstruct --domain <config> --step scene --gpu 0
momasplat scene-up    --domain <config>                   # paste its two values into the config
momasplat reconstruct --domain <config> --step object
```

## 4. Place the object

```bash
momasplat bridge       --domain sim --demo demo_8 --offset <N> --scale <u/m>
momasplat object-poses --domain sim --demo demo_8
```

`object-poses` prints an overlap score and writes an overlay — recorded mask green, placed model
red. Look at it before going further.

## 5. Generate

```bash
momasplat generate --domain sim --demo demo_8 --samples 4 --gpu 0
momasplat verify   --run <run_name>
momasplat video    --run <run_name>
```

Expect roughly **one usable novel viewpoint in three**. Sampling more and scoring them is more
reliable than predicting which will be good.

## What to check as you go

| after | check |
|---|---|
| segment | the masks — everything downstream inherits them |
| scene | the splat is not opacity-collapsed (generation refuses one that is) |
| scene-up | it did not refuse; if it did, your COLMAP camera is wrong |
| object-poses | the overlap score, and the overlay image |
| generate | `verify`'s three gates, then watch one video |

[Pipeline](pipeline.md) has every command and what each stage writes.
