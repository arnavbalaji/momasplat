# Spec: stand up the imitation-learning training pipeline on your machine

**Goal.** Move training to your side so you can train and evaluate in the same loop instead of
waiting on a handoff. We keep generating MoMaSplat rollouts here and ship you the h5 files; you own
dataset assembly, training, checkpoint screening, and evaluation.

Everything below is what we actually ran, including the patches we had to make. Several of these
fixed **silent** failures — no exception, just wrong data or wrong results. Please apply them all
rather than discovering them again.

---

## 1. What you need

| thing | where it comes from |
|---|---|
| `imitation` training repo | `https://github.com/SateeshKumar21/imitation.git`, branch `main`. We are on commit `25218bf`. |
| `create_dataset.py`, `rename_h5_files.py` | the `pipeline-momasplat` repo (we ship you patched copies — see §3) |
| configs `frosting_A_diff_v2.py`, `frosting_B3_diff_v2.py` | shipped with this spec |
| `audit_policy.py` | shipped — simulator-free checkpoint screening, §6 |
| `policy_runner.py` | shipped — inference wrapper, already EMA-aware |
| the demo h5 files | we ship these; format in §2 |

## 2. Environment

```bash
conda create -n imitation python=3.10 && conda activate imitation
pip install -e /path/to/imitation
pip install diffusers==0.33.1
```

Versions we run (torch 2.x generally fine; these are what is verified):

| package | version |
|---|---|
| python | 3.10.20 |
| torch | 2.7.0+cu126 |
| torchvision | 0.22.0 |
| diffusers | **0.33.1** |
| numpy | 2.2.6 |
| h5py | 3.16.0 |
| wandb | 0.28.2 |

**Four environment fixes we needed** (all real failures, in the order we hit them):

1. `pip install "setuptools<81"` — wandb imports `pkg_resources`.
2. `pip install -U wandb` — wandb 0.13 uses `np.float_`, removed in numpy 2.
3. `pip install matplotlib` — used by the training-image visualiser.
4. **Patch `imitation/utils/log_utils.py`.** Upstream calls `wandb.init(resume=exp_name)`. wandb <0.14
   accepted an arbitrary string; wandb ≥0.15 validates `resume` against
   `{'allow','must','never','auto'}` and raises. Change to:
   ```python
   wandb.init(name=exp_name, resume="allow", project=project_name, config=filtered_config, dir=path, ...)
   ```
   Or just run with `WANDB_MODE=offline`, which is what we do.

**Fifth patch — `imitation/scripts/train.py`, torch.compile.** Upstream hard-codes
`torch.compile(..., mode='reduce-overhead')`, which enables CUDA graphs. CUDA graphs require that no
output tensor is held across iterations, and `bc_transformer.forward` holds one — so under torch 2.7
the **second** optimisation step dies with *"accessing tensor output of CUDAGraphs that has been
overwritten by a subsequent run"*. Note `TORCHINDUCTOR_CUDAGRAPHS=0` does **not** override an
explicit `mode=`. We made the mode selectable:

```python
_cm = os.environ.get("IMITATION_COMPILE_MODE", "default")
if _cm == "off":       pass                                            # eager
elif _cm == "default": self.model.compute_loss = torch.compile(self.model.compute_loss)
else:                  self.model.compute_loss = torch.compile(self.model.compute_loss, mode=_cm)
```

**Sixth patch — `imitation/models/image_nets.py`, pretrained encoder.** `ResNet18` hard-codes
`weights=None`. Our v2 configs need ImageNet init. Add an opt-in kwarg so existing configs are
unchanged:

```python
def __init__(self, input_channel=3, pretrained=False):
    net = vision_models.resnet18(
        weights=vision_models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
```

## 3. Building a dataset from h5 demos

Two steps. Both scripts are shipped **already patched** — details in §3.1 in case you re-pull them.

```bash
# 1. merge originals + generated into one numbered set
#    originals keep their names; generated are appended starting at demo_30
python rename_h5_files.py \
    --original_dir  /path/to/manip_frosting_h5 \
    --augmented_dir /path/to/generated_rollouts \
    --out_dir       /path/to/merged

# 2. preprocess into a single training file
python create_dataset.py --data_path /path/to/merged --save_path /path/to/processed
# -> /path/to/processed/data_0_to_<N>.h5
```

For the **baseline** dataset, skip step 1 and point `create_dataset.py` at the 30 original demos.

### 3.1 The two patches to `create_dataset.py` (both fixed SILENT failures)

**(a) Observation-schema mismatch.** Originally-collected demos carry
`obs/{base, base_velocity, scan, ...}` that generated rollouts do not. The stats loop read them
unguarded and crashed. Skip absent keys:

```python
for k in list(obs_list.keys()):
    if k not in f['obs']:
        obs_list.pop(k, None)
        continue
```

Dropping those keys is also **correct on the merits**, not just expedient:
- `base` is constant within a demo and differs between demos — it is effectively a **viewpoint
  label**, and feeding it would leak the viewpoint into a novel-viewpoint evaluation.
- `base_velocity` is identically zero → zero variance → divide-by-zero when normalising.

**(b) The `head_joints` attribute name.** MoMaSplat's writer stores `attrs['h5_head_joints']`;
`create_dataset.py` looked only for `attrs['head_joints']`. A missing `head_joints` is interpreted as
"this is a navigation demo", so `preprocess_demo` returned `None` and **every generated rollout was
silently dropped** — producing a "30 + N" dataset that actually contained only the 30 originals, with
no error. Accept both names:

```python
_hj_key = 'head_joints' if 'head_joints' in h5_file.attrs else (
          'h5_head_joints' if 'h5_head_joints' in h5_file.attrs else None)
```
and in the nav-demo check, treat `h5_head_joints` as present too.

**Gate before you trust any dataset:** print the demo count in the output file and confirm it equals
originals + generated. This one check has caught two silent failures for us.

### 3.2 Dataset contract

The output h5 has one group per demo under `data/`, each with:

| key | shape | notes |
|---|---|---|
| `obs/tiago_head_image` | (T, 224, 224, 3) uint8 | **RGB**, centre-cropped to 1080×1080 then resized |
| `obs/left` | (T, 8) | EE pose + gripper |
| `actions` | (T, 7) | 6-dim EE delta + 1 gripper |

Two things worth knowing:
- The image preprocessing is **centre-crop then resize**, not a plain resize. Crop-then-resize
  reproduces the training tensor exactly; a plain resize is off by ~28 in pixel values.
- The file also contains `target_object_pose` and `tray_pose` (simulator ground truth). **The
  training config must never feed these to the policy.** Ours doesn't — check any config you write.

## 4. Training

```bash
cd imitation/imitation
WANDB_MODE=offline CUDA_VISIBLE_DEVICES=0 \
python scripts/train.py --exp_name frosting_A_diff_v2 --config config/model/frosting_A_diff_v2.py
```

`--resume /path/to/weights_epN.pth` continues from a checkpoint.

Output lands in `<output_dir>/<exp_name>/`: `weights/weights_ep*.pth` (every 50 epochs),
`training_vis/`, `wandb/`.

**Set `output_dir` in the config** — ours points at our filesystem.

### The two configs

`frosting_A_diff_v2.py` (baseline) and `frosting_B3_diff_v2.py` (augmented) are **identical except
the data path**. Verify with `diff` before every comparison run — we do, every time. If you change a
hyperparameter, change it in both.

Key settings and why:

| setting | value | rationale |
|---|---|---|
| policy | DiffusionPolicy, DDIM, 50 steps | BC-Transformer+MDN collapsed to the mean trajectory (51% of demo travel, y sign flipped, 2% response to a 10 cm observation shift). Don't go back to it. |
| `use_ema` | **True** | standard for Diffusion Policy; see the checkpoint warning in §5 |
| `action_normalization_type` | `'bound'` | min-max to [-1,1]. Actions have std 0.0025 with 0.093 max = 37σ outliers, which is a bad target for gaussian normalisation. **The key is `'bound'`, singular — `'bounds'` raises.** |
| `obs_keys_to_normalize` | `{"left": 'gaussian'}` | the shipped config had `{}`, leaving `left` unnormalised — it's a world-frame position (~1.04, 0.59, 0.92) with only ~25 cm of variation, so a huge constant offset swamps a small signal |
| colour jitter `hue` | **0.05** | upstream 0.3 is a ±108° hue rotation that recolours the object arbitrarily. For a task defined by finding one specific object this attacks the main visual cue. |
| `backbone_kwargs` | `dict(pretrained=True)` | ImageNet init; 8.5k transitions is very little to learn an encoder from scratch |
| `num_epochs` | 2500 | see the note below |
| batch / optimiser | 32, AdamW 3e-4, wd 1e-4 | as upstream |

**On epochs — do not assume more is better.** Our training loss was *flat* by ep1500: the last 100
epochs changed it by ~0.1%. We use 2500 only because EMA weights lag the raw network. If you're
tempted to train longer to fix a bad policy, check the loss curve first — ours said the problem was
not undertraining.

**`val/total` is not a usable overfitting signal here.** It swings between 0.0008 and 0.0135
epoch-to-epoch and is often 20× *below* train loss, because the diffusion loss depends on which
random denoising timesteps got sampled. Don't read a trend into it.

Cost: ~6 h for 2500 epochs on one GPU (~2.7 GB VRAM).

## 5. ⚠ The EMA checkpoint trap — read before loading any checkpoint

With `use_ema=True`, inference reads `self.ema.averaged_model`. **Those weights are saved at the
checkpoint's top level under `"ema"`, NOT inside `state_dict`.** A loader that only calls
`load_state_dict(ck["state_dict"])` leaves the EMA network at its random initialisation and runs
inference on random weights — with no error.

Symptom, so you can recognise it: actions **100–1000× too large**, and wildly different run-to-run on
the *same* checkpoint. We measured 82.37 vs 0.0040 for the arm-delta norm on identical input,
~20,000×. We initially misread this as "training failed"; the trained weights were fine.

The shipped `policy_runner.py` handles it and sets a flag. **Always assert it:**

```python
pol = PolicyRunner(ckpt); assert pol.ema_restored
```

If you write your own loader:
```python
if getattr(self.policy, "use_ema", False) and ck.get("ema") is not None:
    self.policy.ema.averaged_model.load_state_dict(ck["ema"]["averaged_model"])
    self.policy.ema.optimization_step = ck["ema"].get("optimization_step", 0)
    self.policy.ema.decay            = ck["ema"].get("decay", 0.0)
```

## 6. Screen checkpoints without a simulator — `audit_policy.py`

```bash
python audit_policy.py <ckpt.pth> <dataset.h5> [demo_0,demo_2,demo_4]
```

Runs the policy teacher-forced on recorded observations, ~3 min, averaged over 3 torch seeds. Four
checks, each catching something per-step loss does not:

1. **Cumulative travel** — sums predicted deltas vs the demo's. A small systematic bias is invisible
   per-step but destroys the trajectory once integrated. Reports **per-axis**, which catches sign flips.
2. **Phase motion ratio** — stillness ≈1.0 with motion <0.3 is the regression-to-the-mean signature.
3. **Input sensitivity** — displace `obs/left`, black out the image. No response means the policy is
   running open-loop off the phase and cannot recover from any deviation.
4. **Gripper tracking** — does the close get predicted at the right timestep.

Usable ≈ travel **90–120%** and worst moving-phase ratio **>0.7**.

**Two lessons from our own use of it, both of which cost us hours:**
- **Always average over seeds.** Diffusion samples; the same checkpoint gave us 269% / 552% / 536%
  on three seeds. We drew two confident conclusions from single-seed readings and both were noise.
- **It is teacher-forced, so it cannot see the failure that matters.** It proves known failure modes
  are absent; it does not predict closed-loop success. Our policies scored a clean 101–105% on
  training views and still failed in closed loop. When we re-ran it on **held-out novel-viewpoint**
  images, both dropped sharply (moving-phase 0.52 and 0.76). If you want an offline signal that
  correlates with closed loop, audit on held-out viewpoints, not training ones.

## 7. What we currently believe the problem is

Sharing this so you're not re-deriving it. The failure is **the reach, not the grasp** — we verified
the gripper fires correctly under teacher forcing (t=133 vs the demo's t=133, 0.759 vs 0.763).

The likely cause is **training-data diversity, not quantity**: the bottle sits within ~1 cm of the
same spot in all 30 demos, across only 3 base poses. The policy never had to *find* the object, so it
could memorise one trajectory and be right every time in training — and it has essentially no signal
for "what to do when you are off-target", which is exactly what closed-loop control requires. That is
also why teacher-forced audits look good while closed loop fails: teacher-forcing never tests recovery.

MoMaSplat generation adds **viewpoint** diversity. It does **not** add object-position diversity —
worth being explicit about, since it bounds what the current A/B experiment can show.

## 8. Suggested first run to prove the setup

1. Build the baseline dataset from the 30 originals; confirm 30 demos in the output file.
2. Train `frosting_A_diff_v2` for ~100 epochs and confirm the loss falls.
3. Run `audit_policy.py` on that checkpoint — expect it to fail (undertrained, actions far too
   large), which confirms the audit is wired correctly and reading real weights.
4. Load a checkpoint through `policy_runner.py` and assert `ema_restored`.

Once those four pass, the pipeline is yours end to end.
