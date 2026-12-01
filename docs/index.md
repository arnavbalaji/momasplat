# Home

<p align="center">
  <img src="assets/images/momasplat_logo.png" alt="MoMaSplat" width="300"/>
</p>

MoMaSplat generates new robot manipulation demonstrations from ones you already have, seen from
**camera viewpoints that were never recorded**. The scene and the manipulated object are
reconstructed as 3D Gaussian splats, the robot is re-rendered in simulation from a new base pose,
and the three layers are composited into a new demonstration.

Visuomotor policies trained by imitation are highly sensitive to camera viewpoint, and a mobile
manipulator's camera moves with its base. MoMaSplat turns one recorded demonstration into many,
each from a base pose the robot never actually occupied — including the dynamic object
interaction, not just a static background.

## Documentation

- [Install](install.md) — the two conda environments, step by step
- [Quickstart](quickstart.md) — reconstruct a capture and generate your first demonstration
- [Pipeline](pipeline.md) — every stage, what it reads and writes, and every configuration key
- [Reproducing a capture](reproduce.md) — raw recordings to generated demos on **your own data**, with the number to check at each stage
- [Policy learning](policy-learning.md) — training on the generated demonstrations
- [Deviations from the paper](deviations.md) — where the code and the paper differ, and why
- [Troubleshooting](troubleshooting.md) — what goes wrong, how to recognise it, and what to do

## Key Features

- **One pipeline, both domains.** Simulated and real captures run the same stages with the same
  commands; only the configuration differs.
- **Novel base poses, not just novel cameras.** The robot is re-rendered by inverse kinematics
  from the new base pose, so the arm is physically consistent with where it is standing.
- **The moving object is carried too.** The object's trajectory is reconstructed and replayed in
  the world frame, so the grasp and the carry survive the viewpoint change.
- **No ground-truth object poses.** Object placement comes from mask-ray triangulation and a
  support-plane constraint; robot proprioception is used, simulator object state is not.
- **Every stage reports its own quality**, and refuses rather than guessing when an input cannot
  support a trustworthy answer.
