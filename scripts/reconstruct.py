#!/usr/bin/env python
"""All six reconstruction stages behind one script. `--step all` runs them in order.

    conda activate momasplat_gen
    python scripts/reconstruct.py --domain scratch_sim --step all

There is one script per stage as well, and they are the same code:

    --step prep      scripts/preprocess.py     raw h5 -> frames + merged video
    --step segment   scripts/segment.py        GroundingDINO; STOPS for you to check
    --step track     scripts/track.py          SAM2 through every frame
    --step scene     scripts/scene_splat.py    scene COLMAP + 3DGS       (HOURS)
    --step poses     scripts/scene_poses.py    finish scene without retraining
    --step object    scripts/object_splat.py   object VGGT + Sim(3) + 3DGS

Each of those opens its --help with that stage's inputs, outputs and what to look at.

`--step all` stops at the segmentation check and tells you where to look; --assume-verified
walks through it for a tree you have already checked. --force removes a stage's outputs
before re-running, which you need whenever you change a config: the stages otherwise print
`[skip] all outputs already present` and keep the stale output.

This is a thin entry point: it runs the same code as `bin/momasplat reconstruct`, so there is ONE
implementation and the spellings cannot drift apart. `--help` lists every flag.

* Activate the environment first. A bare `python` on this box is the SYSTEM python 2.7,
  which cannot even parse this package. `bin/momasplat` resolves the interpreter itself if
  you would rather not activate anything.
"""
import sys

# Fail with a SENTENCE, not a traceback, when run by the wrong interpreter. Keep EVERYTHING
# above this guard plain ASCII and py2-parseable, or the file dies at PARSE time and the
# guard never runs -- which is what happened the first time these scripts were written.
if sys.version_info < (3, 8):
    sys.stderr.write(
        "\n  This needs the pipeline's python, not the system one.\n"
        "  You are running python %d.%d from %s\n\n"
        "      conda activate momasplat_gen\n"
        "      python %s --help\n\n"
        "  Or use the wrapper, which finds the environment itself:\n"
        "      bin/momasplat reconstruct --help\n\n"
        % (sys.version_info[0], sys.version_info[1], sys.executable, sys.argv[0]))
    raise SystemExit(2)

import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from momasplat.cli import main

if __name__ == "__main__":
    # argparse below prints only the flags. Lead with this file's own docstring, which is
    # where the inputs, the outputs and the thing to look at are written down.
    if "-h" in sys.argv[1:] or "--help" in sys.argv[1:]:
        sys.stdout.write((__doc__ or "").rstrip() + "\n\n" + "-" * 70 + "\n\n")
    sys.argv = [sys.argv[0], "reconstruct"] + sys.argv[1:]
    sys.exit(main())
