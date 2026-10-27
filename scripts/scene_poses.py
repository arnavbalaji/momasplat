#!/usr/bin/env python
"""Step 2b -- finish the scene step's post-training work without retraining the splat.

    conda activate momasplat_gen
    python scripts/scene_poses.py --domain scratch_sim

This is not a pipeline stage. It is the tail of scripts/scene_splat.py, exposed on
its own, because that stage used to be all-or-nothing: it would train a perfect splat for
7 hours and then exit non-zero in a post-processing script, and re-running meant training
again from zero.

INPUTS   an existing <input_dir>/gsplat_scene/checkpoint-*/ and scene_colmap model.

OUTPUTS  <input_dir>/scene_poses_full_<demo>.npz   per-demo camera track
         <input_dir>/scene_colmap/scene_poses_interpolated.npz

LOOK AT  the per-demo frame counts it prints. A parked-base manipulation demo correctly
         gets ONE registered pose repeated; a navigation clip gets dozens.

TIME     minutes.

This is a thin entry point: it runs the same code as
`bin/momasplat reconstruct --step poses`, so there is ONE implementation and the
spellings cannot drift apart. Every flag that command takes works here, except --step,
which this script supplies. `--help` lists them.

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
        "      bin/momasplat reconstruct --step poses --help\n\n"
        % (sys.version_info[0], sys.version_info[1], sys.executable, sys.argv[0]))
    raise SystemExit(2)

import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from momasplat.cli import main

STEP = "poses"

if __name__ == "__main__":
    # argparse below prints the FULL reconstruct help, --step included, which would read as
    # an invitation to set it. Lead with this file's own docstring and say who owns --step.
    if "-h" in sys.argv[1:] or "--help" in sys.argv[1:]:
        sys.stdout.write((__doc__ or "").rstrip() + "\n\n" + "-" * 70 + "\n"
                         "The flags below are `momasplat reconstruct`'s. This script supplies\n"
                         "--step poses; the rest are yours.\n\n")
    # This script IS the step, so passing --step as well can only mean a mistake -- say so
    # rather than silently running a different stage than the filename promises.
    if "--step" in sys.argv:
        sys.exit("python scripts/scene_poses.py already means `--step %s`; drop --step, or use\n"
                 "    python scripts/reconstruct.py --step <other>" % STEP)
    sys.argv = [sys.argv[0], "reconstruct", "--step", STEP] + sys.argv[1:]
    sys.exit(main())
