#!/usr/bin/env python
"""Build the object's trajectory for one demo, and place the object model in the scene.

    conda activate momasplat_gen
    python scripts/object_poses.py --domain real --variant real_scratch --demo demo_59

Position comes from the support plane under the object (fitted from scene COLMAP
points) intersected with the ray through the recorded mask's bottom edge; rotation comes from
VGGT over the registered frames, SLERPed. It reads no ground truth and no gripper pose.

INPUTS   the object splat and its 6.3 Sim(3) from scripts/object_splat.py, the scene COLMAP
         model, the recorded SAM2 masks from scripts/track.py.

OUTPUTS  runs/obj_poses_anchorfree_<domain>_<variant>_<demo>.npz   the trajectory
         <...>/ckpts/<stem>_supportscale.pt    the model rescaled to the solved height
         <...>/placement_<domain>_<demo>.jpg   the overlay -- LOOK AT THIS

LOOK AT  **the placement overlay**: GREEN is the recorded mask, RED is the model as placed,
         outlines only. A scalar cannot tell you the model is sitting beside the object
         rather than on it; this can.
         Then the two numbers it prints:
           IoU against the RECORDED mask. 0.85 is good, ~0.5 is not shippable.
           the solved height H, in metres. Sanity-check it against the real object -- 20 cm
           is a milk bottle, 69 cm is not, and that check caught a real bug nobody had
           applied to the number the tool was already printing.
         If the IoU is middling, check the model's long axis against the scene vertical
         before touching the placement: a tilted model cannot be slid into agreement at any
         position, and only the first problem is placement's job.

TIME     ~1 min.

This is a thin entry point: it runs the same code as `bin/momasplat object-poses`, so there is ONE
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
        "      bin/momasplat object-poses --help\n\n"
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
    sys.argv = [sys.argv[0], "object-poses"] + sys.argv[1:]
    sys.exit(main())
