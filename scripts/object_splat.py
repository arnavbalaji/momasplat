#!/usr/bin/env python
"""Step 3 -- the OBJECT: VGGT/COLMAP over close-up frames, aligned to the scene, then a splat.

    conda activate momasplat_gen
    python scripts/object_splat.py --domain scratch_sim

INPUTS   <input_dir>/il_frames_padded/<demo>/images_rgba_0/ (from track.py) and the
         scene model from scene_splat.py.
         ** Wants the OPPOSITE staging from the scene stage: a few demos with close-up
         manipulation frames, not the whole capture. ** The 400-frame budget is shared, so
         pooling 15 clips starved one demo down to 1 usable frame where 4 demos gave 27.
         `nav_all_clips` and MOMA_NAV_BUDGET_FRAC control that split.

OUTPUTS  <input_dir>/filtered_obj_*/                      the frames it chose
         <input_dir>/object_gsplat_results_*/ckpts/*.pt   the object model
         <input_dir>/object_gsplat_results_*/sim3_results/ the object->scene alignment (paper 6.3)

LOOK AT  the Sim(3) line: `N of M RANSAC inliers`. 31/31 is healthy; 1/7 means the
         transform is UNFITTED, not merely mis-scaled, and the stage now flags it by
         comparing the aligned object's size against the scene's. A graspable object should
         be a few percent of the scene; 0.1% is wrong.
         Then viz_alignment.html in sim3_results -- the only picture of that alignment.

TIME     ~1-2 h.

After this, scripts/object_poses.py builds the object's trajectory and reports the one
number that propagates: silhouette IoU against the RECORDED mask.

This is a thin entry point: it runs the same code as
`bin/momasplat reconstruct --step object`, so there is ONE implementation and the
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
        "      bin/momasplat reconstruct --step object --help\n\n"
        % (sys.version_info[0], sys.version_info[1], sys.executable, sys.argv[0]))
    raise SystemExit(2)

import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from momasplat.cli import main

STEP = "object"

if __name__ == "__main__":
    # argparse below prints the FULL reconstruct help, --step included, which would read as
    # an invitation to set it. Lead with this file's own docstring and say who owns --step.
    if "-h" in sys.argv[1:] or "--help" in sys.argv[1:]:
        sys.stdout.write((__doc__ or "").rstrip() + "\n\n" + "-" * 70 + "\n"
                         "The flags below are `momasplat reconstruct`'s. This script supplies\n"
                         "--step object; the rest are yours.\n\n")
    # This script IS the step, so passing --step as well can only mean a mistake -- say so
    # rather than silently running a different stage than the filename promises.
    if "--step" in sys.argv:
        sys.exit("python scripts/object_splat.py already means `--step %s`; drop --step, or use\n"
                 "    python scripts/reconstruct.py --step <other>" % STEP)
    sys.argv = [sys.argv[0], "reconstruct", "--step", STEP] + sys.argv[1:]
    sys.exit(main())
