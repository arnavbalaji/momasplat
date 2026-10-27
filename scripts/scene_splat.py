#!/usr/bin/env python
"""Step 2 -- the SCENE: COLMAP over the whole capture, then a 3D Gaussian splat.

    conda activate momasplat_gen
    python scripts/scene_splat.py --domain scratch_sim

INPUTS   <input_dir>/shared_frames_merged/ (from preprocess) -- ALL of it. More
         navigation footage is strictly better here: 344 -> 1895 images took the sim
         capture's eval PSNR from 20.58 to 28.76.
         ** This is the opposite of what the object stage wants. See scripts/object_splat.py. **

OUTPUTS  <input_dir>/scene_colmap/colmap/sparse/0/     the camera poses
         <input_dir>/gsplat_scene/checkpoint-<N>/      the splat
         <input_dir>/scene_poses_full_<demo>.npz       per-demo camera track (generation reads this)

LOOK AT  the registered-image count COLMAP reports, and the eval PSNR at the end. COLMAP
         writes several models and numbers them by DISCOVERY order, not quality -- the
         pipeline promotes the biggest one and says which, so read that line.

TIME     HOURS. ~7 h on a 4-demo subset, ~16 h on a full capture. Run it detached:
           setsid nohup bash -c 'python scripts/scene_splat.py --domain <d> --gpu N > scene.log 2>&1' < /dev/null & disown

** If this ends rc=1 AFTER the splat trained, do NOT re-run it. ** The failure is then in
the post-training work, and scripts/scene_poses.py finishes that in minutes. The stage says
which half failed.

This is a thin entry point: it runs the same code as
`bin/momasplat reconstruct --step scene`, so there is ONE implementation and the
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
        "      bin/momasplat reconstruct --step scene --help\n\n"
        % (sys.version_info[0], sys.version_info[1], sys.executable, sys.argv[0]))
    raise SystemExit(2)

import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from momasplat.cli import main

STEP = "scene"

if __name__ == "__main__":
    # argparse below prints the FULL reconstruct help, --step included, which would read as
    # an invitation to set it. Lead with this file's own docstring and say who owns --step.
    if "-h" in sys.argv[1:] or "--help" in sys.argv[1:]:
        sys.stdout.write((__doc__ or "").rstrip() + "\n\n" + "-" * 70 + "\n"
                         "The flags below are `momasplat reconstruct`'s. This script supplies\n"
                         "--step scene; the rest are yours.\n\n")
    # This script IS the step, so passing --step as well can only mean a mistake -- say so
    # rather than silently running a different stage than the filename promises.
    if "--step" in sys.argv:
        sys.exit("python scripts/scene_splat.py already means `--step %s`; drop --step, or use\n"
                 "    python scripts/reconstruct.py --step <other>" % STEP)
    sys.argv = [sys.argv[0], "reconstruct", "--step", STEP] + sys.argv[1:]
    sys.exit(main())
