#!/usr/bin/env python
"""Generate the novel-viewpoint demos. This is the output of the whole pipeline.

    conda activate momasplat_gen
    python scripts/generate.py --domain real --variant real_scratch --demo demo_59 --samples 3

INPUTS   everything reconstruction produced, named by configs/<domain>.yaml (plus a
         --variant layer). `python scripts/show_config.py --domain real --variant X` prints
         the resolved paths, and generation pre-flights them and lists ALL that are missing.
         It needs, per demo: the scene splat, the object splat, scene_poses_full_<demo>.npz,
         the odometry->scene Sim(3) from scripts/fit_bridge.py, and the object trajectory
         from scripts/object_poses.py.

OUTPUTS  runs/<run>/h5_saved/*.h5          the generated demos (obs/tiago_head_image is the
                                           composited view; this IS the deliverable)
         runs/<run>/demo_videos/*.mp4      after scripts/export_video.py
         runs/<run>/frames/<demo>/<pose>/  per-layer frames, which verify reads
         runs/<run>/rendered_robot/        the Isaac robot layer alone
         runs/<run>/visualizations/        the centroid overlay -- look at this one
         runs/<run>/logs/                  the IK log
         runs/<run>/config.yaml            exactly what this run read

LOOK AT  while it runs:
           [REJ-STATS] draws=N accepted=M   the sampler being selective, not 0 or 100%
           each pose reporting REACH with uv=(~960,540), i.e. the object near frame centre
           NO [QC-REJECT] lines -- those delete finished episodes
         afterwards: visualizations/<demo>_centroid_vis.png, which should put the marker on
         the object. Then scripts/verify.py, then watch a video.

TIME     ~15 min per accepted pose. `--samples 1` is the ORIGIN pose only, which is the
         cheapest honest test: at dx=dy=dyaw=0 the output should reproduce the recording.

This is a thin entry point: it runs the same code as `bin/momasplat generate`, so there is ONE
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
        "      bin/momasplat generate --help\n\n"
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
    sys.argv = [sys.argv[0], "generate"] + sys.argv[1:]
    sys.exit(main())
