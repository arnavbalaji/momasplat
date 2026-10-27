#!/usr/bin/env python
"""Export a run's generated episodes as playable H.264 mp4.

    conda activate momasplat_gen
    python scripts/export_video.py --run real_scratch_demo_59

INPUTS   runs/<run>/h5_saved/*.h5, reading obs/tiago_head_image -- the COMPOSITED
         view. Note that runs/<run>/videos/*.mp4 is something else entirely: that is the
         Isaac render of the robot alone. Tell them apart in one glance -- a generated demo
         has a soft splat background and a sharp robot; if the background is crisp it is not
         a generated demo.

OUTPUTS  runs/<run>/demo_videos/*.mp4, h264 / yuv420p, no text burned in.

LOOK AT  the video. Does the gripper hold the object through the carry, or reach past it?
         Is the colour right -- warm where the recording is warm? Those two questions have
         each caught a bug that every metric in the pipeline reported as healthy.

** Always re-encode before sending anything on. OpenCV's default mp4v fourcc plays as a
  green screen in many players; this command writes h264. Check anything else with
  `ffprobe -select_streams v:0 -show_entries stream=codec_name` -- "mpeg4" means re-encode.

This is a thin entry point: it runs the same code as `bin/momasplat video`, so there is ONE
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
        "      bin/momasplat video --help\n\n"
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
    sys.argv = [sys.argv[0], "video"] + sys.argv[1:]
    sys.exit(main())
