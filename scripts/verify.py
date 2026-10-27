#!/usr/bin/env python
"""Check a finished run for the two defects the origin pose cannot show.

    conda activate momasplat_gen
    python scripts/verify.py --run real_scratch_demo_59

At dx=dy=dyaw=0 a generated demo should reproduce the recording, which makes the
origin easy to check and easy to over-trust. Two defect classes are EXACTLY ZERO at the
origin and grow with the viewpoint change, so neither the origin nor coverage statistics
can see them.

INPUTS   runs/<run>/frames/<demo>/<pose>/ -- the compositor's own per-layer frames, which
         is why `save_frames` is on by default. It does NOT re-segment anything, and it
         does not use a colour detector: re-deriving this with one gave a confidently wrong
         answer twice.

LOOK AT  what it prints, in this order:
         1. the APPEARANCE line, origin vs the recording. ~1.0x and a small mean|diff|. If
            it says 0.3x the scene layer is broken and nothing below it means anything --
            this check exists because four black videos passed the coupling test.
         2. per-pose: the gap in pixels between the object and the nearest robot pixel,
            calibrated on the origin, with the robot's frame coverage beside it.
         3. above 1.4x the origin's coverage it refuses to give a verdict and says
            "CANNOT JUDGE -- the arm fills the frame; LOOK at it". That is a real answer:
            the metric is degenerate there, and it had passed two visibly broken poses at
            better scores than a good one before the guard existed.

** A number improving is not evidence the output is right. ** Watch a video too.

This is a thin entry point: it runs the same code as `bin/momasplat verify`, so there is ONE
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
        "      bin/momasplat verify --help\n\n"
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
    sys.argv = [sys.argv[0], "verify"] + sys.argv[1:]
    sys.exit(main())
