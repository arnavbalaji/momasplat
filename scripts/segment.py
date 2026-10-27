#!/usr/bin/env python
"""Step 1a -- GroundingDINO: find the object in each demo. STOPS for you to check.

    conda activate momasplat_gen
    python scripts/segment.py --domain scratch_sim

INPUTS   <input_dir>/il_frames_padded/ from scripts/preprocess.py, plus the text
         prompt in configs/recon_<domain>.yaml (e.g. "milk bottle").

OUTPUTS  <input_dir>/gsam_outputs/                     detection visualisations
         <input_dir>/il_frames_padded/start_clicks.json the seed points SAM2 will track

LOOK AT  the gsam_outputs images -- this is the one checkpoint that matters, because SAM2
         and every stage after it inherits these masks. The box must be on the object in
         every demo. The stage stops here on purpose and tells you the directory.
         Then run scripts/track.py. (--assume-verified walks through the pause for an
         unattended re-run of something you have already checked.)

TIME     ~10 min on a few demos.

This is a thin entry point: it runs the same code as
`bin/momasplat reconstruct --step segment`, so there is ONE implementation and the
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
        "      bin/momasplat reconstruct --step segment --help\n\n"
        % (sys.version_info[0], sys.version_info[1], sys.executable, sys.argv[0]))
    raise SystemExit(2)

import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from momasplat.cli import main

STEP = "segment"

if __name__ == "__main__":
    # argparse below prints the FULL reconstruct help, --step included, which would read as
    # an invitation to set it. Lead with this file's own docstring and say who owns --step.
    if "-h" in sys.argv[1:] or "--help" in sys.argv[1:]:
        sys.stdout.write((__doc__ or "").rstrip() + "\n\n" + "-" * 70 + "\n"
                         "The flags below are `momasplat reconstruct`'s. This script supplies\n"
                         "--step segment; the rest are yours.\n\n")
    # This script IS the step, so passing --step as well can only mean a mistake -- say so
    # rather than silently running a different stage than the filename promises.
    if "--step" in sys.argv:
        sys.exit("python scripts/segment.py already means `--step %s`; drop --step, or use\n"
                 "    python scripts/reconstruct.py --step <other>" % STEP)
    sys.argv = [sys.argv[0], "reconstruct", "--step", STEP] + sys.argv[1:]
    sys.exit(main())
