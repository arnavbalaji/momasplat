#!/usr/bin/env python
"""Step 0 -- unpack raw demos into per-frame images and one merged video.

    conda activate momasplat_gen
    python scripts/preprocess.py --domain scratch_sim

INPUTS   <input_dir>/../raw/demo_*.h5 and raw/metadata.json, as named by
         configs/recon_<domain>.yaml. metadata.json must tag every demo `nav` or `man`;
         an untagged demo silently defaults to `man` and the object stage then has no
         scale data. The stage prints `demo_8 (man)` per demo -- read those tags.

OUTPUTS  <input_dir>/il_frames_padded/<demo>/rgb/*.png   per-demo frames
         <input_dir>/merged.mp4                          every demo concatenated
         <input_dir>/shared_frames_merged/               that video re-extracted (what COLMAP sees)
         <input_dir>/global_start_end_frames.json        per-demo frame ranges

LOOK AT  one frame from il_frames_padded and check the COLOUR. Real h5 is BGR, sim is RGB,
         and `source_bgr` in the config decides. Wood should look warm, not cyan. A swap
         here is baked into the splat and every generated frame after it.

TIME     minutes.

This is a thin entry point: it runs the same code as
`bin/momasplat reconstruct --step prep`, so there is ONE implementation and the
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
        "      bin/momasplat reconstruct --step prep --help\n\n"
        % (sys.version_info[0], sys.version_info[1], sys.executable, sys.argv[0]))
    raise SystemExit(2)

import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from momasplat.cli import main

STEP = "prep"

if __name__ == "__main__":
    # argparse below prints the FULL reconstruct help, --step included, which would read as
    # an invitation to set it. Lead with this file's own docstring and say who owns --step.
    if "-h" in sys.argv[1:] or "--help" in sys.argv[1:]:
        sys.stdout.write((__doc__ or "").rstrip() + "\n\n" + "-" * 70 + "\n"
                         "The flags below are `momasplat reconstruct`'s. This script supplies\n"
                         "--step prep; the rest are yours.\n\n")
    # This script IS the step, so passing --step as well can only mean a mistake -- say so
    # rather than silently running a different stage than the filename promises.
    if "--step" in sys.argv:
        sys.exit("python scripts/preprocess.py already means `--step %s`; drop --step, or use\n"
                 "    python scripts/reconstruct.py --step <other>" % STEP)
    sys.argv = [sys.argv[0], "reconstruct", "--step", STEP] + sys.argv[1:]
    sys.exit(main())
