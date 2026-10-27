#!/usr/bin/env python
"""Report the intermediate results of a generation run, or of a reconstruction tree.

    conda activate momasplat_gen
    python scripts/status.py --run real_scratch_demo_59        # or: --recon scratch_sim

Read-only, and safe to run from another shell while the job is going. It reads the
files on disk rather than parsing logs, so it is equally valid during a run and long after.

    --run <name>     a generation run: accepted poses, frames rendered, episodes written
    --recon <config> a reconstruction tree: COLMAP image and point counts, the newest splat
                     checkpoint, how many frames the object BA registered, and how many
                     cameras agree with the 6.3 Sim(3)

LOOK AT  --recon is where the hours go, and it is the answer to "is this still working or
         has it quietly stalled". A flat COLMAP registration count is not a stall: the
         mapper logs nothing at all during global bundle adjustment, which runs for minutes.

This is a thin entry point: it runs the same code as `bin/momasplat status`, so there is ONE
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
        "      bin/momasplat status --help\n\n"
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
    sys.argv = [sys.argv[0], "status"] + sys.argv[1:]
    sys.exit(main())
