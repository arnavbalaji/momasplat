#!/usr/bin/env python
"""List the demos that can actually be generated, and why the others cannot.

    conda activate momasplat_gen
    python scripts/list_demos.py --domain real

Read-only. Start here: a demo without object poses makes generation print one quiet
line and exit 0 having produced nothing, so this is the cheapest way to find out what the
configured artefacts actually cover.

LOOK AT  the covered list. On sim the anchor-free object poses cover 24 of 90 demos; on real
         only demo_59 has poses at all. `demo_33`, the old default in many legacy configs,
         is NOT covered.

This is a thin entry point: it runs the same code as `bin/momasplat demos`, so there is ONE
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
        "      bin/momasplat demos --help\n\n"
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
    sys.argv = [sys.argv[0], "demos"] + sys.argv[1:]
    sys.exit(main())
