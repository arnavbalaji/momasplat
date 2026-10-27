#!/usr/bin/env python
"""Print the fully resolved config a run will read -- every path, after all layers are merged.

    conda activate momasplat_gen
    python scripts/show_config.py --domain real --variant real_scratch

Read-only, and the first thing to run when a command reads something you did not
expect. Configuration is four layers: configs/base.yaml, then configs/<domain>.yaml, then
the --variant layer, then anything you passed with --set. This prints the result.

LOOK AT  the four output path keys, which are all derived from one run name so they cannot
         disagree, and the artefact paths -- `scene_checkpoint`, `object_ckpt`,
         `object_poses`, `sim3_json`, `scene_poses`. A run that reads a path from a
         DIFFERENT reconstruction is the single most expensive mistake available here, and
         it has happened: a Sim(3) fitted on one demo, used on another, put the object 5 m
         from where it was.

** Pass --variant. The command whose whole job is to tell you what a run will read used to
  ignore it, which made it blind to exactly the layer you cannot otherwise see.

This is a thin entry point: it runs the same code as `bin/momasplat show`, so there is ONE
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
        "      bin/momasplat show --help\n\n"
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
    sys.argv = [sys.argv[0], "show"] + sys.argv[1:]
    sys.exit(main())
