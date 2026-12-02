#!/usr/bin/env python3
"""Install MoMaSplat into the active conda environment.

    python install.py --check     what is missing, and why it matters
    python install.py --dry-run   print every command, run none of them
    python install.py             install it
    python install.py --il        the policy-learning environment instead

This file is deliberately plain: it must PARSE under Python 2, because on many machines a bare
`python` still is Python 2, and Python 2 compiles a whole module before running any of it -- so
a version check inside the real code could never run. It would fail with a bare SyntaxError
pointing at an f-string, which tells a reader nothing. The implementation lives in
tools/_install_impl.py and is imported only after the version is known to be acceptable.
"""
import os
import sys

if sys.version_info[:2] < (3, 8):
    sys.stderr.write(
        "\n"
        "install.py needs Python 3.8 or newer; this interpreter is %s.\n"
        "\n"
        "  On many machines a bare `python` is still Python 2. Try:\n"
        "      python3 install.py %s\n"
        "\n"
        "  Or activate the environment first:\n"
        "      conda activate %s\n"
        "\n" % (sys.version.split()[0], " ".join(sys.argv[1:]),
                 os.environ.get("MOMASPLAT_ENV") or "momasplat_gen"))
    raise SystemExit(1)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools"))
import _install_impl  # noqa: E402

raise SystemExit(_install_impl.main())
