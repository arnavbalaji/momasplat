# Installation

Installation now lives in the documentation, so there is one copy rather than two that drift:

**[docs/install.md](docs/install.md)** — or, rendered, the **Install** page of the
[documentation site](https://arnavbalaji.github.io/momasplat/).

Build the docs locally with:

```bash
python -m venv /tmp/momasplat-docs && . /tmp/momasplat-docs/bin/activate
pip install -r env/requirements-docs.txt
mkdocs serve
```

Install those in a throwaway environment, not in `momasplat_gen`: mkdocs pulls jinja2 and
markdown versions that would be upgraded inside the environment the pipeline runs from.
