# Installation

anywatch requires Python 3.10 or newer.

## From PyPI

```bash
pip install anywatch
```

The runtime dependencies are NumPy and Jinja2.

## From source

```bash
git clone https://github.com/yunusimanov/anywatch.git
cd anywatch
pip install -e ".[dev]"
```

The optional dependency groups are:

| Group | Contents |
| --- | --- |
| `test` | pytest and pytest-cov |
| `lint` | ruff and mypy |
| `docs` | MkDocs, Material theme and mkdocstrings |
| `dev` | all of the above plus nox and pre-commit |

## Checking the installation

```bash
python -c "import anywatch; print(anywatch.__version__)"
anywatch --version
```
