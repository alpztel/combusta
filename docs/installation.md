# Installation

Combusta requires Python 3.11 or later. It is published on [PyPI](https://pypi.org/project/combusta/):

```bash
python -m pip install combusta
combusta --help
```

NumPy, SciPy, pandas, and Matplotlib are installed with it. Combusta is tested on Linux and Windows.

## Upgrade

```bash
python -m pip install --upgrade combusta
```

While the version is 0.x, a minor release may change the public API. The [changelog](../CHANGELOG.md) lists such changes.

## Install from GitHub

A tagged release can be installed without PyPI:

```bash
python -m pip install "combusta @ git+https://github.com/alpztel/combusta.git@v0.6.0"
```

## Check the origin of a release

The wheel and the source distribution are built by the release workflow and attached to the [GitHub release](https://github.com/alpztel/combusta/releases). Their build provenance can be checked with the GitHub command-line tool:

```bash
gh attestation verify <file> --repo alpztel/combusta
```

## Development installation

[Contributing](../CONTRIBUTING.md#development-setup) describes the setup for working on Combusta itself.
