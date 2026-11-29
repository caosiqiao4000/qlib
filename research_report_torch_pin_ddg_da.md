# Why `pip install -r requirements.txt` Fails for DDG-DA, and How It Was Fixed

## Executive Summary

The failure is not a network or index problem: the DDG-DA `requirements.txt` pinned `torch==1.10.0`, a release that only ships wheels for CPython 3.6-3.9. The active `qlib` conda environment runs Python 3.12.15, so pip can only see torch 2.2.0 and newer, which is exactly the range it printed in the error. The dependency was relaxed to `torch>=2.2`, and `pip install -r requirements.txt` now resolves successfully in the same environment. The environment already contains `torch==2.15.0+cpu`, and a complete DDG-DA rolling run had already finished on that build, so no downgrade or code change is needed.

## Background

`examples/benchmarks_dynamic/DDG-DA` is the dynamic-benchmark contribution that runs a rolling DDG-DA experiment on top of the baseline Linear/Alpha158 and LightGBM/Alpha158 workflows. Its only declared extra dependency is PyTorch, because the meta-model layer is implemented with `torch`.

The chain is short and unambiguous: [workflow.py](file:///f:/treaWorkSpace/Qlib/examples/benchmarks_dynamic/DDG-DA/workflow.py) instantiates `DDGDA` from [ddgda.py](file:///f:/treaWorkSpace/Qlib/qlib/contrib/rolling/ddgda.py), which calls `MetaModelDS` in [model.py](file:///f:/treaWorkSpace/Qlib/qlib/contrib/meta/data_selection/model.py). That module does `import torch` and `from torch import nn, optim` at module scope, and the network in [net.py](file:///f:/treaWorkSpace/Qlib/qlib/contrib/meta/data_selection/net.py) builds `nn.Parameter` tensors and computes weights with `torch.exp`, `torch.tanh` and `torch.inverse`. So torch is genuinely required, and removing the requirement line would be the wrong fix. The README's requirements section confirms the intent ("Pytorch with CPU & RAM will be enough for this example"), i.e. a CPU-only build is sufficient.

## Root Cause Analysis

Three facts lock the diagnosis in place.

First, the interpreter actually running the install is Python 3.12. The `(qlib)` prompt prefix corresponds to `D:\ProgramData\miniconda3\envs\qlib`, whose interpreter reports Python 3.12.15. A separate standalone environment exists inside the repository at `f:\treaWorkSpace\Qlib\.conda`, and it is Python 3.15.2 with an almost empty site-packages (only pip, setuptools, packaging, ruamel.yaml, setuptools-scm and vcs-versioning), so it is not the environment that produced the error.

Second, the published wheel matrix rules out the pin. Querying the PyPI JSON API for the relevant releases gives:

| torch release | CPython tags with wheels | win_amd64 wheels |
| --- | --- | --- |
| 1.10.0 | cp36, cp37, cp38, cp39 | 4 |
| 2.2.0 | cp38, cp39, cp310, cp311, cp312 | 5 |
| 2.4.1 | cp38, cp39, cp310, cp311, cp312 | 5 |
| 2.15.0 | cp311, cp312, cp313, cp314, cp315 | 7 |

There is no `cp312` file for 1.10.0, and 2.2.0 is the first release that offers one on Windows. `pip index versions torch` in the `qlib` environment therefore reports exactly `2.2.0 ... 2.15.0` and calls out `INSTALLED: 2.15.0+cpu`. The error message the user saw is the literal consequence of this intersection, not a transient mirror issue.

Third, the version already installed is both newer and proven. `MetaModelDS` imports cleanly under torch 2.15.0+cpu, and `.local_bin/ddgda_run1.log` records a full DDG-DA run on 2026-11-28 that was launched with `D:\ProgramData\miniconda3\envs\qlib\python.exe`, trained the meta model, executed the rolling evaluation and printed the final risk analysis, including `Rank IC 0.1101`, `Rank ICIR 0.670`, and an excess return without cost with annualized return `0.1251` and information ratio `1.8844`. The deep-learning code path is therefore already validated on the 2.x line; the pin is simply stale relative to the repository's Python version.

## Resolution Applied

[requirements.txt](file:///f:/treaWorkSpace/Qlib/examples/benchmarks_dynamic/DDG-DA/requirements.txt) now reads:

```text
# DDG-DA only needs CPU PyTorch (see "Requirements" in README.md).
# The legacy pin `torch==1.10.0` has no wheels for Python 3.10+; on Python 3.12/3.13
# the oldest available build is 2.2.0, so use a floor instead of an exact pin.
torch>=2.2
```

Re-running `python -m pip install -r requirements.txt` from `examples/benchmarks_dynamic/DDG-DA` in the `qlib` environment now returns `Requirement already satisfied: torch>=2.2 ... (2.15.0+cpu)` and completes with exit code 0. If a fresh environment must be provisioned, the smallest deterministic command is `pip install torch --index-url https://download.pytorch.org/whl/cpu` followed by the requirements file; on Windows the default PyPI wheel is already CPU-only, so the extra index is only meaningful on Linux where the default wheel pulls CUDA libraries.

## Caveats Worth Knowing

A floor of `2.2` is the right compromise here: it is the oldest release with a CPython 3.12 wheel, and the whole meta-model path uses only stable tensor APIs (`torch.dot`, `torch.exp`, `torch.tanh`, `torch.inverse`, `torch.set_grad_enabled`, `nn.MSELoss`, `optim.Adam`), none of which were removed in 2.x. If the repository's standalone `.conda` interpreter (Python 3.15) is ever used instead, the floor must move to `torch>=2.15`, since 3.15 wheels only exist from that release onward.

Two incidental observations are worth recording but were left untouched. First, [utils.py](file:///f:/treaWorkSpace/Qlib/qlib/contrib/meta/data_selection/utils.py) contains a leftover `__import__("ipdb").set_trace()` immediately before `raise ValueError("No enough data for calculating IC")` in `ICLoss`; that branch only fires when every trading day is skipped, but if it fires it raises `ModuleNotFoundError` for `ipdb` instead of the intended `ValueError`, which would bypass the `except ValueError` guard in `MetaModelDS.run_epoch`. Second, the GitHub-hosted original of this requirements file is still pinned at 1.10.0, so any future rebase or pull from upstream will reintroduce the same failure unless the local change is preserved.

## Conclusion

The install failed because an exact pin from the Python 3.9 era was combined with a Python 3.12 interpreter; pip had no candidate to offer, and the versions it listed were the proof rather than the cause. Relaxing the pin to `torch>=2.2` makes the command succeed immediately against the already installed `torch 2.15.0+cpu`, which has previously completed the full DDG-DA rolling benchmark in this repository.

## References

1. [examples/benchmarks_dynamic/DDG-DA/requirements.txt](file:///f:/treaWorkSpace/Qlib/examples/benchmarks_dynamic/DDG-DA/requirements.txt)
2. [examples/benchmarks_dynamic/DDG-DA/README.md](file:///f:/treaWorkSpace/Qlib/examples/benchmarks_dynamic/DDG-DA/README.md)
3. [qlib/contrib/rolling/ddgda.py](file:///f:/treaWorkSpace/Qlib/qlib/contrib/rolling/ddgda.py)
4. [qlib/contrib/meta/data_selection/model.py](file:///f:/treaWorkSpace/Qlib/qlib/contrib/meta/data_selection/model.py)
5. [qlib/contrib/meta/data_selection/net.py](file:///f:/treaWorkSpace/Qlib/qlib/contrib/meta/data_selection/net.py)
6. [qlib/contrib/meta/data_selection/utils.py](file:///f:/treaWorkSpace/Qlib/qlib/contrib/meta/data_selection/utils.py)
7. [PyPI JSON API - torch 1.10.0](https://pypi.org/pypi/torch/1.10.0/json)
8. [PyPI JSON API - torch 2.2.0](https://pypi.org/pypi/torch/2.2.0/json)
9. [PyPI JSON API - torch 2.15.0](https://pypi.org/pypi/torch/2.15.0/json)
10. [PyTorch CPU wheel index](https://download.pytorch.org/whl/cpu)
