# Installing Qlib from Source on This Windows Machine: What `pip install .` Actually Requires

## Executive Summary

The README line `pip install .  # pip install -e .[dev] is recommended for development` cannot complete in this repository as-is. The Python-level requirements are already satisfied in the working `qlib` conda environment (Python 3.12.15, numpy 2.5.4, pandas 3.1.0, plus the `dev` extra packages), but the build fails at the Cython step with `error: Microsoft Visual C++ 14.0 or greater is required`, because `setup.py` compiles two C++ extensions and no MSVC toolchain, Windows SDK, or alternative compiler exists on this machine. Qlib itself is nevertheless fully usable today from the source tree, because the prebuilt `cp312` extension binaries in `qlib/data/_libs/` match the Python 3.12 interpreter and load correctly.

## Background and Context

The README's source-install section (README.md, around line 218-226) asks users to install `numpy` and upgrade `cython`, clone the repository, then run either `pip install .` (a regular wheel install that copies the package into site-packages) or the recommended `pip install -e .[dev]` (an editable install that keeps the package pointing at the working tree, with development extras). The developer guide at `docs/developer/code_standard_and_dev_guide.rst` explains why editable mode matters: "you often want make changes to Qlib and hope it would reflect directly in your environment without reinstalling it," and the `[dev]` option pulls in packages such as pytest and sphinx. That same guide follows the install with `pre-commit install` so black and flake8 run on every commit.

In `pyproject.toml`, the `dev` extra is deliberately small — pytest, statsmodels, and `tomli` only for Python below 3.11 (lines 62-67). The console entry point `qrun = qlib.cli.run:run` is declared at lines 127-128, which is the main practical thing a real install adds. `setup.py` (25 lines) declares exactly two C++ extension modules, `qlib.data._libs.rolling` and `qlib.data._libs.expanding`, both built from `.pyx` sources against the numpy include directory.

## Findings

The machine has two candidate interpreters. The repository-local `.conda` environment runs Python 3.15.2 with only `setuptools 84.2.1` and `setuptools-scm 10.3.4` installed — numpy, pandas, mlflow, cython, lightgbm, pyarrow, pytest, and everything else is absent, so it cannot host Qlib at all. The environment actually used for Qlib work is `D:\ProgramData\miniconda3\envs\qlib\python.exe`, Python 3.12.15, which reports numpy 2.5.4, pandas 3.1.0, cython 3.3.0, setuptools 78.1.0, setuptools-scm 10.3.4, pytest 9.2.0, and statsmodels 0.15.0, but no installed `pyqlib` distribution.

Running the recommended command against that interpreter with build isolation disabled (so the already-installed cython and numpy are used, and no dependency versions are touched) produced a hard failure:

```
& "D:\ProgramData\miniconda3\envs\qlib\python.exe" -m pip install -e . --no-deps --no-build-isolation
...
distutils.errors.DistutilsPlatformError: Microsoft Visual C++ 14.0 or greater is required.
Get it with "Microsoft C++ Build Tools": https://visualstudio.microsoft.com/visual-cpp-build-tools/
ERROR: Failed building editable for pyqlib
```

The toolchain probe confirms the message is literal rather than a PATH problem: `cl`, `gcc`, and `clang` are all absent from PATH, `C:\Program Files\Microsoft Visual Studio` does not exist, `C:\Program Files (x86)\Microsoft Visual Studio\2022` exists but is empty (no `VC\Tools\MSVC`), `vswhere.exe` is missing, and `C:\Program Files (x86)\Windows Kits\10` is missing, so even the Windows SDK headers and libraries are unavailable. Note that this failure occurs during `build_ext`, which initializes a compiler before checking whether any extension is out of date, so pre-populating or touching the `.pyd` files cannot bypass it.

Meanwhile, the source tree is already functional. From the repository root, the `qlib` environment imports `qlib 0.9.9.dev15` directly out of `F:\treaWorkSpace\Qlib\qlib\__init__.py`, loads `F:\treaWorkSpace\Qlib\qlib\data\_libs\rolling.cp312-win_amd64.pyd`, and `from qlib.data.ops import Ref` succeeds. The `qrun` behaviour is available without a console script as well: `python -m qlib.cli.run --help` resolves because `qlib/cli/run.py` ends with an `if __name__ == "__main__": run()` guard around `fire.Fire(workflow)`.

One caveat about the extension binaries: `expanding.cp312-win_amd64.pyd` and `rolling.cp312-win_amd64.pyd` are dated 2026-10-14, while the corresponding `.pyx` sources are dated 2026-10-21 and the generated `.cpp` files even later. The loaded binaries therefore predate the current sources, and any behavioural change inside those Cython kernels will not be reflected until they are rebuilt — which again requires a compiler.

## Cross-Check Against the CI Workflows

The README tip to compare steps with the CI workflow is what pins down the cause. Both `.github/workflows/test_qlib_from_source.yml` and `test_qlib_from_source_slow.yml` never install a compiler; they run on `windows-latest`, whose image already ships Visual Studio 2022 with MSVC v143 and the Windows SDK. The install itself is one Makefile target, `make ci-install`, which expands to `python -m pip install --no-cache-dir -r .github/ci/test-requirements.txt -e ".[$(CI_EXTRAS)]"` and depends on `prerequisite`. That `prerequisite` target is where the Cython modules are compiled, and it skips the build only when `qlib/data/_libs/*.so` exists. On Windows the artifacts are `.pyd`, not `.so`, so the guard never matches and the target always attempts the build there. Translated to this machine, that is exactly the failing `build_ext` invocation from the previous run.

The workflow also wraps everything in two environment settings that this shell does not have. `PIP_CONSTRAINT` points at `.github/ci/constraints.txt`, which pins `mlflow<3.13`, `filelock>=3.16.0,<3.30`, `plotly<7`, `lxml<6.1.3`, and `black<26.1`. `MLFLOW_ALLOW_FILE_STORE` is set to `true` for the whole job. Neither is present here: the `qlib` environment has mlflow 3.17.1 and filelock 4.2.4, both outside the declared bounds, and the variable is unset at process and user scope. The consequence is reproducible — setting a file tracking URI under mlflow 3.17.1 without the variable raises `MlflowException: The filesystem tracking backend (e.g., './mlruns') is in maintenance mode and will not receive further updates`, while with `MLFLOW_ALLOW_FILE_STORE=true` a Qlib `MLflowRecorder` writes its run directory normally.

Step-by-step, the comparison against this machine looks like this.

| CI step | Local status |
| --- | --- |
| `actions/checkout` with `fetch-depth: 0` | OK: not a shallow clone, 2085 commits, setuptools-scm resolves 0.9.9.dev15 |
| `actions/setup-python` 3.8-3.12 | `qlib` env is 3.12.15, in range; repo `.conda` is 3.15.2, out of range and empty |
| `MLFLOW_ALLOW_FILE_STORE: "true"` | Missing: file-store tracking fails outright |
| `PIP_CONSTRAINT=.../constraints.txt` | Not applied: mlflow 3.17.1 and filelock 4.2.4 violate the pins |
| `make ci-install` -> `prerequisite` (Cython build_ext) | Fails: no `make`, no `bash`, no MSVC on PATH |
| `-r .github/ci/test-requirements.txt` (numpy<2.0.0, scipy<=1.15.3, torch) | Env has numpy 2.5.4, scipy 1.18.1, torch 2.15.0+cpu |
| `Verify neural network test dependencies` | Passes: `PyTorch 2.15.0+cpu model imports passed` |
| `python -m pip check` | Passes: no broken requirements |
| `scripts/get_data.py` download to `~/.qlib/qlib_data/cn_data` | Already present at `C:\Users\25441\.qlib\qlib_data\cn_data` |
| `python qlib/cli/run.py examples/...` (workflow by config) | CI itself avoids `qrun`; `python -m qlib.cli.run` works from source |

The last row matters for the workaround: the official CI never relies on the `qrun` console script either, it invokes `qlib/cli/run.py` directly, which is the same escape hatch available here without any install.

## Options and Recommendation

The first option is the canonical one: install the Microsoft C++ Build Tools with the "Desktop development with C++" workload (a few gigabytes, from https://visualstudio.microsoft.com/visual-cpp-build-tools/), open a fresh shell so `cl.exe` is discoverable, then rerun `pip install -e ".[dev]"` from the repository root with the `qlib` environment's pip. Because every runtime and dev dependency is already installed, `pip install -e .[dev] --no-deps` is the minimal equivalent and avoids any risk of pip reshuffling numpy, pandas, or the `mlflow<3.13` pin. This path yields true editable imports from any working directory plus a working `qrun` command, and it also makes `pre-commit install` meaningful.

The second option is to change nothing. The current arrangement — run everything with `D:\ProgramData\miniconda3\envs\qlib\python.exe` from the repository root so the local `qlib` package shadows anything else — is verified working, and the missing functionality is limited to the `qrun` console script, which `python -m qlib.cli.run <config.yaml>` replaces one-for-one. The `dev` extra adds nothing here either, since pytest and statsmodels are present.

Do not attempt the install with the repository-local `.conda` interpreter: Python 3.15.2 has no relevant packages installed and would force a full dependency resolution against wheels that may not exist for that interpreter version, on top of the same compiler failure.

The recommendation before any change was made was to keep the source-import workflow and use `python -m qlib.cli.run` unless `qrun` had to appear as a bare command or the Cython kernels needed rebuilding; in either of those two cases, install the C++ Build Tools and run the editable install once. That second path is the one that was taken, and it is recorded below.

## Outcome on This Machine

Option 1 was carried out on 2026-11-28. Visual Studio Build Tools 2022 17.14.45 was installed through winget with the `Microsoft.VisualStudio.Workload.VCTools` workload and recommended components (`--quiet --wait --norestart --nocache`), landing at `C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools` with MSVC toolset 14.44.35207 and Windows SDK 10.0.26100.0. `vswhere.exe` reports that installation path, so setuptools locates the toolchain without any PATH changes.

The editable install then succeeded on the first attempt: `python -m pip install -e ".[dev]" --no-deps --no-build-isolation` built `pyqlib-0.9.9.dev15-0.editable-cp312-cp312-win_amd64.whl` and ran `Successfully installed pyqlib-0.9.9.dev15`, regenerating `rolling.cp312-win_amd64.pyd` and `expanding.cp312-win_amd64.pyd` in place. Both binaries are gitignored, so the working tree stays clean. The console script landed at `D:\ProgramData\miniconda3\envs\qlib\Scripts\qrun.exe`, and pip warned that this directory is not on PATH.

Verification: importing from `C:\Users\25441` resolves `qlib 0.9.9.dev15` to `F:\treaWorkSpace\Qlib\qlib\__init__.py` and loads both rebuilt extensions, with `rolling.rolling_slope` returning the expected value. `qrun --help` prints its Fire-generated usage. The CI's own smoke command, `qrun examples/benchmarks/LightGBM/workflow_config_lightgbm_Alpha158.yaml`, completed end to end: 83 seconds of data initialization, LightGBM early-stopping at iteration 23, IC 0.0471, Rank IC 0.0487, an 871-step backtest, and a full artifact set under `mlruns\745563634060855266\1e062c3f665542648255c96461ff1472` including `pred.pkl`, `label.pkl`, `report_normal_1day.pkl`, `port_analysis_1day.pkl`, `indicator_analysis_1day.pkl`, and `ic.pkl`/`ric.pkl`. Analysis output was excess return with cost: annualized 0.1156, information ratio 1.3615, max drawdown -0.0822.

One side effect: `pip check` now reports the two pre-existing drift items as package conflicts, `pyqlib 0.9.9.dev15 has requirement filelock<3.30,>=3.16.0, but you have filelock 4.2.4` and `... requirement mlflow<3.13, but you have mlflow 3.17.1`. `MLFLOW_ALLOW_FILE_STORE=true` was set at user scope to keep mlflow 3.17.1's file tracking backend working, and the smoke run confirms it functions.

## Limitations

The compiler probe covers the standard install locations and PATH only; a non-standard MSVC installation could exist elsewhere and was not found by `vswhere`. Dependency resolution for a full, non-`--no-deps` editable install was not exercised, so the exact set of version changes pip would propose in the `qlib` environment remains unmeasured; the `--no-deps` run was chosen deliberately to avoid mutating a working environment. The staleness of the `.pyd` binaries relative to the `.pyx` sources is inferred from file timestamps, not from a diff of the kernel behaviour. The CI comparison covers the two source-install workflows only; the PyPI-release workflow and the RL tests were not examined, and no attempt was made to reproduce `make ci-install` verbatim, since neither `make` nor `bash` is available on this PATH.

## References

1. [Qlib README - installation instructions](https://github.com/microsoft/qlib/blob/main/README.md)
2. [Qlib developer guide - code standard and dev guide](https://github.com/microsoft/qlib/blob/main/docs/developer/code_standard_and_dev_guide.rst)
3. [Qlib source-testing CI workflow](https://github.com/microsoft/qlib/blob/main/.github/workflows/test_qlib_from_source.yml)
4. [Qlib slow source-testing CI workflow](https://github.com/microsoft/qlib/blob/main/.github/workflows/test_qlib_from_source_slow.yml)
5. [Qlib CI constraints](https://github.com/microsoft/qlib/blob/main/.github/ci/constraints.txt)
6. [Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/)
7. [setuptools - development mode / editable installs](https://setuptools.pypa.io/en/latest/userguide/development_mode.html)
8. [GitHub Actions windows-latest image (preinstalled MSVC and SDK)](https://github.com/actions/runner-images/blob/main/images/windows/Windows2022-Readme.md)
