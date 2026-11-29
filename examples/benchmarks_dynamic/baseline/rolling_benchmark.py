# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
import os
import sys
from pathlib import Path
from typing import Union

DIRNAME = Path(__file__).absolute().resolve().parent

# MLflow 3.12+ disables the local file-store backend by default.
# The rolling experiments use the default file-store tracking URI, so opt back in.
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

# Use local Qlib source code instead of the installed pyqlib package.
# `sys.path[0]` is this script's directory, so the repository root has to be added
# explicitly; PYTHONPATH is exported as well so that the child processes keep using
# the same source code. This makes the example runnable with any interpreter from any
# working directory, e.g. `python examples/benchmarks_dynamic/baseline/rolling_benchmark.py run`.
ROOT = DIRNAME.parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ["PYTHONPATH"] = os.pathsep.join([p for p in [str(ROOT), os.environ.get("PYTHONPATH")] if p])

import fire

from qlib import auto_init
from qlib.contrib.rolling.base import Rolling
from qlib.tests.data import GetData
print(f"DIRNAME: {DIRNAME}")


class RollingBenchmark(Rolling):
    """CLI and rolling-task call flow.
    __main__
└─ fire.Fire(RollingBenchmark)
   └─ RollingBenchmark.run()          # inherited from Rolling
      └─ Rolling._train_rolling_tasks()
         └─ Rolling.get_task_list()
            ├─ Rolling.basic_task()   # load config, apply horizon/other overrides
            ├─ task_generator(task, RollingGen(...))
            │  └─ RollingGen.generate(task)
            │     ├─ create first rolling task
            │     └─ RollingGen.gen_following_tasks(...)
            │        └─ create subsequent tasks until test end
            └─ replace each task's records with SignalRecord
         └─ TrainerR(task_list)       # train the generated tasks

    1. __main__ prepares data (unless PROVIDER_URI is set), calls auto_init(),
       then Fire dispatches the requested method, usually run().
    2. Fire constructs this class with the selected config and horizon. The
       constructor delegates to Rolling.__init__(); defaults are the Linear
       config, horizon=20, and step=20 trading days.
    3. Rolling.run() calls _train_rolling_tasks(), which calls get_task_list().
       get_task_list() calls basic_task() to load and copy the YAML task, update
       its label for the horizon, and apply handler/time/config overrides.
    4. get_task_list() passes that task to task_generator() with
       RollingGen(step=self.step, trunc_days=self.horizon + 1). task_generator()
       invokes RollingGen.generate():
       - Aligns configured segments to Qlib's trading calendar and saves the
         original test end date.
       - Makes the first test segment one step long and truncates non-test
         segment endpoints to avoid using labels that overlap the test period.
       - Adds this task, then calls gen_following_tasks() to create later tasks.
         By default, train expands (fixed start, end advances); validation and
         test slide (start and end advance). Generation stops after the next
         test start passes the original test end.
       - Each task is copied with updated dataset segments; the handler hook
         updates its end time when needed.
    5. get_task_list() replaces each task's records with SignalRecord so each
       rolling run saves predictions and labels without repeating analysis.
       TrainerR then trains the generated task list in the rolling experiment.
    6. Rolling.run() calls _ens_rolling() to collect and ensemble predictions,
       then _update_rolling_rec() to run the configured evaluation records on
       the combined result in the final experiment.
    """

    # The config in the README.md
    CONF_LIST = [DIRNAME / "workflow_config_linear_Alpha158.yaml", DIRNAME / "workflow_config_lightgbm_Alpha158.yaml"]

    DEFAULT_CONF = CONF_LIST[0]

    def __init__(self, conf_path: Union[str, Path] = DEFAULT_CONF, horizon=20, **kwargs) -> None:
        # This code is for being compatible with the previous old code
        conf_path = Path(conf_path)
        super().__init__(conf_path=conf_path, horizon=horizon, **kwargs)

        for f in self.CONF_LIST:
            if conf_path.samefile(f):
                break
        else:
            self.logger.warning("Model type is not in the benchmark!")


if __name__ == "__main__":
    kwargs = {}
    if os.environ.get("PROVIDER_URI", "") == "":
        GetData().qlib_data(exists_skip=True)
    else:
        kwargs["provider_uri"] = os.environ["PROVIDER_URI"]
    auto_init(**kwargs)
    fire.Fire(RollingBenchmark)
