from qlib.data.dataset.handler import DataHandlerLP, DataHandler
from qlib.data.dataset.handler import check_transform_proc

class QSCDataHandler(DataHandlerLP):
    def __init__(
        self,
        instruments="csi500",
        start_time=None,
        end_time=None,
        freq="day",
        infer_processors=None,
        learn_processors=None,
        fit_start_time=None,
        fit_end_time=None,
        filter_pipe=None,
        inst_processors=None,
        **kwargs,
    ):
        infer_processors = check_transform_proc(infer_processors, fit_start_time, fit_end_time)
        learn_processors = check_transform_proc(learn_processors, fit_start_time, fit_end_time)

        data_loader = {
            "class": "QlibDataLoader",
            "kwargs": {
                "config": self.get_data_loader_config(),
                "filter_pipe": filter_pipe,
                "freq": freq,
                "inst_processors": inst_processors,
            },
        }
        
        super().__init__(
            instruments=instruments,
            start_time=start_time,
            end_time=end_time,
            freq=freq,
            infer_processors=infer_processors,
            learn_processors=learn_processors,
            fit_start_time=fit_start_time,
            fit_end_time=fit_end_time,
            filter_pipe=filter_pipe,
            inst_processors=inst_processors,
            **kwargs,
        ) 

    def get_data_loader_config(self):
        my_factors = [
        "($close - Mean($close, 20) + 2 * Std($close, 20)) / (4 * Std($close, 20) + 1e-12)",
        "Mean(Greater(Greater(Abs($high-$low), Abs($high-Ref($close,1))), Abs($low-Ref($close,1))), 14) / ($close + 1e-12)",
        "Sum(($close/Ref($close,1)-1) * $volume, 20) / (Sum($volume, 20) + 1e-12)",
        ]
        names = ["BB_PCT", "ATR_RATIO", "VPT_RATIO"]
        return my_factors, names
          