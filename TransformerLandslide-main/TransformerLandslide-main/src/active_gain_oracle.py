"""Audited offline oracle: only selected legal training positions are revealed."""
from pathlib import Path
import numpy as np

from .active_gain import ProfilingCost
from .computation_gain import observed_gain


class HiddenGainOracle:
    def __init__(self, data, fold, budget_ms):
        self.__data = data
        self.__positions = data.splits[fold][0].copy()
        self.__selected = np.zeros(len(self.__positions), bool)
        self.__cost = ProfilingCost(data.cost.row_ms, dict(data.cost.setup_ms))
        self.__budget = float(budget_ms)
        self.revealed_n = 0
        self.spent_ms = 0.

    def reveal(self, local_rows, selection_receipt):
        """The query list must exist on disk BEFORE opening expert supervision.

        NPZ decompression may touch a whole compressed vector internally. The
        acquisition program receives only the selected slice, not the pool.
        """
        rows = np.asarray(local_rows)
        if (rows.ndim != 1 or rows.dtype.kind not in "iu" or not len(rows)
                or (rows < 0).any() or (rows >= len(self.__positions)).any()
                or len(np.unique(rows)) != len(rows) or self.__selected[rows].any()):
            raise ValueError("Query must contain distinct, unqueried, legal training rows")
        receipt = Path(selection_receipt)
        if not receipt.is_file():
            raise ValueError("Save the selected-only query before accessing its expert answers")
        with np.load(receipt, allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["selected_local_positions"], rows)
        next_mask = self.__selected.copy()
        next_mask[rows] = True
        cost = self.__cost.total(next_mask, self.__data.batch.shared_group_ids[self.__positions])
        if cost > self.__budget+1e-8:
            raise ValueError("Expert query would exceed the shared-cost profiling budget")
        global_rows = self.__positions[rows]
        with np.load(self.__data.student_folder / "spatial_evaluation_predictions.npz", allow_pickle=False) as source:
            labels = source["labels"][global_rows].copy()
        with np.load(self.__data.expert_folder / "spatial_evaluation_predictions.npz", allow_pickle=False) as source:
            np.testing.assert_array_equal(source["labels"][global_rows], labels)
            expert = source["probabilities"][global_rows].copy()
        target = observed_gain(labels, self.__data.batch.student[global_rows], expert)
        self.__selected = next_mask
        self.revealed_n += len(rows)
        self.spent_ms = cost
        return target
