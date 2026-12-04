"""Checks for the daily pickup-demand transformation."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from scripts.confirm_tlc_green_2026 import parquet_is_complete
from src.tlc_green_data import make_features


class TLCGreenPipelineTests(unittest.TestCase):
    def test_current_label_cannot_change_its_features(self):
        dates = pd.date_range("2023-01-01", periods=40)
        panel = pd.DataFrame({"date": dates, "zone": 74,
                              "pickups": np.arange(40, dtype=float)})
        original = make_features(panel)
        changed = panel.copy()
        changed.loc[20:, "pickups"] += 1000
        replay = make_features(changed)
        columns = ["lag1", "lag7", "lag28", "roll7", "roll28"]
        pd.testing.assert_series_equal(original.loc[20, columns], replay.loc[20, columns])
        self.assertNotEqual(original.loc[21, "lag1"], replay.loc[21, "lag1"])

    def test_missing_day_rejected(self):
        panel = pd.DataFrame({"date": pd.to_datetime(["2023-01-01", "2023-01-03"]),
                              "zone": [74, 74], "pickups": [3, 2]})
        with self.assertRaises(ValueError):
            make_features(panel)

    def test_confirmation_boundary_uses_prior_year_labels_only(self):
        dates = pd.date_range("2025-12-01", "2026-01-10")
        panel = pd.DataFrame({"date": dates, "zone": 74,
                              "pickups": np.arange(len(dates), dtype=float)})
        original = make_features(panel).reset_index(drop=True)
        changed = panel.copy()
        changed.loc[changed.date >= "2026-01-01", "pickups"] += 1000
        replay = make_features(changed).reset_index(drop=True)
        first = int(np.flatnonzero(dates == pd.Timestamp("2026-01-01"))[0])
        columns = ["lag1", "lag7", "lag28", "roll7", "roll28"]
        pd.testing.assert_series_equal(original.loc[first, columns], replay.loc[first, columns])
        self.assertEqual(original.loc[first, "lag1"], panel.loc[first-1, "pickups"])

    def test_incomplete_parquet_cannot_enter_confirmation_snapshot(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "month.parquet"
            path.write_bytes(b"PAR1incomplete")
            self.assertFalse(parquet_is_complete(path))
            pq.write_table(pa.table({"value": [1, 2]}), path)
            self.assertTrue(parquet_is_complete(path))


if __name__ == "__main__":
    unittest.main()
