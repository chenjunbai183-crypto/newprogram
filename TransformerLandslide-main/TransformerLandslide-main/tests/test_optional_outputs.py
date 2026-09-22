"""Optional plotting/geospatial checks; skipped if notebook extras are absent."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

PLOTTING = importlib.util.find_spec("matplotlib") is not None
GEOSPATIAL = importlib.util.find_spec("geopandas") is not None


class OptionalOutputTests(unittest.TestCase):
    @unittest.skipUnless(PLOTTING, "requires notebook plotting dependencies")
    def test_nonempty_density_and_case_plots(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from src.explanations import save_explanations
        from src.plotting import plot_attribution_cases, plot_attribution_density

        time = np.linspace(0, 8, 97)
        waves = np.stack([np.sin(time), np.cos(time), np.sin(2 * time)], axis=1)
        waves = np.stack([waves, waves * 0.5, waves * 2]).astype("float32")
        scores = np.abs(waves) * 0.2
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_explanations(root / "data", waves, scores, method="synthetic_plot_fixture",
                              segment_size=10)
            density = plot_attribution_density(root / "data", [True, False, True], root / "density.png")
            cases = plot_attribution_cases(root / "data", [True, False, True], root / "cases.png")
            self.assertTrue(all(len(axis.collections) > 0 for axis in density.axes))
            self.assertGreaterEqual(sum(len(axis.lines) for axis in cases.axes), 4)
            self.assertGreater((root / "density.png").stat().st_size, 1000)
            self.assertGreater((root / "cases.png").stat().st_size, 1000)
            plt.close(density)
            plt.close(cases)

    @unittest.skipUnless(GEOSPATIAL, "requires notebook geospatial dependencies")
    def test_geospatial_export_preserves_selected_source_order(self):
        import geopandas as gpd
        from shapely.geometry import Point
        from src.evaluation import export_geospatial

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stations = gpd.GeoDataFrame({"stcode": [10, 11, 12, 13]},
                geometry=[Point(index, 1) for index in range(4)], crs="EPSG:4326")
            stations.to_file(root / "stations.gpkg", driver="GPKG")
            export_geospatial(root / "stations.gpkg", root / "output", {"prob": [0.9, 0.2]},
                              [3, 1], changed=[True, False], both=[False, True])
            result = gpd.read_file(root / "output/allProbs.gpkg")
            np.testing.assert_array_equal(result.stcode, [13, 11])
            np.testing.assert_allclose(result.prob, [0.9, 0.2])
            self.assertEqual(gpd.read_file(root / "output/changed_preds.gpkg").stcode.tolist(), [13])
            self.assertEqual(gpd.read_file(root / "output/both_preds.gpkg").stcode.tolist(), [11])
