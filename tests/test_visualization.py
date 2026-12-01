"""Numerical and semantic regression checks, independent of rendered pixels."""
import unittest
from types import SimpleNamespace
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from tasks import (boundary_mesh, probability_probes, plot_probabilities,
                   draw_frame, feature_limits)
from extension import setup, load_replay


class VisualizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (cls.iris, cls.X, cls.y, cls.train, cls.val, cls.scaler, cls.xx, cls.yy,
         cls.grid, cls.models) = setup()
        mask = cls.y > 0
        cls.X3 = cls.iris.data[mask][:, [1, 2, 3]]
        cls.binary = LogisticRegression(max_iter=1000).fit(cls.X3, cls.y[mask])

    def tearDown(self):
        plt.close('all')

    def test_split_and_training_only_scaler(self):
        self.assertEqual(len(self.train), 105)
        self.assertEqual(len(self.val), 45)
        self.assertFalse(set(self.train) & set(self.val))
        np.testing.assert_array_equal(np.bincount(self.y[self.val]), [15, 15, 15])
        np.testing.assert_allclose(self.scaler.mean_, self.X[self.train].mean(axis=0))

    def test_plane_is_probability_half_and_inside_box(self):
        xyz = np.column_stack([x.ravel() for x in boundary_mesh(self.binary, self.X3)])
        xyz = xyz[np.isfinite(xyz).all(axis=1)]
        self.assertGreater(len(xyz), 100)
        np.testing.assert_allclose(self.binary.predict_proba(xyz), .5, atol=2e-14)
        low, high = feature_limits(self.X3)
        self.assertTrue(((xyz >= low-1e-12) & (xyz <= high+1e-12)).all())

    def test_plane_handles_zero_last_coefficient(self):
        model = SimpleNamespace(coef_=np.array([[1., 0., 0.]]),
                                intercept_=np.array([-3.]), classes_=np.array([1, 2]))
        x, _, _ = boundary_mesh(model, self.X3)
        np.testing.assert_allclose(x, 3)
        model.coef_[:] = 0
        with self.assertRaises(ValueError):
            boundary_mesh(model, self.X3)

    def test_probability_selects_species_not_fixed_column(self):
        class ReorderedModel:
            classes_ = np.array([2, 1])
            def predict_proba(self, probes):
                return np.tile([.8, .2], (len(probes), 1))
        points, q = probability_probes(ReorderedModel(), self.X3)
        self.assertEqual(points.shape, (1815, 3))
        np.testing.assert_allclose(q, .8)

    def test_probability_panels_share_zero_one_scale(self):
        model = self.models['logistic']
        p = model.predict_proba(self.grid['standardized']).reshape(*self.xx.shape, -1)
        fig, axes = plt.subplots(1, 3)
        artists = plot_probabilities(axes, self.xx, self.yy, p,
                                     self.iris.target_names[model.classes_])
        for k, artist in enumerate(artists):
            self.assertEqual((artist.norm.vmin, artist.norm.vmax), (0, 1))
            self.assertIn(self.iris.target_names[model.classes_[k]], axes[k].get_title())
        np.testing.assert_allclose(p.sum(axis=-1), 1, atol=1e-12)

    def test_all_saved_histories_match(self):
        w, b, ta, va = load_replay(self.X, self.y, self.train, self.val, self.scaler)
        self.assertEqual(len(ta), 301)
        self.assertAlmostEqual(va[-1], 41/45)
        fig, ax = plt.subplots()
        labels = draw_frame(ax, (w[300], b[300]), self.grid, self.xx.shape, self.X, self.y)
        expected = (self.scaler.transform(self.grid['raw']) @ w[300]+b[300]).argmax(1)
        np.testing.assert_array_equal(labels.ravel(), expected)
        np.testing.assert_allclose(ax.get_xlim(), [.6, 7.3])
        np.testing.assert_allclose(ax.get_ylim(), [-.1, 2.8])


if __name__ == '__main__':
    unittest.main()
