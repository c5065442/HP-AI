"""Unit tests. Run with:  python -m unittest discover tests"""

import unittest

import numpy as np

from core import config, data, ml
from core.explain import Explainer


class TestData(unittest.TestCase):
    def test_schema_and_determinism(self):
        a, b = data.generate(200, seed=1), data.generate(200, seed=1)
        self.assertTrue(set(config.FEATURES + [config.TARGET]).issubset(a.columns))
        self.assertTrue(a.equals(b))
        self.assertTrue((a["price"] > 0).all())


class TestConformal(unittest.TestCase):
    def test_quantile_gives_coverage(self):
        rng = np.random.default_rng(0)
        cal, new = np.abs(rng.normal(size=1000)), np.abs(rng.normal(size=5000))
        self.assertAlmostEqual((new <= ml.conformal_q(cal, alpha=0.1)).mean(), 0.9, delta=0.03)


class TestModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = data.generate(800, seed=7)
        cls.t = ml.train(cls.df, log=lambda *_: None)

    def test_regression_is_accurate(self):
        self.assertLess(self.t.reg_scores.loc["Gradient boosting", "MAPE (%)"], 15)

    def test_classification_beats_chance(self):
        self.assertGreater(self.t.clf_scores["Logistic regression"]["accuracy"], 0.6)  # chance = 0.33

    def test_shap_adds_up_to_prediction(self):
        exp = Explainer(self.t.model, self.df[config.FEATURES].head(200))
        home = data.one_home()
        total = exp.base + exp.values(home).sum(axis=1).iloc[0]
        self.assertAlmostEqual(total, self.t.model.predict(home)[0], places=3)

    def test_clustering_profiles(self):
        seg = ml.segment(self.df, k=4)
        self.assertEqual(len(seg["profiles"]), 4)
        self.assertEqual(seg["profiles"]["homes"].sum(), len(self.df))


class TestApp(unittest.TestCase):
    def test_every_page_renders(self):
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file("../app.py", default_timeout=180).run()
        self.assertFalse(at.exception)
        for page in ["valuation", "model_lab", "segments", "responsible"]:
            at.switch_page(f"app_pages/{page}.py").run()
            self.assertFalse(at.exception, page)


if __name__ == "__main__":
    unittest.main()
