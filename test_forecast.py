import unittest
from unittest.mock import Mock
import numpy as np
import forecast as f


class ForecastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = f.load()
        cls.report, cls.records, cls.model = f.evaluate(cls.rows)

    def test_corrupt_archive(self):
        path = Mock()
        path.read_bytes.return_value = b"bad"
        with self.assertRaises(ValueError):
            f.load(path)

    def test_split(self):
        days, _, _ = f.design(self.rows)
        self.assertEqual((days < f.VALID).sum(), 428)
        self.assertEqual(self.report["validation_baseline"]["n"], 91)
        self.assertEqual(len(self.records), 184)
        self.assertEqual(self.records[0]["day"], "2012-07-01")
        self.assertEqual(self.records[-1]["day"], "2012-12-31")

    def test_future_counts_cannot_affect_forecast(self):
        rows = [dict(r) for r in self.rows]
        for r in rows[-80:]:
            r.update(cnt="9999", weathersit="1", registered="0", casual="9999")
        report, records, _ = f.evaluate(rows)
        self.assertEqual(report["validation"], self.report["validation"])
        self.assertEqual([r["ridge"] for r in records[:-79]],
                         [r["ridge"] for r in self.records[:-79]])
        self.assertNotEqual(records[-79]["ridge"], self.records[-79]["ridge"])

    def test_baseline(self):
        for i, r in enumerate(self.records, len(self.rows)-184):
            self.assertEqual(r["baseline"], int(self.rows[i-7]["cnt"]))

    def test_history(self):
        for bad in ([2]*27, [-1]*28, [float("nan")]*28):
            with self.assertRaises(ValueError):
                f.features(f.TEST, False, bad)

    def test_metrics(self):
        m = f.metrics(np.array([1, 5]), np.array([4, 1]))
        self.assertEqual(m["mae"], 3.5)
        self.assertAlmostEqual(m["rmse"], np.sqrt(12.5))
        self.assertEqual(m["bias"], -0.5)

    def test_replay(self):
        history = [int(r["cnt"]) for r in self.rows[-212:-184]]
        p = type(self).model(f.features(f.TEST, False, history))
        self.assertAlmostEqual(p, self.records[0]["ridge"], places=2)
        self.assertAlmostEqual(self.report["test"]["all"]["ridge"]["mae"], 816.61, places=2)
