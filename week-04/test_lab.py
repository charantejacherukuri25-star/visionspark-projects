"""Small boundary/regression checks for the Week 04 lab."""
import unittest
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

def safe_rate(events, elapsed_minutes):
    if elapsed_minutes <= 0:
        raise ValueError("elapsed_minutes must be greater than zero")
    if events < 0:
        raise ValueError("events cannot be negative")
    return events / elapsed_minutes

class TestWeek04(unittest.TestCase):
    def test_zero_events(self):
        self.assertEqual(safe_rate(0, 20), 0.0)

    def test_single_event(self):
        self.assertEqual(safe_rate(1, 20), 0.05)

    def test_zero_elapsed_rejected(self):
        with self.assertRaises(ValueError):
            safe_rate(4, 0)

    def test_negative_elapsed_rejected(self):
        with self.assertRaises(ValueError):
            safe_rate(4, -5)

    def test_negative_events_rejected(self):
        with self.assertRaises(ValueError):
            safe_rate(-1, 20)

    def test_duplicate_values_regression_metrics(self):
        actual = np.array([2., 2., 4.])
        predicted = np.array([2., 2., 5.])
        self.assertAlmostEqual(mean_absolute_error(actual, predicted), 1/3)
        self.assertAlmostEqual(mean_squared_error(actual, predicted), 1/3)

if __name__ == "__main__":
    unittest.main(verbosity=2)
