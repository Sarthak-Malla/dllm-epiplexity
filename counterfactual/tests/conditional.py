"""Run python -m counterfactual.tests.conditional on CPU."""
import unittest
import numpy as np
from ..analysis.conditional import features, ranks


class Conditional(unittest.TestCase):
    def test_ranks(self):
        x = np.array([[1,1],[2,1],[3,1],[4,1]])
        perfect, tied = ranks(x, np.array([0,0,1,1]))
        np.testing.assert_allclose(perfect, [1,1/3,1/3,1,1])
        np.testing.assert_allclose(tied, [.5,1,1,.5,.5])

    def test_orientation(self):
        def model(v):
            return dict(flips=[1-v],confidence=[v],margin=[v],entropy=[1-v])
        f = dict(a=model(1),b=model(0),jsd=[.2],kind="D1",terminal_involved=False)
        values = features([f,f,dict(f,terminal_involved=True,kind="D0",jsd=[.6])])
        self.assertEqual(values.pop("js"), .2)
        self.assertTrue(all(v==1 for v in values.values()))


if __name__ == "__main__":
    unittest.main()
