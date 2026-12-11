import unittest
import numpy as np
import pandas as pd
from run import sample_targets


class SamplingTests(unittest.TestCase):
    def test_reproducible_and_retains_rare_classes(self):
        frame = pd.DataFrame({'label_activity': ['other']*1000 + ['handshake']*2 + ['ambiguous']*10})
        first = sample_targets(frame, np.random.default_rng(10),limit=20)
        second = sample_targets(frame, np.random.default_rng(10),limit=20)
        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(first.label_activity.eq('handshake').sum(),2)
        self.assertFalse(first.label_activity.eq('ambiguous').any())
        self.assertTrue(first.index.is_unique)


if __name__ == '__main__':
    unittest.main()
