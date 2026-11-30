import unittest
from unittest.mock import patch

import numpy as np

from vmi_analysis.gui.panels.ion_delay_scan import radial_profile
from vmi_analysis.ion_delay_scan import measure


class IonDelayScanTests(unittest.TestCase):
    def test_unbinned_energy_and_histogram_cover_the_same_hits(self):
        blocks = [(np.array([3., 0.]), np.array([4., 0.])),
                  (np.array([-4.]), np.array([1.]))]
        with patch("vmi_analysis.ion_delay_scan.momentum_blocks", side_effect=lambda *_: iter(blocks)):
            count, energy, edges, image = measure([], {"mass_u": 131.293})
        self.assertEqual(count, 3)
        self.assertAlmostEqual(energy, 0.0011938185, places=10)
        self.assertEqual(image.sum(), count)
        self.assertEqual((edges[0], edges[-1]), (-4, 4))

    def test_empty_gate_has_no_energy_estimate(self):
        with patch("vmi_analysis.ion_delay_scan.momentum_blocks", return_value=iter(())):
            count, energy, _, image = measure([], {})
        self.assertEqual(count, 0)
        self.assertIsNone(energy)
        self.assertEqual(image.sum(), 0)

    def test_radial_profile_groups_map_bins_by_transverse_radius(self):
        edges = np.arange(-2.5, 3.5)
        image = np.zeros((5, 5), dtype=np.int64)
        image[2, 2] = 2
        image[2, 3] = 3
        image[1, 1] = 5
        image[0, 0] = 7
        centers, totals = radial_profile(edges, image)
        np.testing.assert_array_equal(centers, [0.5, 1.5, 2.5])
        np.testing.assert_array_equal(totals, [2, 8, 7])
