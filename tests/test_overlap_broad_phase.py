"""SPDX-License-Identifier: AGPL-3.0-or-later

The shared broad phase and the inlined staff-line check must decide exactly
as the original pairwise methods do.
"""
import random
import unittest

import numpy as np

from homr import constants
from homr.bounding_boxes import (BoundingEllipse, RotatedBoundingBox, overlapping_any,
                                 possible_touch_matrix)
from homr.note_detection import combine_noteheads_with_stems
from homr.staff_detection import connect_staff_lines


def rotated(rng, spread=400.0, size=(4, 60), angle=(-20, 20)):
    return RotatedBoundingBox(((rng.uniform(0, spread), rng.uniform(0, spread)),
                               (rng.uniform(*size), rng.uniform(*size)), rng.uniform(*angle)), np.array([]))


def ellipse(rng, spread=400.0):
    return BoundingEllipse(((rng.uniform(0, spread), rng.uniform(0, spread)),
                            (rng.uniform(6, 20), rng.uniform(4, 14)), rng.uniform(-30, 30)), np.array([]))


class BroadPhaseTests(unittest.TestCase):
    def test_matrix_never_rejects_a_pair_the_original_accepts(self):
        rng = random.Random(0)
        a = [rotated(rng) for _ in range(80)] + [ellipse(rng) for _ in range(40)]
        b = [rotated(rng) for _ in range(90)]
        maybe = possible_touch_matrix(a, b)
        for i, x in enumerate(a):
            for j, y in enumerate(b):
                if x._can_shapes_possibly_touch(y):
                    self.assertTrue(maybe[i, j])

    def test_boundary_pairs_are_kept(self):
        # Around the exact radius-sum distance: whatever the original keeps, the matrix keeps.
        x = RotatedBoundingBox(((0.1, 0.2), (3.0, 7.0), 0.0), np.array([]))
        r = x._overlap_radius * 2
        kept = 0
        for factor in np.linspace(0.999999, 1.000001, 201):
            y = RotatedBoundingBox(((0.1 + r * 0.6 * factor, 0.2 + r * 0.8 * factor), (3.0, 7.0), 0.0), np.array([]))
            if x._can_shapes_possibly_touch(y):
                kept += 1
                self.assertTrue(possible_touch_matrix([x], [y])[0, 0])
        self.assertGreater(kept, 0)

    def test_overlapping_any_matches_method(self):
        rng = random.Random(1)
        items = [rotated(rng) for _ in range(120)]
        others = [ellipse(rng) for _ in range(60)]
        self.assertEqual(overlapping_any(items, others), [i.is_overlapping_with_any(others) for i in items])
        self.assertEqual(overlapping_any(items, []), [False] * len(items))
        self.assertEqual(overlapping_any([], others), [])

    def test_note_stem_pairing_matches_reference(self):
        rng = random.Random(2)
        heads = [ellipse(rng) for _ in range(70)]
        stems = [rotated(rng, size=(2, 70)) for _ in range(80)]
        expected = []
        for head in sorted(heads, key=lambda h: h.box[0][1]):
            thick = head.make_box_thicker(15)
            expected.append(next((s for s in stems if s.is_overlapping(thick)), None))
        got = [n.stem for n in combine_noteheads_with_stems(heads, stems)]
        self.assertEqual(len(got), len(expected))
        self.assertTrue(all(g is e for g, e in zip(got, expected)))


def reference_connect(staff_lines, unit_size):
    """connect_staff_lines as it was before inlining, for comparison."""
    ordered = sorted(staff_lines, key=lambda box: box.bottom_left[0], reverse=True)
    result, active, last_cleanup = [], [], 0
    while ordered:
        current = ordered.pop()
        x = current.bottom_left[0]
        if x - last_cleanup > constants.max_line_gap_size(unit_size):
            active = [i for i in active if x - i[-1].bottom_right[0] < constants.max_line_gap_size(unit_size)]
            last_cleanup = x
        if current.box[1][0] < constants.is_short_line(unit_size):
            continue
        connected = False
        for line in active:
            if line[-1].is_overlapping_extrapolated(current, unit_size):
                line.append(current); connected = True
        if not connected:
            new = [current]; result.append(new); active.append(new)
    # StaffLineSegment orders each group's fragments left to right.
    return [[id(f) for f in sorted(group, key=lambda box: box.box[0][0])]
            for group in sorted(result, key=lambda g: g[0].box[0][1])]


class ConnectStaffLinesTests(unittest.TestCase):
    def test_inlined_check_groups_fragments_identically(self):
        for seed in range(6):
            rng = random.Random(seed)
            unit = rng.uniform(8, 20)
            fragments = []
            for row in range(rng.randint(3, 10)):
                y = rng.uniform(0, 600)
                for _ in range(rng.randint(2, 25)):
                    fragments.append(RotatedBoundingBox(
                        ((rng.uniform(0, 1500), y + rng.uniform(-unit / 2, unit / 2)),
                         (rng.uniform(5, 200), rng.uniform(1, 4)), rng.uniform(-3, 3)), np.array([])))
            got = [[id(f) for f in segment.staff_fragments] for segment in connect_staff_lines(fragments, unit)]
            self.assertEqual(got, reference_connect(fragments, unit))


if __name__ == '__main__':
    unittest.main()
