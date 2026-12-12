import unittest
import numpy as np
from homr.bounding_boxes import RotatedBoundingBox
from homr.staff_detection import StaffLineSegment


def reference_merge(one, two):
    staff_lines = one.staff_fragments.copy()
    for fragment in two.staff_fragments:
        if fragment not in staff_lines:
            staff_lines.append(fragment)
    return StaffLineSegment(one.debug_id, staff_lines)


class StaffFragmentSetTests(unittest.TestCase):
    def setUp(self):
        self.contour = np.array([[[0, 0]], [[1, 0]], [[1, 1]]], np.int32)

    def box(self, x, y, w=20.0, h=2.0, angle=0.0):
        return RotatedBoundingBox(((float(x), float(y)), (float(w), float(h)), float(angle)), self.contour)

    def test_merge_matches_list_membership_including_equal_copies(self):
        rng = np.random.default_rng(1212)
        for _ in range(500):
            pool = [(float(rng.integers(0, 40)), float(rng.integers(0, 3))) for _ in range(12)]
            one = [self.box(*pool[i]) for i in rng.integers(0, 12, rng.integers(1, 8))]
            # Equal-valued but distinct objects, and repeats inside the same segment.
            two = [self.box(*pool[i]) for i in rng.integers(0, 12, rng.integers(1, 8))]
            a, b = StaffLineSegment(3, one), StaffLineSegment(4, two)
            got, want = a.merge(b), reference_merge(a, b)
            self.assertEqual([f.box for f in got.staff_fragments], [f.box for f in want.staff_fragments])
            self.assertEqual([id(f) for f in got.staff_fragments], [id(f) for f in want.staff_fragments])
            self.assertEqual(got.debug_id, want.debug_id)

    def test_fragment_set_is_the_set_of_fragments_and_is_reused(self):
        fragments = [self.box(i, 0) for i in range(5)] + [self.box(2, 0)]
        segment = StaffLineSegment(0, fragments)
        self.assertEqual(segment.fragment_set, set(segment.staff_fragments))
        self.assertIs(segment.fragment_set, segment.fragment_set)
        self.assertTrue(StaffLineSegment(1, [self.box(2, 0)]).fragment_set.issubset(segment.fragment_set))


if __name__ == '__main__':
    unittest.main()
