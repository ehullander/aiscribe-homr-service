"""Shortcuts in the geometry must equal the code they replaced (AIScribe #1493)."""
import random
import unittest

import cv2
import numpy as np

from homr.bounding_boxes import AnyPolygon, RotatedBoundingBox, create_rotated_bounding_box, do_polygons_overlap
from homr.noise_filtering import estimate_noise
from homr.resize import is_gray, resize_image
from homr.staff_detection import break_wide_fragments, find_horizontal_lines
from structural.barline_fusion import ordered_staff_trace


class Shape(AnyPolygon):
    def draw_onto_image(self, img, color=(0, 0, 255)):
        raise NotImplementedError


def box(rng, span=200):
    return RotatedBoundingBox(((rng.uniform(0, span), rng.uniform(0, span)),
                               (rng.uniform(1, 90), rng.uniform(1, 30)), rng.uniform(-90, 90)), np.array([]))


def original_break(fragment, limit=100):
    result, remaining = [], fragment
    while remaining.size[0] > limit:
        start = min(c[0][0] for c in remaining.contours)
        left = sorted([c for c in remaining.contours if c[0][0] < start + limit], key=lambda c: c[0][0])
        right = sorted([c for c in remaining.contours if c[0][0] >= start + limit], key=lambda c: c[0][0])
        if not left or not right:
            break
        left.append(right[0])
        right.append(left[-1])
        result.append(create_rotated_bounding_box(np.array(left), 0))
        remaining = create_rotated_bounding_box(np.array(right), 0)
    return result + [remaining]


class ExactShortcutTests(unittest.TestCase):
    def test_gray_page_resizes_to_the_same_channel(self):
        gray = np.random.default_rng(1).integers(0, 256, (240, 175), np.uint8)
        page = np.repeat(gray[:, :, None], 3, 2)
        self.assertTrue(is_gray(page))
        whole, single = resize_image(page), resize_image(gray)
        for channel in range(3):
            np.testing.assert_array_equal(whole[:, :, channel], single)
        np.testing.assert_array_equal(cv2.cvtColor(whole, cv2.COLOR_BGR2GRAY), single)
        page[3, 4, 2] ^= 1
        self.assertFalse(is_gray(page))

    def test_noise_matches_the_floating_point_sum(self):
        kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]])
        rng = np.random.default_rng(2)
        for tile in (rng.integers(0, 256, (61, 43), np.uint8), 255 * rng.integers(0, 2, (50, 96), np.uint8)):
            expected = np.sum(np.absolute(cv2.filter2D(tile, cv2.CV_64F, kernel))) / tile.size
            self.assertEqual(estimate_noise(tile), expected)

    def test_bounds_never_hide_an_overlap(self):
        rng = random.Random(3)
        hits = 0
        for _ in range(4000):
            a, b = box(rng), box(rng)
            near = a._can_shapes_possibly_touch(b)
            expected = near and do_polygons_overlap(a.polygon, b.polygon)
            self.assertEqual(a.is_overlapping(b), expected)
            hits += expected
        self.assertGreater(hits, 100)

    def test_quick_bounds_equal_the_general_ones(self):
        rng = random.Random(4)
        for _ in range(200):
            polygon = box(rng, 4_000_000).polygon
            self.assertEqual(Shape(polygon)._overlap_bounds, Shape(polygon.astype(float))._overlap_bounds)

    def test_wide_fragments_split_into_the_same_parts(self):
        rng = random.Random(5)
        for width in (90, 180, 640):
            points = np.array([[[x + rng.randint(-1, 1), 50 + rng.randint(0, 4)]] for x in range(width)] * 2, np.int32)
            order = list(range(len(points)))
            rng.shuffle(order)
            fragment = create_rotated_bounding_box(points[order], 0)
            actual, expected = break_wide_fragments([fragment]), original_break(fragment)
            self.assertEqual([part.box for part in actual], [part.box for part in expected])
            for a, e in zip(actual, expected):
                np.testing.assert_array_equal(a.contours, e.contours)

    def test_line_finder_counts_rows(self):
        image = np.zeros((90, 60), np.uint8)
        for y in (20, 30, 40, 50, 60):
            image[y, 5:55] = 1
        self.assertEqual(find_horizontal_lines(image, 10), [[20, 30, 40, 50, 60]])

    def test_trace_keeps_the_median_of_repeated_points(self):
        trace = [dict(x=2., top=1., bottom=9.), dict(x=1., top=3., bottom=4.), dict(x=2., top=2., bottom=5.)]
        self.assertEqual(ordered_staff_trace(trace), [dict(x=1., top=3., bottom=4.), dict(x=2., top=1.5, bottom=7.)])


if __name__ == '__main__':
    unittest.main()
