import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

import cv2
import cv2.typing as cvt
import numpy as np

from homr import constants
from homr.image_utils import crop_image
from homr.simple_logging import eprint
from homr.type_definitions import NDArray


def calculate_edges_of_rotated_rectangle(
    box: cvt.RotatedRect,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]]:
    (x, y), (width, height) = box[0], box[1]
    half_width, half_height = width / 2, height / 2
    left, right = x - half_width, x + half_width
    top, bottom = y - half_height, y + half_height
    return ((left, top), (left, bottom), (right, top), (right, bottom))


def do_polygons_overlap(poly1: cvt.MatLike, poly2: cvt.MatLike) -> bool:
    # Check if any point of one ellipse is inside the other ellipse
    for point in poly1:
        if cv2.pointPolygonTest(poly2, (float(point[0]), float(point[1])), False) >= 0:
            return True
    for point in poly2:
        if cv2.pointPolygonTest(poly1, (float(point[0]), float(point[1])), False) >= 0:
            return True

    return False


def possible_touch_matrix(firsts: Sequence[Any], seconds: Sequence[Any]) -> NDArray:
    """Broad phase for many pairs at once.

    False only where AngledBoundingBox._can_shapes_possibly_touch is certainly
    False: the limit is widened by a relative and absolute margin far above
    float rounding, so callers still run the exact pairwise test on every True.
    """
    for shape in (*firsts, *seconds):
        if shape._overlap_radius is None:
            raise ValueError(f"Unknown type {type(shape)}")
    a = np.array([(float(s.center[0]), float(s.center[1])) for s in firsts], dtype=np.float64).reshape(-1, 2)
    b = np.array([(float(s.center[0]), float(s.center[1])) for s in seconds], dtype=np.float64).reshape(-1, 2)
    ra = np.array([float(s._overlap_radius) for s in firsts], dtype=np.float64)
    rb = np.array([float(s._overlap_radius) for s in seconds], dtype=np.float64)
    distance = np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1])
    limit = ra[:, None] + rb[None, :]
    return distance <= limit * (1 + 1e-9) + 1e-6


def overlapping_any(items: Sequence[Any], others: Sequence[Any]) -> list[bool]:
    """[item.is_overlapping_with_any(others) for item in items], with a shared broad phase."""
    if not items or not others:
        return [False] * len(items)
    maybe = possible_touch_matrix(items, others)
    return [any(item.is_overlapping(others[j]) for j in np.flatnonzero(maybe[i]))
            for i, item in enumerate(items)]


class DebugDrawable(ABC):
    @abstractmethod
    def draw_onto_image(self, img: NDArray, color: tuple[int, int, int] = (0, 0, 255)) -> None:
        pass


class AnyPolygon(DebugDrawable):
    _overlap_radius = None

    def __init__(self, polygon: Any):
        self.polygon = polygon
        if isinstance(polygon, np.ndarray) and polygon.shape == (4, 2) and polygon.dtype == np.int64:
            # The same bounds for four whole-number corners, without numpy's per-call cost.
            (x0, y0), (x1, y1), (x2, y2), (x3, y3) = polygon.tolist()
            left, right = min(x0, x1, x2, x3), max(x0, x1, x2, x3)
            top, bottom = min(y0, y1, y2, y3), max(y0, y1, y2, y3)
            pad = max(2.0, max(abs(left), abs(right), abs(top), abs(bottom)) * 1e-6)
            self._overlap_bounds = (left - pad, top - pad, right + pad, bottom + pad)
            return
        points = np.asarray(polygon).reshape(-1, 2)
        if len(points) and np.isfinite(points).all():
            # Polygon integer conversion / float32 rectangle arithmetic can
            # differ at an edge. Expand conservatively; the original exact
            # intersection predicate still decides every surviving pair.
            pad = max(2.0, float(np.abs(points).max()) * 1e-6)
            self._overlap_bounds = (*((points.min(0) - pad).tolist()),
                                    *((points.max(0) + pad).tolist()))
        else:
            self._overlap_bounds = (-np.inf, -np.inf, np.inf, np.inf)


class BoundingBox(AnyPolygon):
    """
    A bounding box in the format of (x1, y1, x2, y2)
    """

    def __init__(self, box: cvt.Rect, contours: cvt.MatLike, debug_id: int = 0):
        self.debug_id = debug_id
        self.contours = contours
        self.box = box
        self.center = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        self.size = (box[2] - box[0], box[3] - box[1])
        self.rotated_box = (self.center, self.size, 0)
        self._overlap_radius = max(self.size)
        self.size = (box[2] - box[0], box[3] - box[1])
        super().__init__(cv2.boxPoints(self.rotated_box).astype(np.int64))

    def draw_onto_image(self, img: NDArray, color: tuple[int, int, int] = (0, 0, 255)) -> None:
        cv2.rectangle(
            img,
            (int(self.box[0]), int(self.box[1])),
            (int(self.box[2]), int(self.box[3])),
            color,
            2,
        )

    def extract(self, img: NDArray) -> NDArray:
        return crop_image(img, self.box[0], self.box[1], self.box[2] + 1, self.box[3] + 1)

    def blank_everything_outside_of_box(self, img: NDArray) -> NDArray:
        x1, y1, x2, y2 = self.box
        img = img.copy()
        white_background = np.full_like(img, 255, dtype=np.uint8)
        white_background[y1:y2, x1:x2] = img[y1:y2, x1:x2]
        return white_background

    def increase_size_in_each_dimension(
        self, increase: int, image_size: tuple[int, ...]
    ) -> "BoundingBox":
        return BoundingBox(
            (
                max(self.box[0] - increase, 0),
                max(self.box[1] - increase, 0),
                min(self.box[2] + increase, image_size[1]),
                min(self.box[3] + increase, image_size[0]),
            ),
            self.contours,
            self.debug_id,
        )


def normalized_box(box: cvt.RotatedRect) -> cvt.RotatedRect:
    """The same rectangle, with its angle within 45 degrees of horizontal."""
    (x, y), (width, height), angle = box
    if angle > 135:
        return ((x, y), (width, height), angle - 180)
    if angle < -135:
        return ((x, y), (width, height), angle + 180)
    if angle > 45:
        return ((x, y), (height, width), angle - 90)
    if angle < -45:
        return ((x, y), (height, width), angle + 90)
    return ((x, y), (width, height), angle)


class AngledBoundingBox(AnyPolygon):
    def __init__(
        self, box: cvt.RotatedRect, contours: cvt.MatLike, polygon: Any, debug_id: int = 0
    ):
        super().__init__(polygon)
        self.debug_id = debug_id
        self.contours = contours
        self.box: cvt.RotatedRect = normalized_box(box)
        self.center = self.box[0]
        self.size = self.box[1]
        self._overlap_radius = max(self.size)
        self.angle = self.box[2]
        self.top_left, self.bottom_left, self.top_right, self.bottom_right = (
            calculate_edges_of_rotated_rectangle(self.box)
        )
        self.polygon = polygon

    def is_overlapping(self, other: AnyPolygon) -> bool:
        if not self._can_shapes_possibly_touch(other):
            return False
        # A corner inside the other polygon lies inside both (padded) bounds.
        a, b = self._overlap_bounds, other._overlap_bounds
        if a[0] > b[2] or b[0] > a[2] or a[1] > b[3] or b[1] > a[3]:
            return False
        return do_polygons_overlap(self.polygon, other.polygon)

    def is_overlapping_with_any(self, others: Sequence["AngledBoundingBox"]) -> bool:
        for other in others:
            if self.is_overlapping(other):
                return True
        return False

    def _can_shapes_possibly_touch(self, other: "AnyPolygon") -> bool:
        """
        A fast check if the two shapes can possibly touch. If this returns False,
        the two shapes do not touch.
        If this returns True, the two shapes might touch and further checks are necessary.
        """

        # These shape dimensions are fixed at construction. This hot broad-phase
        # runs hundreds of thousands of times per page; avoid repeated ABC
        # subclass checks and max() calls without changing the distance rule.
        if other._overlap_radius is None:
            raise ValueError(f"Unknown type {type(other)}")
        center1, center2 = self.center, other.center
        major_axis1, major_axis2 = self._overlap_radius, other._overlap_radius

        # Calculate the distance between the centers
        distance = ((center1[0] - center2[0]) ** 2 + (center1[1] - center2[1]) ** 2) ** 0.5

        # If the distance is greater than the sum of the major axes, the rectangles do not overlap
        if distance > major_axis1 + major_axis2:
            return False
        return True

    def __eq__(self, __value: object) -> bool:
        if isinstance(__value, AngledBoundingBox):
            return self.box == __value.box
        else:
            return False

    def __hash__(self) -> int:
        return hash(self.box)

    def __str__(self) -> str:
        return f"{self.box}"

    def __repr__(self) -> str:
        return str(self)

    @abstractmethod
    def draw_onto_image(self, img: NDArray, color: tuple[int, int, int] = (0, 0, 255)) -> None:
        pass


class RotatedBoundingBox(AngledBoundingBox):
    def __init__(self, box: cvt.RotatedRect, contours: cvt.MatLike, debug_id: int = 0):
        super().__init__(box, contours, cv2.boxPoints(box).astype(np.int64), debug_id)

    def draw_onto_image(self, img: NDArray, color: tuple[int, int, int] = (0, 0, 255)) -> None:
        box = cv2.boxPoints(self.box).astype(np.int64)
        cv2.drawContours(img, [box], 0, color, 2)

    def is_intersecting(self, other: "RotatedBoundingBox") -> bool:
        if not self._can_shapes_possibly_touch(other):
            return False
        # TODO: How is this different from is_overlapping?
        return cv2.rotatedRectangleIntersection(self.box, other.box)[0] != cv2.INTERSECT_NONE

    def ensure_min_dimension(self, min_width: int, min_height: int) -> "RotatedBoundingBox":
        return RotatedBoundingBox(
            (
                (self.box[0][0], self.box[0][1]),
                (max(self.box[1][0], min_width), max(self.box[1][1], min_height)),
                self.box[2],
            ),
            self.contours,
            self.debug_id,
        )

    def make_box_thicker(self, thickness: int) -> "RotatedBoundingBox":
        if thickness <= 0:
            return self
        # We tried to move the center by int(thickness / 2), however this gave much worse results
        # for some examples
        # That's possibly a case of an ill defined function, but downstream code depends on the
        # behavior which we have today
        return RotatedBoundingBox(
            (
                (self.box[0][0], self.box[0][1]),
                (self.box[1][0] + thickness, self.box[1][1] + thickness),
                self.box[2],
            ),
            self.contours,
            self.debug_id,
        )

    def move_to_x_horizontal_by(self, x_delta: int) -> "RotatedBoundingBox":
        new_x = self.center[0] + x_delta
        return RotatedBoundingBox(
            ((new_x, self.center[1]), self.box[1], self.box[2]), self.contours, self.debug_id
        )

    def make_box_taller(self, thickness: int) -> "RotatedBoundingBox":
        return RotatedBoundingBox(
            (
                (self.box[0][0], self.box[0][1]),
                (self.box[1][0], self.box[1][1] + thickness),
                self.box[2],
            ),
            self.contours,
            self.debug_id,
        )

    def make_box_taller_keep_center(self, thickness: int) -> "RotatedBoundingBox":
        return RotatedBoundingBox(
            (
                (self.box[0][0], self.box[0][1] - thickness // 2),
                (self.box[1][0], self.box[1][1] + thickness),
                self.box[2],
            ),
            self.contours,
            self.debug_id,
        )

    def extrapolation_terms(self) -> tuple[float, float, float, float, float]:
        """Fixed per-box values used by is_overlapping_extrapolated, computed once."""
        terms = self.__dict__.get("_extrapolation_terms")
        if terms is None:
            terms = (self.box[0][0], self.center[0], self.size[0] // 2,
                     math.tan(self.box[2] * math.pi / 180.0), self.box[0][1])
            self._extrapolation_terms = terms
        return terms

    def get_center_extrapolated(self, x: float) -> float:
        slope = self.__dict__.get("_slope")
        if slope is None:
            slope = self._slope = np.tan(self.box[2] / 180 * np.pi)
        return (x - self.box[0][0]) * slope + self.box[0][1]

    def is_overlapping_extrapolated(self, other: "RotatedBoundingBox", unit_size: float) -> bool:
        # Pick left and right by x-coordinate of the first box corner
        if self.box[0][0] > other.box[0][0]:
            left, right = other, self
        else:
            left, right = self, other

        center_x = (left.center[0] + right.center[0]) * 0.5

        tolerance = constants.tolerance_for_staff_line_detection(unit_size)
        max_gap = constants.max_line_gap_size(unit_size)

        if (
            center_x - left.center[0] - (left.size[0] // 2) > max_gap
            or right.center[0] - center_x - (right.size[0] // 2) > max_gap
        ):
            return False

        # Compute extrapolated y-values, same as get_center_extrapolated but inlined
        left_angle = math.tan(left.box[2] * math.pi / 180.0)
        right_angle = math.tan(right.box[2] * math.pi / 180.0)

        left_y = (center_x - left.box[0][0]) * left_angle + left.box[0][1]
        right_y = (center_x - right.box[0][0]) * right_angle + right.box[0][1]

        return abs(left_y - right_y) <= tolerance

    def to_bounding_box(self) -> BoundingBox:
        return BoundingBox(
            (
                int(self.top_left[0]),
                int(self.top_left[1]),
                int(self.bottom_right[0]),
                int(self.bottom_right[1]),
            ),
            self.contours,
            self.debug_id,
        )


class BoundingEllipse(AngledBoundingBox):
    def __init__(self, box: cvt.RotatedRect, contours: cvt.MatLike, debug_id: int = 0):
        super().__init__(
            box,
            contours,
            cv2.ellipse2Poly(
                (int(box[0][0]), int(box[0][1])),
                (int(box[1][0] / 2), int(box[1][1] / 2)),
                int(box[2]),
                0,
                360,
                1,
            ),
            debug_id,
        )

    def draw_onto_image(self, img: NDArray, color: tuple[int, int, int] = (0, 0, 255)) -> None:
        cv2.ellipse(img, self.box, color=color, thickness=2)

    def make_box_thicker(self, thickness: int) -> "BoundingEllipse":
        return BoundingEllipse(
            (
                (self.box[0][0], self.box[0][1]),
                (self.box[1][0] + thickness, self.box[1][1] + thickness),
                self.box[2],
            ),
            self.contours,
            self.debug_id,
        )

    def make_box_taller(self, thickness: int) -> "RotatedBoundingBox":
        return RotatedBoundingBox(
            (
                (self.box[0][0], self.box[0][1]),
                (self.box[1][0], self.box[1][1] + thickness),
                self.box[2],
            ),
            self.contours,
            self.debug_id,
        )


def _has_box_valid_size(box: cvt.RotatedRect) -> bool:
    return (
        not math.isnan(box[1][0]) and not math.isnan(box[1][1]) and box[1][0] > 0 and box[1][1] > 0
    )


def create_rotated_bounding_boxes(
    img: NDArray,
    skip_merging: bool = False,
    min_size: tuple[int, int] | None = None,
    max_size: tuple[int, int] | None = None,
    thicken_boxes: int | None = None,
) -> list[RotatedBoundingBox]:
    contours, _ = cv2.findContours(img, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[RotatedBoundingBox] = []
    for i, countour in enumerate(contours):
        fitBox = cv2.minAreaRect(countour)
        if not _has_box_valid_size(fitBox):
            continue
        # Test the size before building the box. Most fragments end here.
        size = normalized_box(fitBox)[1]
        if min_size is not None and (size[0] < min_size[0] or size[1] < min_size[1]):
            continue
        if max_size is not None:
            if max_size[0] > 0 and size[0] > max_size[0]:
                continue
            if max_size[1] > 0 and size[1] > max_size[1]:
                continue
        boxes.append(RotatedBoundingBox(fitBox, countour, debug_id=i))
    if skip_merging:
        return boxes
    if thicken_boxes is not None:
        boxes = [box.make_box_thicker(thicken_boxes) for box in boxes]
    return _get_box_for_whole_group(merge_overlaying_bounding_boxes(boxes))


def create_rotated_bounding_box(contour: cvt.MatLike, debug_id: int) -> RotatedBoundingBox:
    box = cv2.minAreaRect(contour)
    return RotatedBoundingBox(box, contour, debug_id=debug_id)


def create_lines(
    img: NDArray,
    threshold: int = 100,
    min_line_length: int = 100,
    max_line_gap: int = 10,
    skip_merging: bool = False,
) -> list[RotatedBoundingBox]:
    lines = cv2.HoughLinesP(
        img, 1, np.pi / 180, threshold, minLineLength=min_line_length, maxLineGap=max_line_gap
    )
    boxes = []
    for i, line in enumerate(lines):
        x1, y1, x2, y2 = line[0]
        contour = np.array([[x1, y1], [x2, y2]])
        box = cv2.minAreaRect(contour)
        if box[1][0] > box[1][1]:
            boxes.append(RotatedBoundingBox(box, contour, debug_id=i))
    if skip_merging:
        return boxes
    return _get_box_for_whole_group(merge_overlaying_bounding_boxes(boxes))


def create_bounding_ellipses(
    img: NDArray,
    skip_merging: bool = False,
    min_size: tuple[int, int] | None = None,
    max_size: tuple[int, int] | None = None,
) -> list[BoundingEllipse]:
    contours, _ = cv2.findContours(img, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for i, countour in enumerate(contours):
        min_length_to_fit_ellipse = 5  # this is a requirement by opencv
        if len(countour) < min_length_to_fit_ellipse:
            continue
        fitBox = cv2.fitEllipse(countour)
        if not _has_box_valid_size(fitBox):
            continue
        box = BoundingEllipse(fitBox, countour, debug_id=i)
        if min_size is not None and (box.size[0] < min_size[0] or box.size[1] < min_size[1]):
            continue
        if max_size is not None and (box.size[0] > max_size[0] or box.size[1] > max_size[1]):
            continue
        boxes.append(box)
    if skip_merging:
        return boxes
    return _get_ellipse_for_whole_group(merge_overlaying_bounding_boxes(boxes))


def _do_groups_overlap(group1: list[AngledBoundingBox], group2: list[AngledBoundingBox]) -> bool:
    for box1 in group1:
        for box2 in group2:
            if box1.is_overlapping(box2):
                return True
    return False


def _merge_groups_recursive(
    groups: list[list[AngledBoundingBox]], step: int
) -> list[list[AngledBoundingBox]]:
    step_limit = 10
    if step > step_limit:
        eprint("Too many steps in _merge_groups_recursive, giving back current results")
        return groups
    number_of_changes = 0
    merged: list[list[AngledBoundingBox]] = []
    used_groups = set()
    for i, group in enumerate(groups):
        match_found = False
        if i in used_groups:
            continue
        for j in range(i + 1, len(groups)):
            if j in used_groups:
                continue
            other_group = groups[j]
            if _do_groups_overlap(group, other_group):
                merged.append(group + other_group)
                number_of_changes += 1
                used_groups.add(j)
                match_found = True
                break
        if not match_found:
            merged.append(group)

    if number_of_changes == 0:
        return merged
    else:
        return _merge_groups_recursive(merged, step + 1)


def _get_ellipse_for_whole_group(groups: list[list[AngledBoundingBox]]) -> list[BoundingEllipse]:
    result = []
    for group in groups:
        complete_contour = np.concatenate([box.contours for box in group])
        box = cv2.minAreaRect(complete_contour)
        result.append(BoundingEllipse(box, complete_contour))
    return result


def _get_box_for_whole_group(groups: list[list[AngledBoundingBox]]) -> list[RotatedBoundingBox]:
    result = []
    for group in groups:
        complete_contour = np.concatenate([box.contours for box in group])
        box = cv2.minAreaRect(complete_contour)
        result.append(RotatedBoundingBox(box, complete_contour))
    return result


class BoundingBoxIndex:
    """Conservative candidate filter; retains input order and exact predicates."""
    def __init__(self, boxes):
        self.boxes = list(boxes)
        self.bounds = np.asarray([box._overlap_bounds for box in self.boxes],
                                 dtype=np.float64).reshape(-1, 4)

    def candidates(self, box):
        left, top, right, bottom = box._overlap_bounds
        b = self.bounds
        keep = (b[:, 0] <= right) & (b[:, 2] >= left) & (b[:, 1] <= bottom) & (b[:, 3] >= top)
        return [self.boxes[i] for i in np.flatnonzero(keep)]


class UnionFind:
    def __init__(self, n: int):
        self.parent: list[int] = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, x: int, y: int) -> None:
        rootX = self.find(x)
        rootY = self.find(y)

        if rootX != rootY:
            # Union by rank to keep the tree flat
            if self.rank[rootX] > self.rank[rootY]:
                self.parent[rootY] = rootX
            elif self.rank[rootX] < self.rank[rootY]:
                self.parent[rootX] = rootY
            else:
                self.parent[rootY] = rootX
                self.rank[rootX] += 1


def _merge_groups_optimized(groups: list[list[AngledBoundingBox]]) -> list[list[AngledBoundingBox]]:
    n = len(groups)
    uf = UnionFind(n)

    # Exclude disjoint group envelopes in bulk. Keep the original i/j order
    # (including union order), and use the unchanged polygon predicate.
    envelopes = np.asarray([
        [min(b._overlap_bounds[0] for b in group),
         min(b._overlap_bounds[1] for b in group),
         max(b._overlap_bounds[2] for b in group),
         max(b._overlap_bounds[3] for b in group)] if group
        else [-np.inf, -np.inf, np.inf, np.inf]
        for group in groups], dtype=np.float64).reshape(-1, 4)
    for i in range(n):
        left, top, right, bottom = envelopes[i]
        b = envelopes[i + 1:]
        keep = (b[:, 0] <= right) & (b[:, 2] >= left) & (b[:, 1] <= bottom) & (b[:, 3] >= top)
        for offset in np.flatnonzero(keep):
            j = i + 1 + int(offset)
            if _do_groups_overlap(groups[i], groups[j]):
                uf.union(i, j)

    # Create merged groups based on the union-find results
    merged_groups: dict[int, list[AngledBoundingBox]] = {}
    for i in range(n):
        root = uf.find(i)
        if root not in merged_groups:
            merged_groups[root] = []
        merged_groups[root].extend(groups[i])

    return list(merged_groups.values())


def merge_overlaying_bounding_boxes(
    boxes: Sequence[AngledBoundingBox],
) -> list[list[AngledBoundingBox]]:
    initial_groups: list[list[AngledBoundingBox]] = []
    for box in boxes:
        initial_groups.append([box])
    return _merge_groups_optimized(initial_groups)
