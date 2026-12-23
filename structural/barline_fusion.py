import numpy as np

def ordered_staff_trace(trace):
    """HOMR's joined anchors can overlap; interpolation requires increasing x."""
    groups = {}
    for point in trace:
        groups.setdefault(float(point['x']), []).append(point)
    # Nearly every x has one point, which is its own median.
    middle = lambda points, key: float(points[0][key]) + 0. if len(points) == 1 else float(np.median([p[key] for p in points]))
    return [dict(x=x, top=middle(points, 'top'), bottom=middle(points, 'bottom'))
            for x, points in sorted(groups.items())]


