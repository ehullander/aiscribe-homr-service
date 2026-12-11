import math
import unittest
import numpy as np
from homr.bounding_boxes import AnyPolygon,BoundingBox,BoundingEllipse,RotatedBoundingBox


def reference(one,two):
    center1,axes1,_=one.box
    if isinstance(two,BoundingBox):center2,axes2,_=two.rotated_box
    elif isinstance(two,RotatedBoundingBox) or isinstance(two,BoundingEllipse):center2,axes2,_=two.box
    else:raise ValueError('Unknown type')
    distance=((center1[0]-center2[0])**2+(center1[1]-center2[1])**2)**.5
    return distance<=max(axes1)+max(axes2)


class OverlapTests(unittest.TestCase):
    def test_random_shapes_retain_the_exact_broad_phase(self):
        rng=np.random.default_rng(1129)
        contour=np.array([[[0,0]],[[1,0]],[[1,1]],[[0,1]]],np.int32)
        for _ in range(2000):
            xy=rng.uniform(-2000,2000,(2,2));sizes=rng.uniform(.01,500,(2,2))
            one=RotatedBoundingBox((tuple(xy[0]),tuple(sizes[0]),float(rng.uniform(-180,180))),contour)
            for cls in (RotatedBoundingBox,BoundingEllipse):
                two=cls((tuple(xy[1]),tuple(sizes[1]),float(rng.uniform(-180,180))),contour)
                self.assertEqual(one._can_shapes_possibly_touch(two),reference(one,two))
            x,y=xy[1];w,h=sizes[1]
            two=BoundingBox((x,y,x+w,y+h),contour)
            self.assertEqual(one._can_shapes_possibly_touch(two),reference(one,two))

    def test_exact_boundary_and_subclass(self):
        class Subclass(RotatedBoundingBox):pass
        contour=np.array([[[0,0]],[[1,0]],[[1,1]]],np.int32)
        one=RotatedBoundingBox(((0.,0.),(10.,5.),0.),contour)
        for x in (math.nextafter(20.,0.),20.,math.nextafter(20.,math.inf)):
            two=Subclass(((x,0.),(10.,5.),0.),contour)
            self.assertEqual(one._can_shapes_possibly_touch(two),reference(one,two))
        class Unknown(AnyPolygon):
            def draw_onto_image(self,*args):pass
        with self.assertRaises(ValueError):one._can_shapes_possibly_touch(Unknown(contour))

if __name__=='__main__':unittest.main()
