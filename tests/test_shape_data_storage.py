"""Storage invariants across copying, serialization and dataclass replacement."""

from copy import deepcopy
from dataclasses import replace
import pickle
import unittest

import numpy as np

from approximation.result import ShapeFunctionData
from approximation.meshfree.geometry import RkpmApproximationData


class TestShapeDataStorage(unittest.TestCase):
    def setUp(self):
        self.data = ShapeFunctionData(
            supports=([0, 2], [1]), values=([0.4, 0.6], [1.0]),
            gradients=(np.ones((2, 2)), np.ones((1, 2))),
            hessians=(np.ones((2, 2, 2)), np.ones((1, 2, 2))),
            third_derivatives=(np.ones((2, 2, 2, 2)), np.ones((1, 2, 2, 2))))

    def assert_pool(self, data):
        self.assertFalse(data.offsets.flags.writeable)
        for name in ("supports", "values", "gradients", "hessians",
                     "third_derivatives"):
            flat = getattr(data, "flat_"+name)
            views = getattr(data, name)
            if flat is None:
                self.assertIsNone(views)
                continue
            self.assertFalse(flat.flags.writeable)
            for point, view in enumerate(views):
                self.assertTrue(np.shares_memory(flat, view))
                self.assertFalse(view.flags.writeable)
                np.testing.assert_array_equal(view, flat[data.point_slice(point)])

    def test_copy_and_pickle_rebuild_readonly_views(self):
        for copy_data in (deepcopy, pickle_roundtrip):
            with self.subTest(operation=copy_data.__name__):
                result = copy_data(self.data)
                self.assert_pool(result)
                for name in ("supports", "values", "gradients", "hessians",
                             "third_derivatives"):
                    source = getattr(self.data, "flat_"+name)
                    target = getattr(result, "flat_"+name)
                    np.testing.assert_array_equal(target, source)
                    self.assertFalse(np.shares_memory(source, target))

    def test_replace_rebuilds_pools_and_validates_changed_fields(self):
        self.assert_pool(replace(self.data))
        updated = replace(self.data, values=([0.2, 0.8], [2.0]),
                          third_derivatives=None)
        self.assert_pool(updated)
        np.testing.assert_array_equal(updated.flat_values, [0.2, 0.8, 2.0])
        np.testing.assert_array_equal(self.data.flat_values, [0.4, 0.6, 1.0])
        with self.assertRaises(ValueError):
            replace(self.data, values=([1.0], [2.0]))

    def test_optional_derivatives_and_empty_data_roundtrip(self):
        for data in (ShapeFunctionData(([0],), ([1.0],)),
                     ShapeFunctionData((), ())):
            for copy_data in (deepcopy, pickle_roundtrip, replace):
                with self.subTest(count=len(data), operation=copy_data.__name__):
                    result = copy_data(data)
                    self.assert_pool(result)
                    np.testing.assert_array_equal(result.offsets, data.offsets)

    def test_rkpm_implicit_gradient_pool_survives_roundtrip(self):
        for implicit in (None, (np.ones((2, 2)), np.ones((1, 2)))):
            data = RkpmApproximationData.from_arrays(
                evaluation_points=np.zeros((2, 2)),
                supports=self.data.supports, values=self.data.values,
                gradients=self.data.gradients, hessians=self.data.hessians,
                implicit_gradients=implicit)
            for copy_data in (deepcopy, pickle_roundtrip, replace):
                with self.subTest(operation=copy_data.__name__, implicit=implicit is not None):
                    result = copy_data(data)
                    self.assert_pool(result.shape_data)
                    if implicit is None:
                        self.assertIsNone(result.flat_implicit_gradients)
                        continue
                    flat = result.flat_implicit_gradients
                    self.assertFalse(flat.flags.writeable)
                    for point, view in enumerate(result.implicit_gradients):
                        self.assertTrue(np.shares_memory(view, flat))
                        self.assertFalse(view.flags.writeable)
                        np.testing.assert_array_equal(view, implicit[point])


def pickle_roundtrip(value):
    return pickle.loads(pickle.dumps(value))
