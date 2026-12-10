"""Bulk node tag/point-count access works with both polytope bulk-node interfaces.

Newer polytope exposes a per-point tag table through ``tags_of_point(i)`` and ``point_count``;
polytope 2.1.21 exposes a ``point_tags`` list (one set of tags per point) and ``point_count``.
Either way the per-point tags are read, never the union kept in ``node.tags``.
"""

import numpy as np
import pytest

from covjsonkit.encoder.encoder import (
    bulk_flat_result,
    bulk_point_count,
    bulk_point_results,
    bulk_point_tags,
    is_bulk_node,
)

COORDS = np.array([[48.0, 11.0], [49.0, 11.5], [50.0, 12.0]])
PER_POINT = [{(1, "A"), (2, "B")}, set(), {(0, "C")}]
EXPECTED_TAGS = [[(1, "A"), (2, "B")], [], [(0, "C")]]
RESULT = [np.array([1.0, 2.0, 3.0]), np.array([10.0, 20.0, 30.0])]


class NewInterfaceNode:
    """Per-point table via ``tags_of_point``, count via ``point_count``."""

    def __init__(self):
        self.coordinates = COORDS
        self.result = RESULT
        self.tags = set().union(*PER_POINT)

    @property
    def point_count(self):
        return len(self.coordinates)

    def tags_of_point(self, i):
        return PER_POINT[i]


class Polytope2121Node:
    """Per-point table via the ``point_tags`` list, count via ``point_count``."""

    def __init__(self):
        self.coordinates = COORDS
        self.result = RESULT
        self.tags = set().union(*PER_POINT)
        self.point_tags = [set(tags) for tags in PER_POINT]

    @property
    def point_count(self):
        return len(self.coordinates)


class NoCountNode:
    """``point_tags`` only: the point count comes from the coordinates."""

    def __init__(self):
        self.coordinates = COORDS
        self.result = RESULT
        self.tags = set().union(*PER_POINT)
        self.point_tags = [set(tags) for tags in PER_POINT]


class UntaggedNode:
    """No per-point table at all (the node-wide union, if any, must not be used)."""

    def __init__(self):
        self.coordinates = COORDS
        self.result = RESULT
        self.tags = {(0, "union")}


NODES = [NewInterfaceNode, Polytope2121Node, NoCountNode]


@pytest.mark.parametrize("factory", NODES, ids=lambda f: f.__name__)
def test_bulk_point_tags_per_point(factory):
    node = factory()
    # Union of tags is on ``node.tags``, but each point only gets its own
    assert node.tags == {(0, "C"), (1, "A"), (2, "B")}
    assert bulk_point_tags(node) == EXPECTED_TAGS


@pytest.mark.parametrize("factory", NODES, ids=lambda f: f.__name__)
def test_bulk_point_count_and_results(factory):
    node = factory()
    assert bulk_point_count(node) == 3
    assert bulk_flat_result(node) == [1.0, 2.0, 3.0, 10.0, 20.0, 30.0]
    assert list(bulk_point_results(node)) == [
        (48.0, 11.0, [1.0, 10.0]),
        (49.0, 11.5, [2.0, 20.0]),
        (50.0, 12.0, [3.0, 30.0]),
    ]


@pytest.mark.parametrize("factory", NODES, ids=lambda f: f.__name__)
def test_empty_result_uses_point_count(factory):
    node = factory()
    node.result = []
    assert bulk_flat_result(node) == [None] * 3
    assert [r for _, _, r in bulk_point_results(node)] == [[None]] * 3


def test_untagged_node_has_no_point_tags():
    node = UntaggedNode()
    assert bulk_point_tags(node) == [[], [], []]
    assert bulk_point_count(node) == 3


def test_tags_sorted_by_request_index():
    node = Polytope2121Node()
    node.point_tags[0] = {(5, "Z"), (3, None), (4, "Y")}
    assert bulk_point_tags(node)[0] == [(3, None), (4, "Y"), (5, "Z")]


def test_real_bulk_node_per_point_tags():
    """The installed polytope's real bulk node, whichever interface it has."""
    from polytope_feature.datacube.tensor_index_tree import BulkMergedTensorIndexNode

    node = BulkMergedTensorIndexNode(("latitude", "longitude"), COORDS, [0, 1, 2], point_tags=PER_POINT)
    assert is_bulk_node(node)
    assert bulk_point_count(node) == 3
    assert bulk_point_tags(node) == EXPECTED_TAGS
