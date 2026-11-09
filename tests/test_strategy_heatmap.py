import numpy as np

from strategy_heatmap import cell_boundary_segments


def test_uniform_grid_has_no_boundary():
    assert cell_boundary_segments(np.ones((3, 4))) == []


def test_vertical_split_runs_along_column_edge():
    grid = np.array([[1, 1, 0],
                     [1, 1, 0]])
    segs = sorted(cell_boundary_segments(grid))
    assert segs == [((1.5, -0.5), (1.5, 0.5)), ((1.5, 0.5), (1.5, 1.5))]


def test_horizontal_split_runs_along_row_edge():
    grid = np.array([[0, 0],
                     [1, 1]])
    segs = sorted(cell_boundary_segments(grid))
    assert segs == [((-0.5, 0.5), (0.5, 0.5)), ((0.5, 0.5), (1.5, 0.5))]


def test_segments_lie_on_cell_edges():
    rng = np.random.default_rng(0)
    grid = rng.integers(0, 2, size=(10, 17))
    for (x0, y0), (x1, y1) in cell_boundary_segments(grid):
        for v in (x0, y0, x1, y1):
            assert v % 1 == 0.5                    # always a half-integer, i.e. an edge
        assert abs(x1 - x0) + abs(y1 - y0) == 1    # exactly one cell side long
