"""区域排序测试"""
import numpy as np

from core.extraction.sorter import RegionSorter


def _make_grid(rows, angle_deg=0.0):
    angle = np.radians(angle_deg)
    cos_a = np.cos(angle)
    sin_a = np.sin(angle)
    props = []

    for row_index, columns in enumerate(rows):
        for col_index in columns:
            x = col_index * 50.0 + 40.0
            y = row_index * 40.0 + 30.0
            rotated_x = x * cos_a - y * sin_a
            rotated_y = x * sin_a + y * cos_a
            props.append({
                "id": len(props) + 1,
                "centroid": (rotated_y, rotated_x),
                "label": (row_index, col_index),
            })

    return props


class TestRegionSorter:
    def test_fixed_mode_keeps_existing_behavior(self):
        props = _make_grid([list(range(10)) for _ in range(3)])
        sorted_props = RegionSorter(items_per_row=10).sort(props)

        assert [p["sorted_id"] for p in sorted_props] == list(range(1, 31))
        assert [p["label"] for p in sorted_props] == [
            (row, col) for row in range(3) for col in range(10)
        ]

    def test_gap_mode_does_not_merge_rows_when_one_item_is_missing(self):
        rows = [list(range(10)), list(range(9)), list(range(10))]
        props = _make_grid(rows)

        sorted_props = RegionSorter(
            items_per_row=10,
            allow_gaps=True,
        ).sort(props)

        assert [p["label"] for p in sorted_props] == [
            (row, col) for row, columns in enumerate(rows) for col in columns
        ]
        # 空缺位不补号，编号只分配给实际检测到的区域。
        assert [p["sorted_id"] for p in sorted_props] == list(range(1, 30))

    def test_gap_mode_handles_rotated_grid_and_several_gaps(self):
        rows = [
            [0, 1, 2, 3, 5, 6, 7, 8, 9],
            [0, 1, 2, 3, 4, 5, 7, 8, 9],
            [0, 2, 3, 4, 5, 6, 7, 8, 9],
            [0, 1, 2, 3, 4, 5, 6, 8, 9],
        ]
        props = _make_grid(rows, angle_deg=-12.0)

        sorted_props = RegionSorter(
            items_per_row=10,
            allow_gaps=True,
        ).sort(props)

        assert [p["label"] for p in sorted_props] == [
            (row, col) for row, columns in enumerate(rows) for col in columns
        ]
