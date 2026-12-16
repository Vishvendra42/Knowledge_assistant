import numpy as np

from app.ocr import reading_order


def test_columns_are_not_interleaved_by_ocr() -> None:
    lines = [(5, 95, 0, "Title")]
    for y in range(1, 9):
        lines.extend([(5, 47, y, f"L{y}"), (52, 95, y, f"R{y}")])
    lines.append((5, 95, 10, "Footnote"))
    boxes = np.array([[[x, y], [right, y], [right, y + 1], [x, y + 1]] for x, right, y, _ in lines])
    text = reading_order(boxes, tuple(line[3] for line in lines), 100)
    assert text.splitlines() == [
        "Title",
        *(f"L{i}" for i in range(1, 9)),
        *(f"R{i}" for i in range(1, 9)),
        "Footnote",
    ]


def test_single_column_keeps_original_order() -> None:
    boxes = np.array([[[0, y], [100, y], [100, y + 1], [0, y + 1]] for y in range(3)])
    assert reading_order(boxes, ("First", "Next", "Last"), 100) == "First\nNext\nLast"
