"""Local OCR for pages without a usable text layer. Load the bundled models only for scans."""

from functools import cache
from threading import Lock

import numpy as np

# PDFium is not thread safe, and RapidOCR shares mutable inference state between calls.
_lock = Lock()


@cache
def _engine():
    from rapidocr import RapidOCR

    return RapidOCR(
        params={
            "Global.log_level": "warning",
            "EngineConfig.onnxruntime.intra_op_num_threads": 4,
            "EngineConfig.onnxruntime.inter_op_num_threads": 1,
            "Det.limit_type": "max",
            "Det.limit_side_len": 1300,
        }
    )


def reading_order(boxes: np.ndarray, texts: tuple[str, ...], width: int) -> str:
    """Read two-column scans down each column, keeping spanning titles and footnotes in place."""
    left = boxes[:, :, 0].min(axis=1) / width
    right = boxes[:, :, 0].max(axis=1) / width
    y = boxes[:, :, 1].mean(axis=1)
    # Scans can be skewed. Look for clusters of substantial lines on both sides,
    # allowing their edges to overlap slightly at the gutter.
    body = right - left > 0.2
    lcol = body & (right < 0.56) & (left < 0.25)
    rcol = body & (left > 0.39) & (right > 0.7)
    spanning = (left < 0.35) & (right > 0.65)
    if min(lcol.sum(), rcol.sum()) < max(3, spanning.sum()):
        return "\n".join(texts)

    split = (np.median(right[lcol]) + np.median(left[rcol])) / 2
    start = max(y[lcol].min(), y[rcol].min())
    end = min(y[lcol].max(), y[rcol].max())
    if start >= end:
        return "\n".join(texts)
    # Include the earlier column's first lines and the later column's last lines.
    top = max(y[spanning & (y < start)], default=-np.inf)
    bottom = min(y[spanning & (y > end)], default=np.inf)

    def order(i: int) -> tuple[int, float]:
        if y[i] <= top or y[i] >= bottom:
            return (0 if y[i] <= top else 3, y[i])
        return (1 if (left[i] + right[i]) / 2 < split else 2, y[i])

    return "\n".join(texts[i] for i in sorted(range(len(texts)), key=order))


def read_scans(data: bytes, page_numbers: list[int]) -> dict[int, str]:
    import pypdfium2 as pdfium

    result = {}
    with _lock, pdfium.PdfDocument(data) as pdf:
        engine = _engine()
        for number in page_numbers:
            page = pdf[number - 1]
            # Bound memory even for unusually large page dimensions.
            bitmap = page.render(scale=min(3, 2000 / max(page.get_size())))
            try:
                output = engine(bitmap.to_pil())
                if output.txts and output.boxes is not None:
                    result[number] = reading_order(output.boxes, output.txts, bitmap.width)
            finally:
                bitmap.close()
                page.close()
    return result
