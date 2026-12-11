# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Form field slots on pages without AcroForm widgets, from a page image.

The detector is FFDNet-L (a YOLO11 model trained on CommonForms), fine-tuned
on rendered form pages and exported to ONNX, so it runs with onnxruntime and
no training framework. The pre- and post-processing reproduce what the
training framework's predictor does around the network (checked box by box
on 2,472 page images): letterbox to ``IMGSZ`` (aspect kept, padding to a
multiple of the stride, value 114, OpenCV bilinear resize), RGB in [0, 1],
best class per box, class-aware greedy NMS, boxes back to image pixels.

Each detection becomes a ``PdfWidget`` without value, so the keying treats it
as a native widget: a text box as ``/Tx``, a check box as ``/Btn``, a
signature as ``/Sig``. The widgets are in the reading order of the CommonForms
tools: rows of boxes whose tops lie within 1 % of the page height, each row
from left to right.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from docling_core.types.doc import BoundingBox, CoordOrigin
from docling_core.types.doc.page import BoundingRectangle, PdfWidget

_log = logging.getLogger(__name__)

IMGSZ = 1216  # network input size the model was trained and checked at
RENDER_SCALE = 2.0  # page image scale (pixels per point) the model was checked on
CONFIDENCE = 0.25  # chosen on a validation slice of native pages
NMS_IOU = 0.1
MAX_DET = 2000
_MAX_NMS = 30000
_MAX_WH = 7680  # class offset for class-aware NMS
_PAD = 114
FIELD_TYPES = {0: "/Tx", 1: "/Btn", 2: "/Sig"}  # TextBox, ChoiceButton, Signature


def letterbox(rgb: np.ndarray, imgsz: int, stride: int) -> np.ndarray:
    """(H, W, 3) uint8 RGB -> (1, 3, H', W') float32 network input."""
    import cv2

    h, w = rgb.shape[:2]
    r = min(imgsz / h, imgsz / w)
    new_w, new_h = round(w * r), round(h * r)
    dw = float(np.mod(imgsz - new_w, stride)) / 2
    dh = float(np.mod(imgsz - new_h, stride)) / 2
    top, bottom = round(dh - 0.1), round(dh + 0.1)
    left, right = round(dw - 0.1), round(dw + 0.1)
    if (w, h) != (new_w, new_h):
        # resized in BGR order, as the predictor does: bilinear on uint8 is
        # per channel, but kept identical on purpose
        bgr = cv2.resize(
            np.ascontiguousarray(rgb[:, :, ::-1]),
            (new_w, new_h),
            interpolation=cv2.INTER_LINEAR,
        )
        rgb = bgr[:, :, ::-1]
    out = np.full((new_h + top + bottom, new_w + left + right, 3), _PAD, dtype=np.uint8)
    out[top : top + new_h, left : left + new_w] = rgb
    return np.ascontiguousarray(out.transpose(2, 0, 1)[None]).astype(np.float32) / 255


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thres: float) -> np.ndarray:
    """Greedy NMS by descending score; drops boxes with IoU above the threshold."""
    order = np.argsort(-scores, kind="stable")
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        iw = np.clip(np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]), 0, None)
        ih = np.clip(np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]), 0, None)
        inter = iw * ih
        order = rest[inter / (areas[i] + areas[rest] - inter) <= iou_thres]
    return np.asarray(keep, dtype=np.int64)


def decode(
    pred: np.ndarray,
    in_hw: tuple[int, int],
    image_hw: tuple[int, int],
    conf: float,
    iou: float = NMS_IOU,
    max_det: int = MAX_DET,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Network output (1, 4 + classes, N) -> boxes in image pixels, classes, scores."""
    x = pred[0].T.astype(np.float32)
    scores = x[:, 4:].max(1)
    x, scores = x[scores > conf], scores[scores > conf]
    if not len(x):
        return np.zeros((0, 4), np.float32), np.zeros(0, np.int64), scores
    cx, cy, w, h = x[:, 0], x[:, 1], x[:, 2], x[:, 3]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
    classes = x[:, 4:].argmax(1)
    if len(scores) > _MAX_NMS:
        top = np.argsort(-scores, kind="stable")[:_MAX_NMS]
        boxes, classes, scores = boxes[top], classes[top], scores[top]
    offset = (classes[:, None] * _MAX_WH).astype(np.float32)
    keep = nms(boxes + offset, scores, iou)[:max_det]
    boxes, classes, scores = boxes[keep], classes[keep], scores[keep]
    gain = min(in_hw[0] / image_hw[0], in_hw[1] / image_hw[1])
    pad_x = round((in_hw[1] - round(image_hw[1] * gain)) / 2 - 0.1)
    pad_y = round((in_hw[0] - round(image_hw[0] * gain)) / 2 - 0.1)
    boxes = boxes.copy()
    boxes[:, [0, 2]] -= pad_x
    boxes[:, [1, 3]] -= pad_y
    boxes /= gain
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, image_hw[1])
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, image_hw[0])
    return boxes, classes, scores


def reading_order(boxes: list[BoundingBox], width: float, height: float) -> list[int]:
    """Rows of boxes whose tops are within 1 % of the page height, left to right."""
    tops = [round(box.t / height, 3) for box in boxes]
    lefts = [box.l / width for box in boxes]
    ranked = sorted(range(len(boxes)), key=lambda i: (tops[i], lefts[i]))
    rows: list[list[int]] = []
    for i in ranked:
        if rows and abs(boxes[i].t / height - boxes[rows[-1][0]].t / height) < 0.01:
            rows[-1].append(i)
        else:
            rows.append([i])
    return [i for row in rows for i in sorted(row, key=lambda j: lefts[j])]


class FormFieldDetector:
    """FFDNet through onnxruntime: a page image -> unvalued widgets."""

    def __init__(
        self,
        model_path: Path,
        num_threads: int = 4,
        confidence: float = CONFIDENCE,
    ) -> None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = num_threads
        options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(model_path), options, providers=["CPUExecutionProvider"]
        )
        self._input = self._session.get_inputs()[0].name
        meta = self._session.get_modelmeta().custom_metadata_map
        self._stride = int(float(meta.get("stride", 32)))
        self.confidence = confidence

    def detect(self, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Boxes in image pixels, classes and scores above the confidence."""
        tensor = letterbox(rgb, IMGSZ, self._stride)
        pred = self._session.run(None, {self._input: tensor})[0]
        return decode(pred, tensor.shape[2:], rgb.shape[:2], self.confidence)

    def widgets(
        self, rgb: np.ndarray, page_width: float, page_height: float
    ) -> list[PdfWidget]:
        """Unvalued widgets in page points (top-left origin), in reading order."""
        boxes, classes, _ = self.detect(rgb)
        sx = page_width / rgb.shape[1]
        sy = page_height / rgb.shape[0]
        found = [
            (
                BoundingBox(
                    l=float(b[0]) * sx,
                    t=float(b[1]) * sy,
                    r=float(b[2]) * sx,
                    b=float(b[3]) * sy,
                    coord_origin=CoordOrigin.TOPLEFT,
                ),
                FIELD_TYPES[int(c)],
            )
            for b, c in zip(boxes, classes)
        ]
        order = reading_order([box for box, _ in found], page_width, page_height)
        return [
            PdfWidget(
                index=index,
                rect=BoundingRectangle.from_bounding_box(found[j][0]),
                widget_field_type=found[j][1],
            )
            for index, j in enumerate(order)
        ]
