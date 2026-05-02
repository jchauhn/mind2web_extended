from __future__ import annotations

import math
from dataclasses import dataclass

from .data import Row
from .parse import Prediction

VIEWPORT_WIDTH = 1280
AREA_TOLERANCE = 0.10  # 10% pad. arbitrary, felt right.


@dataclass
class Score:
    element: bool
    op: bool
    value: bool
    step: bool
    parse_ok: bool


def _norm(s: str | None) -> str:
    return (s or "").strip().lower()


def grade(pred: Prediction, row: Row) -> Score:
    element_ok = pred.element_id is not None and pred.element_id in row.gt_element_ids
    op_ok = pred.action is not None and pred.action == row.gt_op

    # value only matters for TYPE/SELECT; CLICK is a freebie
    if row.gt_op == "CLICK":
        value_ok = True
    elif row.gt_op in ("TYPE", "SELECT") and row.gt_value:
        value_ok = _norm(pred.value) == _norm(row.gt_value)
    else:
        value_ok = pred.value is None or _norm(pred.value) == ""

    step_ok = element_ok and op_ok and value_ok
    return Score(element_ok, op_ok, value_ok, step_ok, pred.parse_ok)


def _expand_rect(x1: float, y1: float, x2: float, y2: float,
                 area_factor: float = 1.0 + AREA_TOLERANCE
                 ) -> tuple[float, float, float, float]:
    linear = math.sqrt(area_factor)
    pad_x = (x2 - x1) * (linear - 1) / 2
    pad_y = (y2 - y1) * (linear - 1) / 2
    return (x1 - pad_x, y1 - pad_y, x2 + pad_x, y2 + pad_y)


def grade_image(pred: Prediction, row: Row) -> Score:
    element_ok = False
    if (pred.x is not None and pred.y is not None
            and row.image_size and row.candidates_bbox):
        image_w = row.image_size[0]
        scale = image_w / VIEWPORT_WIDTH
        bbox_by_id = {bid: (x, y, w, h) for bid, x, y, w, h in row.candidates_bbox}
        # import pdb; pdb.set_trace()
        for gt_id in row.gt_element_ids:
            css = bbox_by_id.get(gt_id)
            if not css:
                continue
            cx, cy, cw, ch = css
            x1, y1 = cx * scale, cy * scale
            x2, y2 = (cx + cw) * scale, (cy + ch) * scale
            ex1, ey1, ex2, ey2 = _expand_rect(x1, y1, x2, y2)
            # print(f"gt={gt_id} rect=({ex1:.0f},{ey1:.0f},{ex2:.0f},{ey2:.0f}) pred=({pred.x},{pred.y})")
            if ex1 <= pred.x <= ex2 and ey1 <= pred.y <= ey2:
                element_ok = True
                break

    op_ok = pred.action is not None and pred.action == row.gt_op

    if row.gt_op == "CLICK":
        value_ok = True
    elif row.gt_op in ("TYPE", "SELECT") and row.gt_value:
        value_ok = _norm(pred.value) == _norm(row.gt_value)
    else:
        value_ok = pred.value is None or _norm(pred.value) == ""

    step_ok = element_ok and op_ok and value_ok
    return Score(element_ok, op_ok, value_ok, step_ok, pred.parse_ok)


def aggregate(scores: list[Score]) -> dict:
    n = len(scores)
    denom = n or 1
    element_n = sum(s.element for s in scores)
    op_n = sum(s.op for s in scores)
    value_n = sum(s.value for s in scores)
    step_n = sum(s.step for s in scores)
    parse_n = sum(s.parse_ok for s in scores)
    return {
        "n": n,
        "element_n": element_n,
        "element_acc": element_n / denom,
        "op_n": op_n,
        "op_acc": op_n / denom,
        "value_n": value_n,
        "value_acc": value_n / denom,
        "step_n": step_n,
        "step_acc": step_n / denom,
        "parse_n": parse_n,
        "parse_rate": parse_n / denom,
    }
