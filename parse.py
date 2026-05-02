from __future__ import annotations

import re
from dataclasses import dataclass

_ELEMENT_RE = re.compile(r"Element\s*[:=]\s*([^,\n]+)", re.IGNORECASE)
_ACTION_RE = re.compile(r"Action\s*[:=]\s*(CLICK|TYPE|SELECT)", re.IGNORECASE)
_VALUE_RE = re.compile(r"Value\s*[:=]\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)
_X_RE = re.compile(r"\bX\s*[:=]\s*(-?\d+)", re.IGNORECASE)
_Y_RE = re.compile(r"\bY\s*[:=]\s*(-?\d+)", re.IGNORECASE)

_ID_CLEAN_RE = re.compile(r"[^\d]")


@dataclass
class Prediction:
    element_id: str | None
    action: str | None
    value: str | None
    parse_ok: bool
    raw: str
    x: int | None = None
    y: int | None = None


def _clean_element(raw: str) -> str | None:
    raw = raw.strip().strip("`<>\"' ")
    raw = raw.replace("backend_node_id", "").lstrip("=:").strip()
    digits = _ID_CLEAN_RE.sub("", raw)
    return digits or None


_QUOTED_RE = re.compile(r'^[`"\'](.*?)[`"\']')


def _clean_value(raw: str) -> str | None:
    v = raw.strip()
    if not v:
        return None
    m = _QUOTED_RE.match(v)
    if m:
        inner = m.group(1).strip()
        return None if inner.upper() in ("NULL", "NONE", "") else inner
    first = v.split(maxsplit=1)[0].strip("`,.;:\"'")
    if first.upper() in ("NULL", "NONE"):
        return None
    return v


def parse_response(text: str) -> Prediction:
    if not text:
        return Prediction(None, None, None, False, text)
    cleaned = text.strip()
    # strip ``` fence if model wrapped its answer
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\n?|\n?```$", "", cleaned).strip()

    # last match wins -- reasoning models love to hedge mid-thought
    el_matches = _ELEMENT_RE.findall(cleaned)
    ac_matches = _ACTION_RE.findall(cleaned)
    va_matches = _VALUE_RE.findall(cleaned)

    element_id = _clean_element(el_matches[-1]) if el_matches else None
    action = ac_matches[-1].upper() if ac_matches else None
    value = _clean_value(va_matches[-1]) if va_matches else None

    # import pdb; pdb.set_trace()
    ok = element_id is not None and action is not None
    return Prediction(element_id, action, value, ok, text)


def parse_image_response(text: str) -> Prediction:
    if not text:
        return Prediction(None, None, None, False, text)
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\n?|\n?```$", "", cleaned).strip()

    ac_matches = _ACTION_RE.findall(cleaned)
    va_matches = _VALUE_RE.findall(cleaned)
    x_matches = _X_RE.findall(cleaned)
    y_matches = _Y_RE.findall(cleaned)

    action = ac_matches[-1].upper() if ac_matches else None
    value = _clean_value(va_matches[-1]) if va_matches else None
    x = int(x_matches[-1]) if x_matches else None
    y = int(y_matches[-1]) if y_matches else None

    # print(f"img-parse: action={action} x={x} y={y} value={value!r}")
    ok = action is not None and x is not None and y is not None
    return Prediction(None, action, value, ok, text, x=x, y=y)
