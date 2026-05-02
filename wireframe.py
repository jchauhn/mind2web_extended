from __future__ import annotations

import io
import logging
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

log = logging.getLogger(__name__)

VIEWPORT_WIDTH = 1280  # mind2web bbox space
BOX_COLOR = "#3388FF"
LABEL_BG = "#3388FF"
LABEL_FG = "#FFFFFF"
BOX_WIDTH = 2

PRED_COLOR = "#FF2222"
GT_BOX_COLOR = "#22CC22"
GT_FILL_RGBA = (34, 204, 34, 90)
PRED_DOT_RADIUS = 9


def _compute_scale(image_width: int, viewport_width: int = VIEWPORT_WIDTH) -> float:
    return image_width / viewport_width


def _sort_by_area_desc(
    candidates: list[tuple[str, float, float, float, float]],
) -> list[tuple[str, float, float, float, float]]:
    return sorted(candidates, key=lambda c: c[3] * c[4], reverse=True)


def _get_font(size: int = 11) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    # try a couple paths, fall back to PIL default
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        try:
            return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
        except OSError:
            return ImageFont.load_default()


def _filter_covered_parents(
    candidates: list[tuple[str, float, float, float, float]],
    threshold: float,
    protected_ids: set[str] | None = None,
) -> tuple[list[tuple[str, float, float, float, float]], set[str]]:
    n = len(candidates)
    areas = [w * h for _, _, _, w, h in candidates]
    rects = [(x, y, x + w, y + h) for _, x, y, w, h in candidates]
    drop: set[int] = set()
    rescued: set[str] = set()
    protected_ids = protected_ids or set()

    # O(n^2). n is usually <500 so meh.
    for i in range(n):
        if areas[i] <= 0:
            drop.add(i)
            continue
        ix1, iy1, ix2, iy2 = rects[i]
        child_area_sum = 0.0
        for j in range(n):
            if i == j:
                continue
            jx1, jy1, jx2, jy2 = rects[j]
            if jx1 >= ix1 and jy1 >= iy1 and jx2 <= ix2 and jy2 <= iy2:
                child_area_sum += areas[j]
        if child_area_sum / areas[i] >= threshold:
            bid_i = candidates[i][0]
            if bid_i in protected_ids:
                rescued.add(bid_i)
            else:
                drop.add(i)

    return [c for idx, c in enumerate(candidates) if idx not in drop], rescued


def render_wireframe(
    screenshot_bytes: bytes,
    candidates: list[tuple[str, float, float, float, float]],
    action_uid: str = "",
    coverage_threshold: float = 0.0,
    protected_ids: set[str] | None = None,
) -> bytes:
    img = Image.open(io.BytesIO(screenshot_bytes)).convert("RGB")
    scale = _compute_scale(img.width)
    short = action_uid[:8] if action_uid else ""
    pre_ids = {bid for bid, *_ in candidates}
    protected_ids = protected_ids or set()
    gt_present_pre = bool(protected_ids & pre_ids)
    log.info("wireframe: uid=%s scale=%.3f image=%dx%d candidates=%d "
             "gt_in_candidates=%s",
             short, scale, img.width, img.height, len(candidates),
             gt_present_pre)
    if protected_ids and not gt_present_pre:
        log.warning("wireframe: uid=%s GT %s missing from pos+neg bboxes",
                    short, sorted(protected_ids))

    # import pdb; pdb.set_trace()
    if coverage_threshold > 0:
        candidates, rescued = _filter_covered_parents(
            candidates, coverage_threshold, protected_ids=protected_ids)
        post_ids = {bid for bid, *_ in candidates}
        log.info("wireframe: after coverage filter (>=%.0f%%): %d candidates "
                 "gt_in_final=%s",
                 coverage_threshold * 100, len(candidates),
                 bool(protected_ids & post_ids))
        if rescued:
            log.info("wireframe: uid=%s rescued GT from filter: %s",
                     short, sorted(rescued))
        if protected_ids and gt_present_pre and not (protected_ids & post_ids):
            log.error("wireframe: uid=%s GT %s LOST during filtering — bug",
                      short, sorted(protected_ids))

    draw = ImageDraw.Draw(img)
    font = _get_font()
    # biggest first so leaves end up on top
    sorted_candidates = _sort_by_area_desc(candidates)

    for bid, x, y, w, h in sorted_candidates:
        x1 = x * scale
        y1 = y * scale
        x2 = (x + w) * scale
        y2 = (y + h) * scale

        # clamp inside image
        x1 = max(0, min(x1, img.width - 1))
        y1 = max(0, min(y1, img.height - 1))
        x2 = max(0, min(x2, img.width - 1))
        y2 = max(0, min(y2, img.height - 1))
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue

        draw.rectangle([x1, y1, x2, y2], outline=BOX_COLOR, width=BOX_WIDTH)

        label = str(bid)
        bbox = draw.textbbox((0, 0), label, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        lx = x1
        ly = max(0, y1 - th - 4)
        draw.rectangle([lx, ly, lx + tw + 4, ly + th + 4], fill=LABEL_BG)
        draw.text((lx + 2, ly + 2), label, fill=LABEL_FG, font=font)

    if action_uid:
        debug_path = Path(f"/tmp/wireframe_{action_uid}.jpg")
        img.save(debug_path, "JPEG", quality=85)
        log.info("wireframe debug saved: %s", debug_path)

    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return buf.getvalue()


def render_image_prediction_debug(
    screenshot_bytes: bytes,
    pred_x: int | None,
    pred_y: int | None,
    gt_bboxes_css: list[tuple[float, float, float, float]],
    action_uid: str = "",
    label: str = "",
    element_ok: bool | None = None,
) -> None:
    if not action_uid:
        return
    base = Image.open(io.BytesIO(screenshot_bytes)).convert("RGBA")
    scale = _compute_scale(base.width)

    scaled_gt = [
        (cx * scale, cy * scale, (cx + cw) * scale, (cy + ch) * scale)
        for cx, cy, cw, ch in gt_bboxes_css
    ]

    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    for x1, y1, x2, y2 in scaled_gt:
        odraw.rectangle([x1, y1, x2, y2], fill=GT_FILL_RGBA)
    img = Image.alpha_composite(base, overlay).convert("RGB")
    draw = ImageDraw.Draw(img)
    font = _get_font()

    for x1, y1, x2, y2 in scaled_gt:
        draw.rectangle([x1, y1, x2, y2], outline=GT_BOX_COLOR, width=3)

    if pred_x is not None and pred_y is not None:
        r = PRED_DOT_RADIUS
        draw.ellipse([pred_x - r, pred_y - r, pred_x + r, pred_y + r],
                     fill=PRED_COLOR, outline="#FFFFFF", width=2)
        tag_parts = [label] if label else []
        if element_ok is not None:
            tag_parts.append("HIT" if element_ok else "MISS")
        if tag_parts:
            tag = " ".join(tag_parts)
            tx = pred_x + r + 4
            ty = max(0, pred_y - 6)
            tb = draw.textbbox((tx, ty), tag, font=font)
            draw.rectangle([tb[0] - 2, tb[1] - 2, tb[2] + 2, tb[3] + 2],
                           fill="#FFFFFF")
            draw.text((tx, ty), tag, fill=PRED_COLOR, font=font)

    debug_path = Path(f"/tmp/image_pred_{action_uid}.jpg")
    img.save(debug_path, "JPEG", quality=85)
    log.info("image-mode debug saved: %s", debug_path)
