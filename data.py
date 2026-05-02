from __future__ import annotations

import io
import json
import random
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "Multimodal-Mind2Web" / "data"

SPLIT_SHARDS = {
    "test_task": ["test_task-00000-of-00005-431389419142b606.parquet"],
    "train": ["train-00000-of-00027-4d11798d7219186d.parquet"],
}


@dataclass
class Row:
    action_uid: str
    annotation_id: str
    website: str
    domain: str
    subdomain: str
    task: str
    prior_actions: list[str]
    target_action_repr: str
    cleaned_html: str
    gt_element_ids: set[str]
    gt_op: str
    gt_value: str
    step_index: int = 0
    total_steps: int = 1
    screenshot_bytes: bytes | None = None
    candidates_bbox: list[tuple[str, float, float, float, float]] | None = None
    image_size: tuple[int, int] | None = None


@dataclass
class Task:
    annotation_id: str
    task: str
    website: str
    domain: str
    subdomain: str
    steps: list[Row]


def _parse_operation(op_str: str) -> tuple[str, str]:
    op = json.loads(op_str)
    return op.get("op", ""), op.get("value", "") or ""


def _parse_pos_element_ids(pos_candidates: list[str]) -> set[str]:
    ids: set[str] = set()
    for raw in pos_candidates:
        pc = json.loads(raw)
        bid = pc.get("backend_node_id")
        if bid is not None:
            ids.add(str(bid))
    return ids


def _parse_candidate_bboxes(
    *candidate_lists: list[str],
) -> list[tuple[str, float, float, float, float]]:
    seen: set[str] = set()
    result: list[tuple[str, float, float, float, float]] = []
    for candidates in candidate_lists:
        for raw in candidates:
            pc = json.loads(raw)
            bid = pc.get("backend_node_id")
            if bid is None or str(bid) in seen:
                continue
            seen.add(str(bid))
            attrs_raw = pc.get("attributes", "{}")
            attrs = json.loads(attrs_raw) if isinstance(attrs_raw, str) else attrs_raw
            rect = attrs.get("bounding_box_rect", "")
            if not rect:
                continue
            parts = rect.split(",")
            if len(parts) != 4:
                continue
            try:
                x, y, w, h = float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])
            except ValueError:
                continue
            # zero-area boxes pop up sometimes, skip
            if w <= 0 or h <= 0:
                continue
            result.append((str(bid), x, y, w, h))
    return result


def _row_to_obj(rec: dict, load_screenshots: bool = False) -> Row | None:
    pos = rec.get("pos_candidates") or []
    if not pos:
        return None
    gt_ids = _parse_pos_element_ids(pos)
    if not gt_ids:
        return None
    gt_op, gt_value = _parse_operation(rec["operation"])
    try:
        tgt_idx = int(rec["target_action_index"])
    except (TypeError, ValueError):
        tgt_idx = 0
    actions = rec.get("action_reprs") or []
    prior = list(actions[:tgt_idx])

    screenshot_bytes = None
    candidates_bbox = None
    image_size = None
    if load_screenshots:
        ss = rec.get("screenshot")
        if isinstance(ss, dict):
            screenshot_bytes = ss.get("bytes")
        if screenshot_bytes:
            from PIL import Image
            with Image.open(io.BytesIO(screenshot_bytes)) as img:
                image_size = (img.width, img.height)
        neg = rec.get("neg_candidates") or []
        candidates_bbox = _parse_candidate_bboxes(pos, neg)

    # import pdb; pdb.set_trace()
    return Row(
        action_uid=rec["action_uid"],
        annotation_id=rec["annotation_id"],
        website=rec.get("website", ""),
        domain=rec.get("domain", ""),
        subdomain=rec.get("subdomain", ""),
        task=rec["confirmed_task"],
        prior_actions=prior,
        target_action_repr=rec.get("target_action_reprs", ""),
        cleaned_html=rec["cleaned_html"],
        gt_element_ids=gt_ids,
        gt_op=gt_op,
        gt_value=gt_value,
        step_index=tgt_idx,
        total_steps=len(actions),
        screenshot_bytes=screenshot_bytes,
        candidates_bbox=candidates_bbox,
        image_size=image_size,
    )


_BASE_COLUMNS = [
    "action_uid", "annotation_id", "website", "domain", "subdomain",
    "confirmed_task", "cleaned_html", "operation", "pos_candidates",
    "action_reprs", "target_action_index", "target_action_reprs",
]
_SCREENSHOT_EXTRA_COLUMNS = ["screenshot", "neg_candidates"]


def load_rows(split: str, n: int | None = None, seed: int = 42,
              max_html_chars: int | None = None,
              load_screenshots: bool = False) -> list[Row]:
    shards = SPLIT_SHARDS.get(split)
    if not shards:
        raise ValueError(f"unknown split {split!r}")
    columns = _BASE_COLUMNS + (_SCREENSHOT_EXTRA_COLUMNS if load_screenshots else [])
    rows: list[Row] = []
    for shard in shards:
        path = DATA_DIR / shard
        if not path.exists():
            raise FileNotFoundError(f"missing shard: {path}")
        # print(f"loading {path}, columns={columns}")
        table = pq.read_table(path, columns=columns)
        for rec in table.to_pylist():
            obj = _row_to_obj(rec, load_screenshots=load_screenshots)
            if obj is None:
                continue
            if max_html_chars is not None and len(obj.cleaned_html) > max_html_chars:
                continue
            if load_screenshots and obj.screenshot_bytes is None:
                continue
            rows.append(obj)
    rng = random.Random(seed)
    rng.shuffle(rows)
    if n is not None:
        rows = rows[:n]
    return rows


def extract_snippet(cleaned_html: str, target_id: str,
                    before: int = 600, after: int = 900) -> str:
    # tried lxml, choked on a few rows. string scan it is.
    needle = f'backend_node_id="{target_id}"'
    idx = cleaned_html.find(needle)
    if idx < 0:
        return f'<element backend_node_id="{target_id}" .../>'
    tag_start = cleaned_html.rfind("<", 0, idx)
    if tag_start < 0:
        tag_start = idx
    start = max(0, tag_start - before)
    end = min(len(cleaned_html), tag_start + after)
    prefix = "... " if start > 0 else ""
    suffix = " ..." if end < len(cleaned_html) else ""
    return prefix + cleaned_html[start:end] + suffix


def load_exemplars(k: int, seed: int = 1234) -> list[Row]:
    pool = load_rows("train", n=None, seed=seed)
    rng = random.Random(seed)
    rng.shuffle(pool)
    return pool[:k]


def _load_all_rows(split: str, max_html_chars: int | None,
                   load_screenshots: bool = False) -> list[Row]:
    shards = SPLIT_SHARDS.get(split)
    if not shards:
        raise ValueError(f"unknown split {split!r}")
    columns = _BASE_COLUMNS + (_SCREENSHOT_EXTRA_COLUMNS if load_screenshots else [])
    rows: list[Row] = []
    incomplete: set[str] = set()
    for shard in shards:
        path = DATA_DIR / shard
        if not path.exists():
            raise FileNotFoundError(f"missing shard: {path}")
        table = pq.read_table(path, columns=columns)
        for rec in table.to_pylist():
            aid = rec["annotation_id"]
            obj = _row_to_obj(rec, load_screenshots=load_screenshots)
            if obj is None:
                incomplete.add(aid)
                continue
            if max_html_chars is not None and len(obj.cleaned_html) > max_html_chars:
                incomplete.add(aid)
                continue
            if load_screenshots and obj.screenshot_bytes is None:
                incomplete.add(aid)
                continue
            rows.append(obj)
    return [r for r in rows if r.annotation_id not in incomplete]


def load_tasks(split: str, n: int | None = None, seed: int = 42,
               max_html_chars: int | None = None,
               load_screenshots: bool = False) -> list[Task]:
    rows = _load_all_rows(split, max_html_chars, load_screenshots=load_screenshots)
    by_task: dict[str, list[Row]] = {}
    for r in rows:
        by_task.setdefault(r.annotation_id, []).append(r)

    tasks: list[Task] = []
    for aid, step_rows in by_task.items():
        step_rows.sort(key=lambda r: r.step_index)
        expected = step_rows[0].total_steps
        # drop incomplete trajectories -- broken sequence is worse than no sequence
        if len(step_rows) != expected:
            continue
        if [r.step_index for r in step_rows] != list(range(expected)):
            continue
        first = step_rows[0]
        tasks.append(Task(
            annotation_id=aid,
            task=first.task,
            website=first.website,
            domain=first.domain,
            subdomain=first.subdomain,
            steps=step_rows,
        ))

    rng = random.Random(seed)
    rng.shuffle(tasks)
    if n is not None:
        tasks = tasks[:n]
    # print(f"loaded {len(tasks)} complete tasks from {split}")
    return tasks
