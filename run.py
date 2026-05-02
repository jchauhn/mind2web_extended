from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

from .client import call_model
from .data import Row, Task, load_exemplars, load_rows, load_tasks
from .grade import Score, aggregate, grade, grade_image
from .parse import Prediction, parse_image_response, parse_response
from .prompt import build_image_messages, build_messages, build_wireframe_messages
from .wireframe import render_image_prediction_debug, render_wireframe

OP_TYPES = ("CLICK", "TYPE", "SELECT")

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# defaults; usually overridden via --models
DEFAULT_MODELS = [
    "anthropic/claude-sonnet-4.5",
    "openai/gpt-4o",
    "google/gemini-2.5-pro",
    "meta-llama/llama-3.3-70b-instruct",
    "qwen/qwen-2.5-72b-instruct",
    "nvidia/nemotron-3-super-120b-a12b:free",
]


def _fmt_counts(counter: Counter, total: int, keys: tuple = OP_TYPES) -> str:
    parts = []
    for k in keys:
        c = counter.get(k, 0)
        pct = (100 * c / total) if total else 0.0
        parts.append(f"{k}={c} ({pct:.1f}%)")
    return ", ".join(parts)


def print_sample_info(rows: list[Row], split: str, pool_size: int, seed: int,
                      max_html_chars: int | None) -> None:
    n = len(rows)
    ops = Counter(r.gt_op for r in rows)
    pool_frac = (100 * n / pool_size) if pool_size else 0.0
    prior_lens = [len(r.prior_actions) for r in rows]
    html_chars = [len(r.cleaned_html) for r in rows]

    print(f"\n=== Sample ({split}, seed={seed}) ===", file=sys.stderr)
    cap = f"{max_html_chars}" if max_html_chars is not None else "unbounded"
    print(f"pool after filtering (pos_candidates + html<={cap}): {pool_size} rows",
          file=sys.stderr)
    print(f"sampled: {n} rows ({pool_frac:.1f}% of pool) via seeded shuffle",
          file=sys.stderr)
    print(f"ground-truth op distribution: {_fmt_counts(ops, n)}", file=sys.stderr)
    print(f"prior actions per row: min={min(prior_lens)} "
          f"median={int(statistics.median(prior_lens))} max={max(prior_lens)}",
          file=sys.stderr)
    print(f"cleaned_html chars:    min={min(html_chars)} "
          f"median={int(statistics.median(html_chars))} max={max(html_chars)}",
          file=sys.stderr)

    print(f"\nRows to process:", file=sys.stderr)
    for i, r in enumerate(rows):
        task = r.task[:70].replace("\n", " ")
        domain = (r.domain or "?")[:12]
        print(f"  [{i:3d}] {r.action_uid[:8]}  {domain:<12} "
              f"op={r.gt_op:<6} prior={len(r.prior_actions):2d}  "
              f"task={task}", file=sys.stderr)


def print_model_summary(model: str, shots: int, metrics: dict,
                        records: list[dict]) -> None:
    n = metrics["n"]
    pred_ops = Counter(r["pred_action"] or "<none>" for r in records)
    err_count = sum(1 for r in records if r["error"])

    # quick + dirty json dump, easier to grep than the table
    print(f"--- {model} k={shots} n={n} ---", file=sys.stderr)
    print(json.dumps({
        "model": model, "n": n,
        "element": f"{metrics['element_n']}/{n} ({metrics['element_acc']:.1%})",
        "op": f"{metrics['op_n']}/{n} ({metrics['op_acc']:.1%})",
        "value": f"{metrics['value_n']}/{n} ({metrics['value_acc']:.1%})",
        "step": f"{metrics['step_n']}/{n} ({metrics['step_acc']:.1%})",
        "parse": f"{metrics['parse_n']}/{n} ({metrics['parse_rate']:.1%})",
        "api_errors": f"{err_count}/{n}",
        "pred_op_dist": dict(pred_ops),
    }), file=sys.stderr)


def _run_row(model: str, row: Row, exemplars: list[Row],
             repr_mode: str = "html",
             coverage_threshold: float = 0.0
             ) -> tuple[Row, Score, Prediction, str, str | None]:
    if repr_mode == "wireframe":
        wf = render_wireframe(row.screenshot_bytes, row.candidates_bbox,
                              action_uid=row.action_uid,
                              coverage_threshold=coverage_threshold,
                              protected_ids=row.gt_element_ids)
        messages = build_wireframe_messages(row, wf)
    elif repr_mode == "image":
        messages = build_image_messages(row)
    else:
        messages = build_messages(row, exemplars=exemplars)
    # import pdb; pdb.set_trace()
    try:
        resp = call_model(model, messages)
        text = resp["text"]
        err = None
    except Exception as e:
        text = ""
        err = f"{type(e).__name__}: {e}"
    if repr_mode == "image":
        pred = parse_image_response(text)
        score = grade_image(pred, row)
        _log_and_render_image_pred(row, pred, score)
    else:
        pred = parse_response(text)
        score = grade(pred, row)
    # print(json.dumps({"uid": row.action_uid, "pred": pred.__dict__, "score": score.__dict__}, default=str))
    return row, score, pred, text, err


CSV_COLUMNS = [
    "action_uid", "annotation_id", "website", "domain", "task",
    "step_index", "step_description",
    "gt_element_ids", "gt_op", "gt_value",
    "pred_element", "pred_action", "pred_value", "pred_x", "pred_y",
    "element_ok", "op_ok", "value_ok", "step_ok", "parse_ok",
    "error", "raw_response",
]


def run(model: str, rows: list[Row], shots: int, workers: int,
        repr_mode: str = "html",
        coverage_threshold: float = 0.0) -> tuple[dict, list[dict]]:
    exemplars = load_exemplars(shots) if shots > 0 else []
    records: list[dict] = []
    scores: list[Score] = []

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_row, model, r, exemplars, repr_mode,
                          coverage_threshold) for r in rows]
        for fut in tqdm(as_completed(futs), total=len(futs), desc=f"{model} k={shots}"):
            row, score, pred, text, err = fut.result()
            scores.append(score)
            records.append({
                "action_uid": row.action_uid,
                "annotation_id": row.annotation_id,
                "website": row.website,
                "domain": row.domain,
                "task": row.task,
                "step_index": len(row.prior_actions),
                "step_description": row.target_action_repr,
                "prior_actions": row.prior_actions,
                "gt_element_ids": sorted(row.gt_element_ids),
                "gt_op": row.gt_op,
                "gt_value": row.gt_value,
                "pred_element": pred.element_id or "",
                "pred_action": pred.action or "",
                "pred_value": pred.value or "",
                "pred_x": "" if pred.x is None else pred.x,
                "pred_y": "" if pred.y is None else pred.y,
                "element_ok": bool(score.element),
                "op_ok": bool(score.op),
                "value_ok": bool(score.value),
                "step_ok": bool(score.step),
                "parse_ok": bool(score.parse_ok),
                "error": err or "",
                "raw_response": text,
            })
    return aggregate(scores), records


def _write_csv(path: Path, records: list[dict]) -> None:
    csv_records = []
    for r in records:
        flat = dict(r)
        flat["gt_element_ids"] = "|".join(flat["gt_element_ids"])
        flat["element_ok"] = int(flat["element_ok"])
        flat["op_ok"] = int(flat["op_ok"])
        flat["value_ok"] = int(flat["value_ok"])
        flat["step_ok"] = int(flat["step_ok"])
        flat["parse_ok"] = int(flat["parse_ok"])
        csv_records.append({k: flat[k] for k in CSV_COLUMNS})
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerows(csv_records)


def _write_completed_json(path: Path, model: str, shots: int,
                          split: str, metrics: dict,
                          records: list[dict]) -> None:
    steps = []
    for r in records:
        steps.append({
            "annotation_id": r["annotation_id"],
            "overall_goal": r["task"],
            "website": r["website"],
            "domain": r["domain"],
            "action_uid": r["action_uid"],
            "step_index": r["step_index"],
            "step_description": r["step_description"],
            "prior_actions": r["prior_actions"],
            "ground_truth": {
                "element_ids": r["gt_element_ids"],
                "operation": r["gt_op"],
                "value": r["gt_value"],
            },
            "prediction": {
                "element_id": r["pred_element"] or None,
                "operation": r["pred_action"] or None,
                "value": r["pred_value"] or None,
                "x": r["pred_x"] if r["pred_x"] != "" else None,
                "y": r["pred_y"] if r["pred_y"] != "" else None,
            },
            "evaluation": {
                "element_correct": r["element_ok"],
                "operation_correct": r["op_ok"],
                "value_correct": r["value_ok"],
                "step_correct": r["step_ok"],
            },
            "raw_response": r["raw_response"],
            "error": r["error"] or None,
        })
    doc = {
        "model": model,
        "shots": shots,
        "split": split,
        "n": metrics["n"],
        "metrics": {
            "element_acc": metrics["element_acc"],
            "op_acc": metrics["op_acc"],
            "value_acc": metrics["value_acc"],
            "step_acc": metrics["step_acc"],
            "parse_rate": metrics["parse_rate"],
        },
        "steps": steps,
    }
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False))


def _format_model_action(pred: Prediction) -> str:
    if not pred.parse_ok:
        return "PARSE_ERROR (model output could not be parsed)"
    el = pred.element_id or "?"
    if pred.action in ("TYPE", "SELECT"):
        return f"[element backend_node_id={el}] -> {pred.action}: {pred.value or ''}"
    return f"[element backend_node_id={el}] -> {pred.action or 'UNKNOWN'}"


def _format_model_action_image(pred: Prediction) -> str:
    if not pred.parse_ok:
        return "PARSE_ERROR (model output could not be parsed)"
    coord = f"({pred.x}, {pred.y})"
    if pred.action in ("TYPE", "SELECT"):
        return f"{pred.action} at {coord}: {pred.value or ''}"
    return f"{pred.action or 'UNKNOWN'} at {coord}"


def _log_and_render_image_pred(row: Row, pred: Prediction, score: Score) -> None:
    bbox_by_id = {bid: (x, y, w, h) for bid, x, y, w, h in (row.candidates_bbox or [])}
    gt_css = [bbox_by_id[g] for g in row.gt_element_ids if g in bbox_by_id]
    gt_summary = ", ".join(
        f"{g}@css({int(x)},{int(y)},{int(w)}x{int(h)})"
        for g, (x, y, w, h) in (
            (g, bbox_by_id[g]) for g in row.gt_element_ids if g in bbox_by_id
        )
    ) or "(no GT bbox in candidates)"
    pred_str = (f"({pred.x},{pred.y})" if pred.x is not None and pred.y is not None
                else "(?, ?)")
    print(
        f"[image] uid={row.action_uid[:8]} gt_op={row.gt_op} "
        f"pred={pred.action or '?'} {pred_str} val={pred.value or '-'} "
        f"elem={'OK' if score.element else 'MISS'} step={'OK' if score.step else 'NO'} "
        f"gt={gt_summary}",
        file=sys.stderr,
    )
    if row.screenshot_bytes:
        render_image_prediction_debug(
            row.screenshot_bytes, pred.x, pred.y, gt_css,
            action_uid=row.action_uid,
            label=pred.action or "?",
            element_ok=score.element,
        )


def _run_single_task(
    model: str, task: Task, exemplars: list[Row], memory: str,
    repr_mode: str = "html", coverage_threshold: float = 0.0,
) -> list[dict]:
    action_memory: list[str] = []
    step_records: list[dict] = []

    for step in task.steps:
        prior = step.prior_actions if memory == "gt" else list(action_memory)
        if repr_mode == "wireframe":
            wf = render_wireframe(step.screenshot_bytes, step.candidates_bbox,
                                  action_uid=step.action_uid,
                                  coverage_threshold=coverage_threshold,
                                  protected_ids=step.gt_element_ids)
            messages = build_wireframe_messages(step, wf,
                                               prior_actions_override=prior)
        elif repr_mode == "image":
            messages = build_image_messages(step, prior_actions_override=prior)
        else:
            messages = build_messages(step, exemplars=exemplars,
                                     prior_actions_override=prior)
        try:
            resp = call_model(model, messages)
            text = resp["text"]
            err = None
        except Exception as e:
            text = ""
            err = f"{type(e).__name__}: {e}"

        if repr_mode == "image":
            pred = parse_image_response(text)
            score = grade_image(pred, step)
            _log_and_render_image_pred(step, pred, score)
        else:
            pred = parse_response(text)
            score = grade(pred, step)

        # model-memory: agent sees its own (possibly wrong) actions in next step
        if memory == "model":
            if repr_mode == "image":
                action_memory.append(_format_model_action_image(pred))
            else:
                action_memory.append(_format_model_action(pred))
        else:
            action_memory.append(step.target_action_repr)

        step_records.append({
            "action_uid": step.action_uid,
            "annotation_id": step.annotation_id,
            "website": step.website,
            "domain": step.domain,
            "task": step.task,
            "step_index": step.step_index,
            "step_description": step.target_action_repr,
            "prior_actions_used": prior,
            "gt_element_ids": sorted(step.gt_element_ids),
            "gt_op": step.gt_op,
            "gt_value": step.gt_value,
            "pred_element": pred.element_id or "",
            "pred_action": pred.action or "",
            "pred_value": pred.value or "",
            "pred_x": "" if pred.x is None else pred.x,
            "pred_y": "" if pred.y is None else pred.y,
            "element_ok": bool(score.element),
            "op_ok": bool(score.op),
            "value_ok": bool(score.value),
            "step_ok": bool(score.step),
            "parse_ok": bool(score.parse_ok),
            "error": err or "",
            "raw_response": text,
            "_score": score,
        })
    return step_records


def run_task_mode(
    model: str, tasks: list[Task], shots: int, memory: str, workers: int,
    repr_mode: str = "html", coverage_threshold: float = 0.0,
) -> tuple[dict, list[dict], list[dict]]:
    exemplars = load_exemplars(shots) if shots > 0 else []
    all_records: list[dict] = []
    all_scores: list[Score] = []
    task_summaries: list[dict] = []

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(_run_single_task, model, t, exemplars, memory,
                      repr_mode, coverage_threshold): t
            for t in tasks
        }
        for fut in tqdm(as_completed(futs), total=len(futs),
                        desc=f"{model} k={shots} mem={memory}"):
            task = futs[fut]
            step_records = fut.result()
            steps_ok = sum(1 for r in step_records if r["step_ok"])
            task_summaries.append({
                "annotation_id": task.annotation_id,
                "overall_goal": task.task,
                "website": task.website,
                "domain": task.domain,
                "total_steps": len(task.steps),
                "steps_correct": steps_ok,
                "task_complete": steps_ok == len(task.steps),
            })
            for r in step_records:
                all_scores.append(r.pop("_score"))
                all_records.append(r)

    metrics = aggregate(all_scores)
    n_tasks = len(task_summaries)
    tasks_ok = sum(1 for t in task_summaries if t["task_complete"])
    metrics["total_tasks"] = n_tasks
    metrics["tasks_complete"] = tasks_ok
    metrics["task_completion_rate"] = tasks_ok / n_tasks if n_tasks else 0.0
    return metrics, all_records, task_summaries


def print_task_info(tasks: list[Task], split: str, pool_size: int, seed: int,
                    max_html_chars: int | None, memory: str) -> None:
    n = len(tasks)
    total_steps = sum(len(t.steps) for t in tasks)
    step_counts = [len(t.steps) for t in tasks]

    print(f"\n=== Task-mode ({split}, seed={seed}, memory={memory}) ===",
          file=sys.stderr)
    cap = f"{max_html_chars}" if max_html_chars is not None else "unbounded"
    print(f"complete tasks in pool (all steps valid, html<={cap}): {pool_size}",
          file=sys.stderr)
    print(f"sampled: {n} tasks, {total_steps} total steps", file=sys.stderr)
    print(f"steps per task: min={min(step_counts)} "
          f"median={int(statistics.median(step_counts))} max={max(step_counts)}",
          file=sys.stderr)

    all_steps = [s for t in tasks for s in t.steps]
    ops = Counter(s.gt_op for s in all_steps)
    print(f"ground-truth op distribution: {_fmt_counts(ops, total_steps)}",
          file=sys.stderr)

    print(f"\nTasks to process:", file=sys.stderr)
    for i, t in enumerate(tasks):
        domain = (t.domain or "?")[:12]
        task_str = t.task[:65].replace("\n", " ")
        print(f"  [{i:3d}] {t.annotation_id[:8]}  {domain:<12} "
              f"steps={len(t.steps):2d}  task={task_str}", file=sys.stderr)


def print_task_model_summary(model: str, shots: int, memory: str,
                             metrics: dict, records: list[dict]) -> None:
    n = metrics["n"]
    n_tasks = metrics["total_tasks"]
    t_ok = metrics["tasks_complete"]
    pred_ops = Counter(r["pred_action"] or "<none>" for r in records)
    err_count = sum(1 for r in records if r["error"])

    print(f"--- {model} k={shots} mem={memory} tasks={n_tasks} steps={n} ---",
          file=sys.stderr)
    print(json.dumps({
        "model": model, "memory": memory, "n_tasks": n_tasks, "n_steps": n,
        "task_complete": f"{t_ok}/{n_tasks} ({metrics['task_completion_rate']:.1%})",
        "element": f"{metrics['element_n']}/{n} ({metrics['element_acc']:.1%})",
        "op": f"{metrics['op_n']}/{n} ({metrics['op_acc']:.1%})",
        "value": f"{metrics['value_n']}/{n} ({metrics['value_acc']:.1%})",
        "step": f"{metrics['step_n']}/{n} ({metrics['step_acc']:.1%})",
        "parse": f"{metrics['parse_n']}/{n} ({metrics['parse_rate']:.1%})",
        "api_errors": f"{err_count}/{n}",
        "pred_op_dist": dict(pred_ops),
    }), file=sys.stderr)


def _write_task_completed_json(
    path: Path, model: str, shots: int, split: str, memory: str,
    metrics: dict, records: list[dict], task_summaries: list[dict],
) -> None:
    by_task: dict[str, list[dict]] = {}
    for r in records:
        by_task.setdefault(r["annotation_id"], []).append(r)

    task_docs = []
    for ts in task_summaries:
        aid = ts["annotation_id"]
        step_list = sorted(by_task.get(aid, []), key=lambda r: r["step_index"])
        steps_json = []
        for r in step_list:
            steps_json.append({
                "step_index": r["step_index"],
                "step_description": r["step_description"],
                "prior_actions_used": r["prior_actions_used"],
                "ground_truth": {
                    "element_ids": r["gt_element_ids"],
                    "operation": r["gt_op"],
                    "value": r["gt_value"],
                },
                "prediction": {
                    "element_id": r["pred_element"] or None,
                    "operation": r["pred_action"] or None,
                    "value": r["pred_value"] or None,
                    "x": r["pred_x"] if r["pred_x"] != "" else None,
                    "y": r["pred_y"] if r["pred_y"] != "" else None,
                },
                "evaluation": {
                    "element_correct": r["element_ok"],
                    "operation_correct": r["op_ok"],
                    "value_correct": r["value_ok"],
                    "step_correct": r["step_ok"],
                },
                "raw_response": r["raw_response"],
                "error": r["error"] or None,
            })
        task_docs.append({**ts, "steps": steps_json})

    doc = {
        "model": model,
        "shots": shots,
        "split": split,
        "mode": "task",
        "memory": memory,
        "n_tasks": metrics["total_tasks"],
        "n_steps": metrics["n"],
        "metrics": {
            "task_completion_rate": metrics["task_completion_rate"],
            "element_acc": metrics["element_acc"],
            "op_acc": metrics["op_acc"],
            "value_acc": metrics["value_acc"],
            "step_acc": metrics["step_acc"],
            "parse_rate": metrics["parse_rate"],
        },
        "tasks": task_docs,
    }
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test_task")
    ap.add_argument("-n", type=int, default=50,
                    help="number of rows (step-mode) or tasks (task-mode)")
    ap.add_argument("--shots", type=int, default=0, help="0 = zero-shot, k>0 = k-shot")
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS),
                    help="comma-separated OpenRouter model slugs")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-html-chars", type=int, default=500_000,
                    help="skip rows whose cleaned_html exceeds this many chars "
                         "(default 500k ~= 125k tokens, fits 200k-context models)")
    ap.add_argument("--tag", default="", help="suffix for output filenames")
    ap.add_argument("--task-mode", action="store_true",
                    help="evaluate complete tasks sequentially (all steps in "
                         "order) instead of independent random steps")
    ap.add_argument("--memory", choices=["model", "gt"], default="model",
                    help="task-mode only. 'model': prior actions are the "
                         "model's own predictions. 'gt': prior actions are "
                         "ground-truth annotations. (default: model)")
    ap.add_argument("--repr", choices=["html", "wireframe", "image"], default="html",
                    dest="repr_mode",
                    help="page representation. 'html': send cleaned_html text. "
                         "'wireframe': send annotated screenshot with bounding "
                         "boxes (vision, zero-shot only). 'image': send raw "
                         "screenshot, model returns (X,Y) pixel coords graded "
                         "by point-in-bbox with 10%% area tolerance "
                         "(vision, zero-shot only). (default: html)")
    ap.add_argument("--wireframe-coverage", type=float, default=0.0,
                    help="wireframe mode only. Drop parent boxes whose area is "
                         "covered by contained children beyond this fraction "
                         "(0.0=keep all, 0.75=drop parents 75%%+ covered). "
                         "(default: 0.0)")
    args = ap.parse_args()

    if args.repr_mode in ("wireframe", "image") and args.shots > 0:
        print(f"WARNING: {args.repr_mode} mode forces --shots 0 (zero-shot only)",
              file=sys.stderr)
        args.shots = 0

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    summary_rows: list[dict] = []
    tag = f"_{args.tag}" if args.tag else ""

    if args.repr_mode in ("wireframe", "image"):
        import logging
        logging.basicConfig(level=logging.INFO, format="%(message)s")

    if args.task_mode:
        _main_task_mode(args, models, summary_rows, tag)
    else:
        _main_step_mode(args, models, summary_rows, tag)

    # tabular dump for grep / piping
    print("\nmodel, element, op, value, step, parse")
    for r in summary_rows:
        task_col = ""
        if "task_completion_rate" in r:
            task_col = (f"task_complete={r['tasks_complete']}/{r['total_tasks']} "
                        f"({r['task_completion_rate']:.1%}), ")
        print(f"{r['model']}, {task_col}"
              f"{r['element_n']}/{r['n']} ({r['element_acc']:.1%}), "
              f"{r['op_n']}/{r['n']} ({r['op_acc']:.1%}), "
              f"{r['value_n']}/{r['n']} ({r['value_acc']:.1%}), "
              f"{r['step_n']}/{r['n']} ({r['step_acc']:.1%}), "
              f"{r['parse_n']}/{r['n']} ({r['parse_rate']:.1%})")


def _main_step_mode(args, models, summary_rows, tag):
    pool = load_rows(args.split, n=None, seed=args.seed,
                     max_html_chars=args.max_html_chars,
                     load_screenshots=(args.repr_mode in ("wireframe", "image")))
    rows = pool[: args.n] if args.n is not None else pool
    print_sample_info(rows, args.split, pool_size=len(pool), seed=args.seed,
                      max_html_chars=args.max_html_chars)

    for model in models:
        # import pdb; pdb.set_trace()
        metrics, records = run(model, rows, args.shots, args.workers,
                               repr_mode=args.repr_mode,
                               coverage_threshold=args.wireframe_coverage)
        metrics["model"] = model
        metrics["shots"] = args.shots
        summary_rows.append(metrics)

        safe = model.replace("/", "__")
        repr_suffix = f"_{args.repr_mode}" if args.repr_mode != "html" else ""
        out_csv = RESULTS_DIR / f"{safe}_k{args.shots}{repr_suffix}{tag}.csv"
        _write_csv(out_csv, records)

        out_json = RESULTS_DIR / f"{safe}_k{args.shots}{repr_suffix}{tag}_completed.json"
        _write_completed_json(out_json, model, args.shots, args.split,
                              metrics, records)

        print_model_summary(model, args.shots, metrics, records)
        # print(json.dumps(metrics, indent=2))
        print(f"  -> {out_csv}", file=sys.stderr)
        print(f"  -> {out_json}", file=sys.stderr)

    repr_suffix = f"_{args.repr_mode}" if args.repr_mode != "html" else ""
    summary_path = RESULTS_DIR / f"summary_k{args.shots}{repr_suffix}{tag}.json"
    summary_path.write_text(json.dumps(summary_rows, indent=2))
    print(f"\nsummary -> {summary_path}", file=sys.stderr)


def _main_task_mode(args, models, summary_rows, tag):
    pool = load_tasks(args.split, n=None, seed=args.seed,
                      max_html_chars=args.max_html_chars,
                      load_screenshots=(args.repr_mode in ("wireframe", "image")))
    tasks = pool[: args.n] if args.n is not None else pool
    print_task_info(tasks, args.split, pool_size=len(pool), seed=args.seed,
                    max_html_chars=args.max_html_chars, memory=args.memory)

    repr_suffix = f"_{args.repr_mode}" if args.repr_mode != "html" else ""
    mem_suffix = f"_task_{args.memory}"

    for model in models:
        metrics, records, task_sums = run_task_mode(
            model, tasks, args.shots, args.memory, args.workers,
            repr_mode=args.repr_mode,
            coverage_threshold=args.wireframe_coverage)
        metrics["model"] = model
        metrics["shots"] = args.shots
        metrics["memory"] = args.memory
        summary_rows.append(metrics)

        safe = model.replace("/", "__")
        out_csv = RESULTS_DIR / f"{safe}_k{args.shots}{repr_suffix}{mem_suffix}{tag}.csv"
        _write_csv(out_csv, records)

        out_json = RESULTS_DIR / f"{safe}_k{args.shots}{repr_suffix}{mem_suffix}{tag}_completed.json"
        _write_task_completed_json(out_json, model, args.shots, args.split,
                                   args.memory, metrics, records, task_sums)

        print_task_model_summary(model, args.shots, args.memory, metrics, records)
        print(f"  -> {out_csv}", file=sys.stderr)
        print(f"  -> {out_json}", file=sys.stderr)

    summary_path = RESULTS_DIR / f"summary_k{args.shots}{repr_suffix}{mem_suffix}{tag}.json"
    summary_path.write_text(json.dumps(summary_rows, indent=2))
    print(f"\nsummary -> {summary_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
