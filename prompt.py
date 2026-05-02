from __future__ import annotations

import base64

from .data import Row, extract_snippet

SYSTEM_PROMPT = """\
You are a web agent predicting the next action on a webpage.

You will be given:
- A task the user wants to complete.
- A list of actions already taken (may be empty if this is the first step).
- The current page HTML. Every element carries a `backend_node_id` attribute \
that uniquely identifies it.

Your job is to predict the single next action. The VERY LAST LINE of your \
response must be in this exact format (and nothing after it):

Element: <backend_node_id>, Action: <CLICK|TYPE|SELECT>, Value: <text or NULL>

Rules:
- `Element` is the numeric backend_node_id of the target DOM element (just \
the number, no quotes or brackets).
- `Action` is one of CLICK, TYPE, or SELECT.
- `Value` is the literal text to type (for TYPE) or option to pick (for \
SELECT). For CLICK use NULL.
- You MAY think step by step before the final line, but the final line must \
follow the format above exactly so it can be parsed.\
"""


def _format_prior_actions(prior: list[str]) -> str:
    if not prior:
        return "(none — this is the first step)"
    return "\n".join(f"{i + 1}. {a}" for i, a in enumerate(prior))


def _user_turn(task: str, prior: list[str], html_block: str) -> str:
    return (
        f"## Task\n{task}\n\n"
        f"## Previous actions\n{_format_prior_actions(prior)}\n\n"
        f"## Current page HTML\n{html_block}\n\n"
        f"## Next action\n"
    )


def _assistant_answer(row: Row) -> str:
    # smallest id wins on ties -- arbitrary but stable
    elem = sorted(row.gt_element_ids, key=lambda s: int(s) if s.isdigit() else 0)[0]
    value = row.gt_value if row.gt_op in ("TYPE", "SELECT") and row.gt_value else "NULL"
    return f"Element: {elem}, Action: {row.gt_op}, Value: {value}"


def _exemplar_turns(exemplars: list[Row]) -> list[dict]:
    msgs: list[dict] = []
    for ex in exemplars:
        target_id = next(iter(ex.gt_element_ids))
        snippet = extract_snippet(ex.cleaned_html, target_id)
        snippet_block = (
            "(showing only the DOM subtree around the correct element for brevity)\n"
            f"```html\n{snippet}\n```"
        )
        msgs.append({"role": "user", "content": _user_turn(ex.task, ex.prior_actions, snippet_block)})
        msgs.append({"role": "assistant", "content": _assistant_answer(ex)})
    return msgs


def build_messages(row: Row, exemplars: list[Row] | None = None,
                   prior_actions_override: list[str] | None = None) -> list[dict]:
    messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    if exemplars:
        messages.extend(_exemplar_turns(exemplars))
    prior = prior_actions_override if prior_actions_override is not None else row.prior_actions
    html_block = f"```html\n{row.cleaned_html}\n```"
    messages.append({"role": "user", "content": _user_turn(row.task, prior, html_block)})
    # import pdb; pdb.set_trace()
    # print(json.dumps(messages, indent=2)[:3000])
    return messages


# DO NOT touch the system prompts without rerunning everything from scratch.
# the cache key includes them so any whitespace change = cache miss = $$$.

SYSTEM_PROMPT_WIREFRAME = """\
You are a web agent predicting the next action on a webpage.

You will be given:
- A task the user wants to complete.
- A list of actions already taken (may be empty if this is the first step).
- An annotated screenshot of the current page. Blue bounding boxes mark \
interactive elements. Each box has a numeric label — that number is the \
element's `backend_node_id`.

Your job is to predict the single next action. The VERY LAST LINE of your \
response must be in this exact format (and nothing after it):

Element: <backend_node_id>, Action: <CLICK|TYPE|SELECT>, Value: <text or NULL>

Rules:
- `Element` is the numeric backend_node_id shown as a label on the bounding \
box of the target element (just the number, no quotes or brackets).
- `Action` is one of CLICK, TYPE, or SELECT.
- `Value` is the literal text to type (for TYPE) or option to pick (for \
SELECT). For CLICK use NULL.
- You MAY think step by step before the final line, but the final line must \
follow the format above exactly so it can be parsed.\
"""


def _user_turn_wireframe(task: str, prior: list[str], image_b64: str) -> list[dict]:
    text = (
        f"## Task\n{task}\n\n"
        f"## Previous actions\n{_format_prior_actions(prior)}\n\n"
        f"## Current page screenshot (annotated with bounding boxes)\n"
        f"See the attached image. Each blue box label is a backend_node_id.\n\n"
        f"## Next action\n"
    )
    return [
        {"type": "text", "text": text},
        {"type": "image_url", "image_url": {
            "url": f"data:image/jpeg;base64,{image_b64}",
        }},
    ]


def build_wireframe_messages(
    row: Row,
    wireframe_jpeg: bytes,
    prior_actions_override: list[str] | None = None,
) -> list[dict]:
    prior = prior_actions_override if prior_actions_override is not None else row.prior_actions
    image_b64 = base64.b64encode(wireframe_jpeg).decode("ascii")
    return [
        {"role": "system", "content": SYSTEM_PROMPT_WIREFRAME},
        {"role": "user", "content": _user_turn_wireframe(row.task, prior, image_b64)},
    ]


SYSTEM_PROMPT_IMAGE = """\
You are a web agent predicting the next action on a webpage.

You will be given:
- A task the user wants to complete.
- A list of actions already taken (may be empty if this is the first step).
- A screenshot of the current page (no annotations).

Your job is to predict the single next action and the pixel coordinate of \
the point to interact with. Coordinates are measured from the TOP-LEFT \
corner of the image: X increases to the right, Y increases downward, both \
in image pixels.

The VERY LAST LINE of your response must be in this exact format (and \
nothing after it):

Action: <CLICK|TYPE|SELECT>, X: <int>, Y: <int>, Value: <text or NULL>

Rules:
- `Action` is one of CLICK, TYPE, or SELECT.
- `X` and `Y` are integer image-pixel coordinates of the point to interact \
with (where you would click).
- `Value` is the literal text to type (for TYPE) or option to pick (for \
SELECT). For CLICK use NULL.
- You MAY think step by step before the final line, but the final line must \
follow the format above exactly so it can be parsed.\
"""


def _user_turn_image(task: str, prior: list[str], image_b64: str,
                     image_w: int, image_h: int) -> list[dict]:
    text = (
        f"## Task\n{task}\n\n"
        f"## Previous actions\n{_format_prior_actions(prior)}\n\n"
        f"## Current page screenshot\n"
        f"See the attached image. The image is {image_w} x {image_h} pixels. "
        f"Predict the (X, Y) of the point to interact with, in image pixels.\n\n"
        f"## Next action\n"
    )
    return [
        {"type": "text", "text": text},
        {"type": "image_url", "image_url": {
            "url": f"data:image/jpeg;base64,{image_b64}",
        }},
    ]


def build_image_messages(
    row: Row,
    prior_actions_override: list[str] | None = None,
) -> list[dict]:
    prior = prior_actions_override if prior_actions_override is not None else row.prior_actions
    image_b64 = base64.b64encode(row.screenshot_bytes).decode("ascii")
    image_w, image_h = row.image_size
    return [
        {"role": "system", "content": SYSTEM_PROMPT_IMAGE},
        {"role": "user", "content": _user_turn_image(
            row.task, prior, image_b64, image_w, image_h)},
    ]
