"""Writes a viewer page: one HTML file that holds its styles, its drawing code and its data, so it opens anywhere."""

from __future__ import annotations

import html
import json
import os
import re

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
MARKERS = re.compile(r"(/\*STYLE\*/|/\*SCRIPT\*/|/\*DATA\*/)")


def asset(name: str) -> str:
    with open(os.path.join(ASSETS, name), encoding="utf-8") as f:
        return f.read()


def payload(data: dict) -> str:
    """The data as JSON that is safe inside a script element: every < is escaped, so no text in it can end the
    element or open a comment."""
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"), default=str).replace("<", "\\u003c")


def render(data: dict) -> str:
    template = asset("viewer.html").replace("{{TITLE}}", html.escape(str(data.get("title") or "Graph viewer")))
    fill = {"/*STYLE*/": asset("viewer.css"), "/*SCRIPT*/": asset("viewer.js"), "/*DATA*/": payload(data)}
    parts = MARKERS.split(template)
    if sorted(p for p in parts if p in fill) != sorted(fill):
        raise ValueError("assets/viewer.html must hold each of /*STYLE*/, /*SCRIPT*/ and /*DATA*/ once")
    return "".join(fill.get(p, p) for p in parts)


def write(path: str, data: dict) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(render(data))
