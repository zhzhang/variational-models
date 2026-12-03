"""Load textbook chapters from ``content/*.md``.

Chapter format
--------------
A chapter is Markdown with a small front-matter header and two kinds of custom block::

    ---
    id: m1
    title: Origins
    hours: 2.0
    code: m1_em                 # module in varcourse.solutions / exercises
    examples: examples/m1_em_gmm.py
    ---

    Prose with $inline$ and $$display$$ math.

    ::: animation em-gmm
    Optional caption (Markdown).
    :::

    ::: exercise m1-e1
    title: Two derivations of the ELBO
    points: 10
    --- prompt
    What the student must show.
    --- solution
    Reference solution (shown on request, and given to the grader).
    --- rubric
    - Key steps the grader should look for.
    :::
"""
from __future__ import annotations

import html
import os
import pathlib
import re
from dataclasses import dataclass, field

import markdown

DEFAULT_CONTENT_DIR = pathlib.Path(__file__).resolve().parents[3] / "content"

_FRONT = re.compile(r"\A---\n(.*?)\n---\n", re.S)
_BLOCK = re.compile(r"^::: (exercise|animation) ([\w-]+)[ \t]*\n(.*?)^:::[ \t]*$", re.S | re.M)
_SECTION = re.compile(r"^--- (prompt|solution|rubric)[ \t]*$", re.M)


@dataclass
class Exercise:
    id: str
    chapter_id: str
    title: str
    points: int
    prompt_md: str
    solution_md: str
    rubric_md: str

    @property
    def prompt_html(self) -> str:
        return render_markdown(self.prompt_md)

    @property
    def solution_html(self) -> str:
        return render_markdown(self.solution_md)


@dataclass
class Chapter:
    id: str
    title: str
    order: int
    hours: float
    meta: dict
    body_html: str
    exercises: list[Exercise] = field(default_factory=list)
    animations: list[str] = field(default_factory=list)
    tutor_md: str = ""


def render_markdown(text: str) -> str:
    """Markdown -> HTML, leaving TeX in \\( \\) / \\[ \\] spans for KaTeX to render in the browser."""
    md = markdown.Markdown(
        extensions=["tables", "fenced_code", "admonition", "attr_list", "pymdownx.arithmatex", "toc"],
        extension_configs={"pymdownx.arithmatex": {"generic": True}, "toc": {"permalink": False}},
    )
    return md.convert(text)


def _parse_front_matter(text: str) -> tuple[dict, str]:
    m = _FRONT.match(text)
    if not m:
        return {}, text
    meta = {}
    for line in m.group(1).splitlines():
        line = line.split(" #", 1)[0].rstrip()
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    return meta, text[m.end():]


def _parse_exercise(ex_id: str, chapter_id: str, body: str) -> Exercise:
    head, *rest = _SECTION.split(body)
    fields = {}
    for line in head.strip().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            fields[k.strip()] = v.strip()
    sections = dict(zip(rest[::2], (s.strip() for s in rest[1::2])))
    missing = {"prompt", "solution", "rubric"} - sections.keys()
    if missing:
        raise ValueError(f"exercise {ex_id} is missing sections: {sorted(missing)}")
    return Exercise(
        id=ex_id, chapter_id=chapter_id, title=fields.get("title", ex_id), points=int(fields.get("points", 10)),
        prompt_md=sections["prompt"], solution_md=sections["solution"], rubric_md=sections["rubric"],
    )


def _code_lab_html(meta: dict) -> str:
    code = meta.get("code")
    if not code:
        return ""
    test = f"tests/test_{code}.py"
    parts = [
        '<div class="code-lab"><div class="code-lab-title">Code lab</div>',
        f"<p>Implement the functions marked <code>TODO</code> in <code>exercises/{html.escape(code)}.py</code>, "
        "then check your work against the same tests that verify the reference solution:</p>",
        f"<pre><code>uv run pytest --impl=exercises {html.escape(test)} -v</code></pre>",
    ]
    if meta.get("examples"):
        for ex in meta["examples"].split(","):
            ex = html.escape(ex.strip())
            parts.append(f"<p>Then run the full experiment: <code>uv run python {ex}</code> "
                         "(add <code>--smoke</code> for a 10-second check). Plots go to <code>outputs/</code>.</p>")
    parts.append(f"<p>Reference implementation: <code>src/varcourse/solutions/{html.escape(code)}.py</code>.</p></div>")
    return "\n".join(parts)


def _student_facing(body: str) -> str:
    """Chapter markdown with graded solutions and rubrics removed, for the tutor."""

    def repl(match):
        kind, name, inner = match.group(1), match.group(2), match.group(3)
        if kind != "exercise":
            return match.group(0)
        head, *rest = _SECTION.split(inner)
        sections = dict(zip(rest[::2], (s.strip() for s in rest[1::2])))
        prompt = sections.get("prompt", "").strip()
        kept = head.strip()
        return f"::: exercise {name}\n{kept}\n--- prompt\n{prompt}\n:::\n"

    return _BLOCK.sub(repl, body)


def parse_chapter(text: str, order: int = 0) -> Chapter:
    meta, body = _parse_front_matter(text)
    tutor_md = _student_facing(body)
    chapter_id = meta.get("id") or f"ch{order}"
    exercises: list[Exercise] = []
    animations: list[str] = []
    placeholders: dict[str, str] = {}

    def replace(match):
        kind, name, inner = match.group(1), match.group(2), match.group(3)
        token = f"VARCOURSEBLOCK{len(placeholders)}X"
        if kind == "exercise":
            ex = _parse_exercise(name, chapter_id, inner)
            exercises.append(ex)
            placeholders[token] = f'<div class="exercise" data-exercise-id="{html.escape(name)}"></div>'
        else:
            animations.append(name)
            caption = render_markdown(inner.strip()) if inner.strip() else ""
            placeholders[token] = (f'<figure class="anim" data-anim="{html.escape(name)}">'
                                   f'<div class="anim-stage"></div><figcaption>{caption}</figcaption></figure>')
        return f"\n\n{token}\n\n"

    body = _BLOCK.sub(replace, body)
    if "\n::: " in body or body.startswith("::: "):
        raise ValueError(f"chapter {chapter_id}: unterminated ':::' block")
    out = render_markdown(body)
    for token, block in placeholders.items():
        out = out.replace(f"<p>{token}</p>", block).replace(token, block)
    out = _code_lab_html(meta) + out if meta.get("code_lab_position") == "top" else out + _code_lab_html(meta)
    return Chapter(id=chapter_id, title=meta.get("title", chapter_id), order=order,
                   hours=float(meta.get("hours", 0) or 0), meta=meta, body_html=out,
                   exercises=exercises, animations=animations, tutor_md=tutor_md)


class Library:
    """All chapters, loaded once from a directory of ``NN-*.md`` files."""

    def __init__(self, content_dir: str | os.PathLike | None = None):
        self.content_dir = pathlib.Path(content_dir or os.environ.get("VARCOURSE_CONTENT", DEFAULT_CONTENT_DIR))
        self.reload()

    def reload(self):
        files = sorted(self.content_dir.glob("*.md"))
        self.chapters = [parse_chapter(f.read_text(encoding="utf-8"), i) for i, f in enumerate(files)]
        self._by_id = {c.id: c for c in self.chapters}
        self._exercises = {e.id: e for c in self.chapters for e in c.exercises}
        if len(self._exercises) != sum(len(c.exercises) for c in self.chapters):
            raise ValueError("duplicate exercise ids across chapters")

    def chapter(self, chapter_id: str) -> Chapter:
        return self._by_id[chapter_id]

    def exercise(self, exercise_id: str) -> Exercise:
        return self._exercises[exercise_id]

    @property
    def exercises(self):
        return list(self._exercises.values())
