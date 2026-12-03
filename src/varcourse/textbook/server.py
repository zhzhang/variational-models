"""FastAPI app serving the textbook and the grading API.

Run with ``uv run varcourse`` from the repo root.
"""
from __future__ import annotations

import argparse
import pathlib

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .content import Library
from .grader import Grader, GraderNotConfigured, GradingFailed
from .store import Store
from .tutor import ChatFailed, Tutor

class TextbookStatic(StaticFiles):
    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


STATIC = pathlib.Path(__file__).resolve().parent / "static"
REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]


class GradeRequest(BaseModel):
    exercise_id: str
    answer: str = Field(max_length=20_000)


class ChatTurn(BaseModel):
    role: str
    content: str = Field(default="", max_length=8_000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=8_000)
    selection: str = Field(default="", max_length=6_000)
    chapter_id: str | None = None
    history: list[ChatTurn] = Field(default_factory=list, max_length=16)


def create_app(library: Library | None = None, grader: Grader | None = None, store: Store | None = None,
               tutor: Tutor | None = None) -> FastAPI:
    try:
        from dotenv import load_dotenv
        load_dotenv(REPO_ROOT / ".env")
    except ImportError:  # pragma: no cover
        pass
    library = library or Library()
    grader = grader or Grader()
    store = store or Store()
    if tutor is None:
        tutor = Tutor(client=grader._client, api_key=grader._api_key, model=grader.model)
    app = FastAPI(title="Variational Models: Interactive Textbook")

    @app.get("/api/status")
    def status():
        return {"grader_configured": grader.configured, "model": grader.model,
                "chapters": len(library.chapters), "exercises": len(library.exercises)}

    @app.get("/api/chapters")
    def chapters():
        prog = store.progress()
        out = []
        for c in library.chapters:
            ids = [e.id for e in c.exercises]
            best = [prog.get(i, {}).get("best") or 0 for i in ids]
            out.append({"id": c.id, "title": c.title, "hours": c.hours, "n_exercises": len(ids),
                        "score": sum(best) / len(ids) if ids else None})
        return out

    @app.get("/api/chapters/{chapter_id}")
    def chapter(chapter_id: str):
        try:
            c = library.chapter(chapter_id)
        except KeyError:
            raise HTTPException(404, f"no chapter {chapter_id!r}")
        prog = store.progress()
        idx = [ch.id for ch in library.chapters].index(chapter_id)
        nav = {
            "prev": library.chapters[idx - 1].id if idx > 0 else None,
            "next": library.chapters[idx + 1].id if idx + 1 < len(library.chapters) else None,
        }
        return {
            "id": c.id, "title": c.title, "hours": c.hours, "html": c.body_html, "nav": nav,
            "exercises": {e.id: {"id": e.id, "title": e.title, "points": e.points, "prompt_html": e.prompt_html,
                                 "progress": prog.get(e.id)} for e in c.exercises},
        }

    @app.post("/api/grade")
    def grade(req: GradeRequest):
        try:
            ex = library.exercise(req.exercise_id)
        except KeyError:
            raise HTTPException(404, f"no exercise {req.exercise_id!r}")
        try:
            result = grader.grade(ex, req.answer).to_dict()
        except GraderNotConfigured as e:
            raise HTTPException(503, str(e))
        except GradingFailed as e:
            raise HTTPException(502, str(e))
        attempt_id = store.add_attempt(ex.id, req.answer, result)
        return {"attempt_id": attempt_id, **result}

    @app.post("/api/chat")
    def chat(req: ChatRequest):
        chapter_md, chapter_title = "", ""
        if req.chapter_id:
            try:
                c = library.chapter(req.chapter_id)
            except KeyError:
                raise HTTPException(404, f"no chapter {req.chapter_id!r}")
            chapter_md, chapter_title = c.tutor_md, c.title
        try:
            reply = tutor.ask(
                req.message, selection=req.selection, chapter_md=chapter_md, chapter_title=chapter_title,
                history=[t.model_dump() for t in req.history],
            )
        except GraderNotConfigured as e:
            raise HTTPException(503, str(e))
        except ChatFailed as e:
            raise HTTPException(502, str(e))
        return {"reply": reply, "model": tutor.model}

    @app.get("/api/exercises/{exercise_id}/attempts")
    def attempts(exercise_id: str):
        return store.attempts(exercise_id)

    @app.get("/api/exercises/{exercise_id}/solution")
    def solution(exercise_id: str):
        try:
            ex = library.exercise(exercise_id)
        except KeyError:
            raise HTTPException(404, f"no exercise {exercise_id!r}")
        store.mark_revealed(exercise_id)
        return {"html": ex.solution_html}

    @app.get("/api/progress")
    def progress():
        return store.progress()

    @app.post("/api/reload")
    def reload():
        library.reload()
        return {"chapters": len(library.chapters)}

    app.mount("/static", TextbookStatic(directory=STATIC), name="static")

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    return app


def main():
    ap = argparse.ArgumentParser(description="Serve the interactive textbook.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--reload", action="store_true", help="auto-reload on code changes (development)")
    args = ap.parse_args()
    import uvicorn
    print(f"Textbook at http://{args.host}:{args.port}")
    if args.reload:
        uvicorn.run("varcourse.textbook.server:create_app", factory=True, host=args.host, port=args.port, reload=True)
    else:
        uvicorn.run(create_app(), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
