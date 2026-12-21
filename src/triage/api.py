"""HTTP API and the agent page."""

from dataclasses import asdict
from importlib import resources

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from .data import CATEGORIES, PRIORITIES, TEAMS
from .service import BadRequest, NotFound, Ticket, TriageService


class NewTicket(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1)


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    category: str
    priority: str


def _out(ticket: Ticket) -> dict:
    return asdict(ticket)


def create_app(service: TriageService) -> FastAPI:
    app = FastAPI(title="Ticket Triage", version="0.1.0")

    @app.exception_handler(NotFound)
    async def _not_found(request: Request, exc: NotFound):
        return JSONResponse({"detail": "Not found"}, status_code=404)

    @app.exception_handler(BadRequest)
    async def _bad(request: Request, exc: BadRequest):
        return JSONResponse({"detail": str(exc)}, status_code=422)

    @app.post("/tickets", status_code=201)
    def receive(body: NewTicket):
        return _out(service.receive(body.text))

    @app.get("/tickets")
    def queue(status: str | None = None):
        return [_out(t) for t in service.list(status)]

    @app.get("/tickets/{ticket_id}")
    def get(ticket_id: int):
        return _out(service.get(ticket_id))

    @app.post("/tickets/{ticket_id}/decision")
    def decide(ticket_id: int, body: Decision):
        return _out(service.decide(ticket_id, category=body.category, priority=body.priority))

    @app.get("/meta")
    def meta():
        return {"categories": CATEGORIES, "priorities": PRIORITIES, "teams": TEAMS,
                "threshold": service.model.threshold, "writer": "gemini" if service.writer else "template"}

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index():
        return resources.files("triage").joinpath("static/index.html").read_text(encoding="utf-8")

    return app
