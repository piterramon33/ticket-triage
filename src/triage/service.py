"""Tickets in memory, the agent's queue, and corrections kept for retraining.

Storage is deliberately simple (a list behind a lock): the interesting part of
this project is the triage, not the database. Corrections are written to a
JSON Lines file, redacted, so they can be added to the training data.
"""

from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .data import CATEGORIES, PRIORITIES, TEAMS, load_tickets
from .model import Prediction, Triage
from .redact import mask_cards, redact
from .replies import ArticleIndex, Draft, GeminiWriter, guess_language, template_draft, writer_from_environment

MAX_CHARS = 5000

DEMO_TICKETS = [
    "I was charged twice for order #48213 and my card is 4111 1111 1111 1111, please refund one",
    "Tracking says delivered but there's nothing at my door, can you check order 50311?",
    "hola",
    "The hair dryer I bought started smoking and smells of burning plastic",
    "Mi cuenta está bloqueada y no me llega el código para entrar",
    "My package never arrived and the app crashes when I try to see the tracking",
    "Do you sell gift wrapping?",
]


class NotFound(Exception):
    pass


class BadRequest(ValueError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class Ticket:
    id: int
    text: str
    received_at: str
    prediction: Prediction
    language: str
    draft: Draft
    status: str  # routed | needs_person | done
    category: str
    priority: str
    team: str
    history: list[dict[str, Any]] = field(default_factory=list)


class TriageService:
    def __init__(self, model: Triage, *, writer: GeminiWriter | None = None,
                 corrections: Path | None = None) -> None:
        self.model = model
        self.writer = writer
        self.articles = ArticleIndex()
        self.corrections = corrections
        self._tickets: dict[int, Ticket] = {}
        self._lock = threading.Lock()

    @classmethod
    def default(cls) -> "TriageService":
        return cls(Triage().fit(load_tickets()), writer=writer_from_environment(),
                   corrections=Path.home() / ".triage" / "corrections.jsonl")

    def _draft(self, text: str, category: str, lang: str, urgent: bool) -> Draft:
        article = self.articles.best(text, category, lang)
        if self.writer is not None:
            return self.writer.write(text, article, lang, urgent)
        return template_draft(article, lang, urgent)

    def receive(self, text: str) -> Ticket:
        text = mask_cards(text.strip())
        if not text:
            raise BadRequest("The ticket is empty.")
        if len(text) > MAX_CHARS:
            raise BadRequest(f"The ticket is longer than {MAX_CHARS} characters.")
        prediction = self.model.predict(text)
        lang = guess_language(text)
        draft = self._draft(text, prediction.category, lang, prediction.priority == "urgent")
        with self._lock:
            ticket = Ticket(
                id=len(self._tickets) + 1, text=text, received_at=_now(), prediction=prediction, language=lang,
                draft=draft, status="needs_person" if prediction.needs_person else "routed",
                category=prediction.category, priority=prediction.priority, team=TEAMS[prediction.category],
                history=[{"at": _now(), "action": "received", "by": "model",
                          "detail": {"category": prediction.category, "priority": prediction.priority,
                                     "confidence": prediction.confidence}}],
            )
            self._tickets[ticket.id] = ticket
        return ticket

    def get(self, ticket_id: int) -> Ticket:
        try:
            return self._tickets[ticket_id]
        except KeyError:
            raise NotFound from None

    def list(self, status: str | None = None) -> list[Ticket]:
        order = {"urgent": 0, "normal": 1, "low": 2}
        tickets = [t for t in self._tickets.values() if status is None or t.status == status]
        return sorted(tickets, key=lambda t: (t.status == "done", order[t.priority], -t.id))

    def decide(self, ticket_id: int, *, category: str, priority: str) -> Ticket:
        """A person confirms or corrects the triage. The correction is kept for retraining."""
        if category not in CATEGORIES or priority not in PRIORITIES:
            raise BadRequest("Unknown category or priority.")
        with self._lock:
            ticket = self.get(ticket_id)
            changed = {k: {"before": getattr(ticket, k), "after": v}
                       for k, v in (("category", category), ("priority", priority)) if getattr(ticket, k) != v}
            if changed and category != ticket.category:
                ticket.draft = self._draft(ticket.text, category, ticket.language, priority == "urgent")
            ticket.category, ticket.priority, ticket.team = category, priority, TEAMS[category]
            ticket.status = "done"
            ticket.history.append({"at": _now(), "action": "corrected" if changed else "confirmed", "by": "agent",
                                   "detail": changed})
        if changed and self.corrections is not None:
            self.corrections.parent.mkdir(parents=True, exist_ok=True)
            clean, _ = redact(ticket.text)
            with self.corrections.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"text": clean, "category": category, "priority": priority,
                                         "model_said": asdict(ticket.prediction)}, ensure_ascii=False) + "\n")
        return ticket
