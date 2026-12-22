from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from triage.api import create_app
from triage.data import ARTICLES, CATEGORIES, load_tickets
from triage.evaluate import load_fresh
from triage.model import Triage, choose_threshold, urgent_reasons
from triage.redact import mask_cards, redact
from triage.replies import ArticleIndex, GeminiWriter, guess_language, template_draft
from triage.service import TriageService


@pytest.fixture(scope="module")
def model():
    return Triage().fit(load_tickets())


@pytest.fixture()
def client(model, tmp_path):
    service = TriageService(model, corrections=tmp_path / "corrections.jsonl")
    with TestClient(create_app(service)) as test_client:
        test_client.service = service
        yield test_client


def test_labels_are_valid_and_every_category_has_examples_in_both_languages():
    tickets = load_tickets()
    assert len(tickets) >= 180 and len(load_fresh()) >= 30
    for category in CATEGORIES:
        langs = {t.lang for t in tickets if t.category == category}
        assert langs == {"en", "es"}, category
    seen = {t.text for t in tickets}
    assert not seen & {t.text for t in load_fresh()}  # the fresh set is really new


def test_threshold_picks_the_lowest_confidence_that_keeps_the_target():
    confidence = np.array([0.99, 0.95, 0.90, 0.80, 0.60, 0.40])
    correct = np.array([1, 1, 1, 0, 1, 0])
    assert choose_threshold(confidence, correct, 0.75) == 0.60  # top five: 4/5 right
    assert choose_threshold(confidence, correct, 1.0) == 0.90
    assert choose_threshold(confidence, np.zeros(6), 0.9) > 1  # nothing may skip a person


def test_clear_tickets_are_routed(model):
    p = model.predict("Tracking says delivered but there is nothing at my door, where is my parcel?")
    assert p.category == "delivery" and p.priority != "urgent"


@pytest.mark.parametrize("text, reason", [
    ("Somebody hacked my account and changed my email", "account taken over"),
    ("There's a charge I never ordered on my card", "charge not made by the customer"),
    ("The heater started smoking", "product safety"),
    ("Website down, error 503", "service down"),
    ("Necesito el medicamento mañana", "medicine"),
])
def test_rules_raise_urgency(model, text, reason):
    assert reason in urgent_reasons(text)
    p = model.predict(text)
    assert p.priority == "urgent" and p.needs_person


def test_rules_only_raise_urgency(model):
    p = model.predict("Do you sell gift wrapping?")
    assert p.urgent_reasons == () and p.priority == p.priority_model


def test_vague_tickets_go_to_a_person(model):
    p = model.predict("hola")
    assert p.needs_person and "too short to tell what is wrong" in p.why


def test_redaction_keeps_order_numbers_and_removes_personal_data():
    text = ("Order 4821390012 please. Card 4111 1111 1111 1111, mail me at ana.perez@example.com "
            "or call +34 612 345 678. IBAN ES91 2100 0418 4502 0005 1332")
    clean, kinds = redact(text)
    assert kinds == ["card", "email", "iban", "phone"]
    assert "4821390012" in clean and "4111" not in clean and "example.com" not in clean and "612" not in clean
    assert mask_cards("card 4111111111111111") == "card [card ending 1111]"
    assert mask_cards("order 1234567890123") == "order 1234567890123"  # fails the Luhn check: not a card
    assert redact("call 612-345-678 or (91) 555 0199")[0] == "call [phone] or [phone]"
    assert redact("tracking 1Z999AA10123456784, order #48213")[1] == []


def test_language_and_articles():
    assert guess_language("No me ha llegado el pedido") == "es"
    assert guess_language("My order has not arrived") == "en"
    index = ArticleIndex()
    assert index.best("charged twice", "billing", "en").id == "KB-101"
    assert index.best("me cobraron dos veces", "billing", "es").id == "KB-101-es"
    assert {a.lang for a in ARTICLES} == {"en", "es"}
    draft = template_draft(index.best("it melted", "returns", "en"), "en", urgent=True)
    assert "urgent" in draft.text and draft.article_ids == ["KB-302"]


class FakeGemini:
    def __init__(self, reply):
        self.calls, self.reply = [], reply
        self.models = SimpleNamespace(generate_content=self._generate)

    def _generate(self, **kwargs):
        self.calls.append(kwargs)
        if isinstance(self.reply, Exception):
            raise self.reply
        return SimpleNamespace(text=self.reply)


def test_gemini_draft_gets_only_redacted_text_and_must_cite_its_article():
    article = ArticleIndex().best("charged twice", "billing", "en")
    fake = FakeGemini("Sorry about that. The second charge should drop off in 3 to 5 days [KB-101].")
    draft = GeminiWriter(fake).write("charged twice on 4111 1111 1111 1111, me@example.com", article, "en", False)
    assert draft.writer == "gemini" and draft.article_ids == ["KB-101"]
    prompt = fake.calls[0]["contents"]
    assert "4111" not in prompt and "example.com" not in prompt and "KB-101" in prompt

    made_up = GeminiWriter(FakeGemini("Refunded per policy [KB-999].")).write("charged twice", article, "en", False)
    assert made_up.writer == "template" and "not given" in made_up.warnings[0]
    down = GeminiWriter(FakeGemini(ConnectionError())).write("charged twice", article, "en", False)
    assert down.writer == "template" and "unavailable" in down.warnings[0]


def test_api_flow(client, tmp_path):
    t = client.post("/tickets", json={"text": "I was charged twice, card 4111 1111 1111 1111"}).json()
    assert "4111 1111" not in t["text"] and "[card ending 1111]" in t["text"]
    assert t["priority"] == "urgent" and t["status"] == "needs_person" and t["draft"]["text"]

    queue = client.get("/tickets").json()
    assert queue[0]["id"] == t["id"]

    done = client.post(f"/tickets/{t['id']}/decision", json={"category": "account", "priority": "urgent"}).json()
    assert done["status"] == "done" and done["team"] == "Accounts & security"
    assert done["history"][-1]["detail"] == {"category": {"before": t["category"], "after": "account"}}
    saved = json.loads((tmp_path / "corrections.jsonl").read_text(encoding="utf-8"))
    # Only the last four digits survive, as on any receipt.
    assert saved["category"] == "account" and "4111" not in saved["text"]


def test_api_rejects_bad_input(client):
    assert client.post("/tickets", json={"text": "   "}).status_code == 422
    assert client.post("/tickets", json={"text": "x" * 5001}).status_code == 422
    assert client.post("/tickets", json={"text": "hi", "priority": "low"}).status_code == 422
    t = client.post("/tickets", json={"text": "where is my order"}).json()
    assert client.post(f"/tickets/{t['id']}/decision", json={"category": "spam", "priority": "low"}).status_code == 422
    assert client.get("/tickets/999").status_code == 404
    assert client.get("/").status_code == 200
