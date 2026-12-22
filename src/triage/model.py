"""Category and urgency, and the decision about when a person must look.

Two linear models on character and word n-grams, small enough to train in a
second and to explain. Their probabilities are not trusted as they come: the
confidence needed to skip a person is chosen by cross-validation on the training
tickets, so that automatically routed tickets reach a target accuracy.

Urgency also passes through a short list of rules (a hacked account, a charge the
customer did not make, a dangerous product, the site being down). Rules can only
raise urgency, never lower it: missing an urgent ticket costs far more than
looking at a normal one too early.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import FeatureUnion, Pipeline

from .data import Ticket

URGENT_RULES = {
    "account taken over": r"hack|changed (?:the|my) (?:email|password)|password was changed|"
                          r"entrado en mi cuenta|cambiad[oa] el correo|pedidos? .* (?:never made|yo no hice)",
    "charge not made by the customer": r"never ordered|not me|unauthori[sz]ed|no he comprado|"
                                       r"(?:charged|taken|took|cobrad[oa]s?) (?:\w+ ){0,3}(?:twice|two times|3 payments|three)|"
                                       r"dos veces",
    "product safety": r"smok|fire|melt|derreti|quem|swallow|danger|peligros|burn",
    "service down": r"\b50[03]\b|is down|whole (?:web)?site|no funciona|nothing happens|no hace nada",
    "other customers' data exposed": r"other customers'? (?:names|data|addresses)",
    "medicine": r"medica(?:tion|mento)",
    "police or legal": r"\bpolice\b|polic[ií]a|lawyer|abogad",
}
_RULES = {name: re.compile(pattern, re.I) for name, pattern in URGENT_RULES.items()}


def urgent_reasons(text: str) -> list[str]:
    return [name for name, pattern in _RULES.items() if pattern.search(text)]


def _pipeline() -> Pipeline:
    features = FeatureUnion([
        ("words", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
        ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2)),
    ])
    return Pipeline([("features", features),
                     ("model", LogisticRegression(alpha=0.1, class_weight="balanced", max_iter=3000))])


def choose_threshold(probabilities: np.ndarray, correct: np.ndarray, target: float) -> float:
    """The lowest confidence at which tickets above it are right `target` of the time."""
    order = np.argsort(-probabilities)
    running = np.cumsum(correct[order]) / np.arange(1, len(order) + 1)
    passing = np.where(running >= target)[0]
    if len(passing) == 0:
        return 1.01  # nothing can skip a person
    return float(probabilities[order][passing.max()])


@dataclass(frozen=True)
class Prediction:
    category: str
    confidence: float
    priority: str
    priority_model: str
    urgent_reasons: tuple[str, ...]
    needs_person: bool
    why: tuple[str, ...]
    alternatives: tuple[tuple[str, float], ...]


class Triage:
    def __init__(self, target_accuracy: float = 0.95, seed: int = 0) -> None:
        self.target_accuracy = target_accuracy
        self.seed = seed
        self.category_model = _pipeline()
        self.priority_model = _pipeline()
        self.threshold = 1.01

    def fit(self, tickets: list[Ticket]) -> "Triage":
        texts = [t.text for t in tickets]
        categories = np.array([t.category for t in tickets])
        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.seed)
        # Out-of-fold probabilities: what the model says about tickets it has not seen.
        held_out = cross_val_predict(_pipeline(), texts, categories, cv=folds, method="predict_proba")
        labels = np.array(sorted(set(categories)))
        correct = labels[held_out.argmax(axis=1)] == categories
        self.threshold = choose_threshold(held_out.max(axis=1), correct, self.target_accuracy)
        self.category_model.fit(texts, categories)
        self.priority_model.fit(texts, [t.priority for t in tickets])
        return self

    def predict(self, text: str) -> Prediction:
        probabilities = self.category_model.predict_proba([text])[0]
        classes = self.category_model.classes_
        ranked = sorted(zip(classes, probabilities), key=lambda pair: -pair[1])
        category, confidence = ranked[0]
        priority_model = str(self.priority_model.predict([text])[0])
        reasons = tuple(urgent_reasons(text))
        priority = "urgent" if reasons else priority_model
        why = []
        if confidence < self.threshold:
            why.append(f"not sure of the category ({confidence:.0%}, needs {self.threshold:.0%})")
        if priority == "urgent":
            why.append("urgent: " + ", ".join(reasons) if reasons else "urgent according to the model")
        if len(text.split()) < 4:
            why.append("too short to tell what is wrong")
        return Prediction(
            category=str(category), confidence=round(float(confidence), 3), priority=priority,
            priority_model=priority_model, urgent_reasons=reasons, needs_person=bool(why), why=tuple(why),
            alternatives=tuple((str(c), round(float(p), 3)) for c, p in ranked[1:3]),
        )
