"""How good is the triage, measured two ways.

1. Cross-validation on the 190 tickets, repeated with different splits. Each
   time the confidence threshold is chosen on the training part only.
2. The 36 "fresh" tickets, written after the model and the urgency rules were
   finished and never used to adjust them. The urgency rules were written while
   looking at the 190, so their numbers there flatter them; the fresh set is the
   fair test for them.
"""

from __future__ import annotations

import csv
import json
import statistics
import time
from collections import Counter
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from .data import CATEGORIES, Ticket, load_tickets
from .model import Triage

TARGET = 0.95


def load_fresh() -> list[Ticket]:
    with resources.files("triage").joinpath("data/fresh.tsv").open(encoding="utf-8", newline="") as handle:
        return [Ticket(r["text"], r["lang"], r["category"], r["priority"])
                for r in csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)]


def score(model: Triage, tickets: list[Ticket]) -> dict[str, Any]:
    predictions = [model.predict(t.text) for t in tickets]
    truth = [t.category for t in tickets]
    guessed = [p.category for p in predictions]
    auto = [i for i, p in enumerate(predictions) if not p.needs_person]
    urgent = [i for i, t in enumerate(tickets) if t.priority == "urgent"]
    flagged = [i for i, p in enumerate(predictions) if p.priority == "urgent"]

    def recall(field: str) -> float | None:
        if not urgent:
            return None
        return sum(getattr(predictions[i], field) == "urgent" for i in urgent) / len(urgent)

    return {
        "tickets": len(tickets),
        "accuracy": float(np.mean([a == b for a, b in zip(truth, guessed)])),
        "macro_f1": float(f1_score(truth, guessed, labels=list(CATEGORIES), average="macro", zero_division=0)),
        "routed_without_a_person": len(auto) / len(tickets),
        "accuracy_when_routed_without_a_person": (float(np.mean([truth[i] == guessed[i] for i in auto]))
                                                 if auto else None),
        "urgent_tickets": len(urgent),
        "urgent_found_by_model_alone": recall("priority_model"),
        "urgent_found_with_rules": recall("priority"),
        "flagged_urgent_that_were_urgent": (sum(tickets[i].priority == "urgent" for i in flagged) / len(flagged)
                                            if flagged else None),
        "mistakes": [[tickets[i].text[:70], truth[i], guessed[i]] for i in range(len(tickets)) if truth[i] != guessed[i]],
        "urgent_missed": [tickets[i].text[:70] for i in urgent if predictions[i].priority != "urgent"],
    }


def cross_validate(tickets: list[Ticket], repeats: int = 3) -> dict[str, Any]:
    labels = [t.category for t in tickets]
    runs = []
    for repeat in range(repeats):
        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=100 + repeat)
        for train, test in folds.split(tickets, labels):
            model = Triage(TARGET, seed=repeat).fit([tickets[i] for i in train])
            runs.append(score(model, [tickets[i] for i in test]))

    def spread(key: str) -> dict[str, float]:
        values = [r[key] for r in runs if r[key] is not None]
        return {"mean": round(statistics.mean(values), 3), "sd": round(statistics.stdev(values), 3)}

    keys = ("accuracy", "macro_f1", "routed_without_a_person", "accuracy_when_routed_without_a_person",
            "urgent_found_by_model_alone", "urgent_found_with_rules", "flagged_urgent_that_were_urgent")
    return {"folds": len(runs), **{key: spread(key) for key in keys}}


def run() -> dict[str, Any]:
    tickets, fresh = load_tickets(), load_fresh()
    majority = Counter(t.category for t in tickets).most_common(1)[0]
    started = time.perf_counter()
    model = Triage(TARGET).fit(tickets)
    trained = time.perf_counter() - started
    fresh_score = score(model, fresh)
    started = time.perf_counter()
    for ticket in fresh:
        model.predict(ticket.text)
    per_ticket = (time.perf_counter() - started) / len(fresh) * 1000
    return {
        "target_accuracy": TARGET,
        "threshold_chosen": round(model.threshold, 3),
        "baseline_always_most_common": round(majority[1] / len(tickets), 3),
        "cross_validation": cross_validate(tickets),
        "fresh": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in fresh_score.items()},
        "train_seconds": round(trained, 2),
        "ms_per_ticket": round(per_ticket, 2),
    }


def render(r: dict[str, Any]) -> str:
    cv, fresh = r["cross_validation"], r["fresh"]

    def both(key: str) -> str:
        value = fresh[key]
        return f"{cv[key]['mean']:.0%} ± {cv[key]['sd']:.0%} | " + (f"{value:.0%}" if value is not None else "-")

    lines = [
        "# Evaluation", "",
        f"Cross-validation: {cv['folds']} folds over 190 tickets. Fresh: {fresh['tickets']} tickets written after "
        f"the model and rules were finished. Target accuracy for tickets that skip a person: {r['target_accuracy']:.0%}.",
        "", "| | Cross-validation (mean ± sd) | Fresh tickets |", "|---|---:|---:|",
        f"| Category accuracy | {both('accuracy')} |",
        f"| Category macro-F1 | {both('macro_f1')} |",
        f"| Routed without a person | {both('routed_without_a_person')} |",
        f"| **Accuracy of those** | **{both('accuracy_when_routed_without_a_person')}** |",
        f"| Urgent tickets found, model alone | {both('urgent_found_by_model_alone')} |",
        f"| **Urgent tickets found, model + rules** | **{both('urgent_found_with_rules')}** |",
        f"| Flagged urgent that really were | {both('flagged_urgent_that_were_urgent')} |",
        "",
        f"Always answering the most common category would be right {r['baseline_always_most_common']:.0%} of the time.",
        f"Training takes {r['train_seconds']} s; one ticket takes {r['ms_per_ticket']} ms.",
        "", "## Fresh tickets put in the wrong category", "", "| Ticket | Label | Predicted |", "|---|---|---|",
    ]
    lines += [f"| {text} | {truth} | {guess} |" for text, truth, guess in fresh["mistakes"]] or ["| none | | |"]
    lines += ["", "## Fresh urgent tickets not flagged urgent", ""]
    lines += [f"- {text}" for text in fresh["urgent_missed"]] or ["- none"]
    return "\n".join(lines) + "\n"


def main(out_dir: str = "reports") -> dict[str, Any]:
    report = run()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "metrics.md").write_text(render(report), encoding="utf-8")
    print(render(report))
    return report
