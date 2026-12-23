# Ticket Triage

[![CI](https://github.com/piterramon33/ticket-triage/actions/workflows/ci.yml/badge.svg)](https://github.com/piterramon33/ticket-triage/actions/workflows/ci.yml)

Reads a customer support message and decides which team it belongs to and how urgent it is. When
it is not sure enough, it says so and leaves the decision to an agent. It also drafts a reply from
the help centre, which an agent always reviews before sending.

The data is fictional: 226 tickets for a made-up online shop, in English and Spanish, written and
labelled by hand.

## Results

This is a small-data baseline, and the numbers say so. Measured with `triage eval`; the full report
is in [reports/metrics.md](reports/metrics.md).

| | Cross-validation, 190 tickets (mean ± sd over 15 folds) | 36 fresh tickets |
|---|---:|---:|
| Category accuracy (6 categories) | 56% ± 7% | 75% |
| Routed with no person involved | 8% ± 8% | 0% |
| Accuracy of the tickets routed with no person | 77% ± 29% (target was 95%) | - |
| Urgent tickets caught, model alone | 13% ± 13% | 3 of 7 |
| **Urgent tickets caught, model + rules** | **88% ± 15%** | **4 of 7** |

Always guessing the most common category would be right 18% of the time.

What these say:

- **The category model is far better than guessing, and far from good enough to act alone.**
  190 examples across 6 categories and 2 languages is very little data.
- **The safety threshold did not hit its target.** It is chosen so that tickets above it are right
  95% of the time. With so few tickets to calibrate on, the ones that passed it were right 77% of
  the time on average. Because the threshold is high, almost everything goes to an agent, which is
  the safe way to fail.
- **The urgency rules matter most, and they overfit.** They were written while reading the 190
  tickets and catch 88% of the urgent ones there, but only 4 of 7 in the fresh set. They missed
  "I don't recognise this charge", "insulin supplies" and "login alerts from another country":
  the same situations, in words the rules had not seen.

The 36 fresh tickets were written after the model and the rules were committed, and nothing was
adjusted after seeing how they scored. One person wrote and labelled every ticket, so even the fresh
set shares that person's way of writing.

## How a ticket is handled

```
customer message
   │  card numbers masked before anything is stored ("[card ending 1111]")
   ▼
category model ── confidence below the threshold ──┐
   │                                                │
urgency model + rules (rules can only raise it) ────┤── urgent, or too short to tell
   │                                                ▼
 routed to the team                         agent's queue, urgent first
   │                                                │
   └──────────── reply draft from the matching help article ──► an agent edits and sends it
                                                    │
                         agent's correction is saved, redacted, for retraining
```

- **Two linear models** (scikit-learn, character and word n-grams). They train in seconds, and their
  mistakes can be inspected.
- **The threshold is learned, not picked.** It comes from cross-validation on the training tickets,
  as the lowest confidence at which routed tickets are right 95% of the time.
- **Urgency rules only raise urgency.** Missing an urgent ticket costs far more than looking at a
  normal one early.
- **Nothing is sent to a customer automatically.** The system writes drafts; an agent sends replies.
- **Personal data:** card numbers are masked as tickets arrive, keeping only the last four digits.
  Before a ticket goes to Gemini or into the corrections file, emails, phone numbers, card numbers
  and IBANs are removed too. Order and tracking numbers are kept, because agents need them. Names
  and street addresses are not detected.

## Quick start

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra dev
uv run triage serve --demo     # http://127.0.0.1:8000 with a few fictional tickets
uv run triage classify "I was charged twice for my order"
uv run triage eval             # writes reports/
uv run pytest
```

Reply drafts come from templates that point at the matching help article. With `GEMINI_API_KEY`
set, Gemini writes them instead, from the same article. It receives the redacted ticket and must
cite the article it was given; otherwise the template is used.

| Method and path | What |
|---|---|
| `POST /tickets` `{text}` | triage a message |
| `GET /tickets?status=needs_person` | the agent's queue, urgent first |
| `POST /tickets/{id}/decision` `{category, priority}` | confirm or correct; corrections are kept |
| `GET /meta` | categories, threshold, who writes drafts |

## Limitations

- **Too little data to rely on.** The next step is not a cleverer model but a few thousand real,
  labelled tickets. The corrections file is there to collect them.
- **No live Gemini call has been made.** The draft writer is tested with a fake client: what is
  redacted before sending, the citation check and the fallback.
- **Tickets are kept in memory.** Restarting the server empties the queue; only corrections persist.
- **No login.** The server listens on this machine only.

## Layout

```
src/triage/
  data.py        categories, teams, help articles; data/tickets.tsv and data/fresh.tsv
  model.py       the two models, the urgency rules and the threshold
  redact.py      personal data removal
  replies.py     article search, templates and the Gemini writer
  service.py     the queue and agents' corrections
  api.py         FastAPI and the agent page
  evaluate.py    the measurements above
```
