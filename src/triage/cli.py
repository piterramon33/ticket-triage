"""triage serve | classify TEXT | eval"""

from __future__ import annotations

import argparse
import json


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="triage", description="Support ticket triage")
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve", help="run the API and the agent page")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--demo", action="store_true", help="start with a few fictional tickets")
    classify = sub.add_parser("classify", help="triage one ticket and print the result")
    classify.add_argument("text")
    evaluate = sub.add_parser("eval", help="measure the triage")
    evaluate.add_argument("--out", default="reports")
    args = parser.parse_args(argv)

    if args.command == "eval":
        from .evaluate import main as run_eval

        run_eval(args.out)
        return 0
    if args.command == "classify":
        from dataclasses import asdict

        from .data import load_tickets
        from .model import Triage

        print(json.dumps(asdict(Triage().fit(load_tickets()).predict(args.text)), indent=2, ensure_ascii=False))
        return 0

    import uvicorn

    from .api import create_app
    from .service import TriageService

    service = TriageService.default()
    if args.demo:
        from .service import DEMO_TICKETS

        for text in DEMO_TICKETS:
            service.receive(text)
    uvicorn.run(create_app(service), host="127.0.0.1", port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
