"""Local classification, evaluation and API entry point."""

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

from dotenv import load_dotenv

from autorouter.policy import LEVELS, Policy
from autorouter.routing import Router


def main():
    load_dotenv(".env")
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command")
    route = sub.add_parser("route", help="Classify a single prompt")
    route.add_argument("prompt")
    sub.add_parser("interactive", help="Classify a conversation until exit")
    test = sub.add_parser("evaluate")
    test.add_argument("dataset", nargs="?", default="test_prompts.json")
    test.add_argument("--batch", type=int, default=1)
    test.add_argument("--repeat", type=int, default=1)
    test.add_argument("--output", type=Path)
    test.add_argument("--calibrate", action="store_true")
    serve = sub.add_parser("serve")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.command == "serve":
        import uvicorn

        if not os.getenv("ROUTER_API_KEYS", "").strip(" ,"):
            parser.error("Configure ROUTER_API_KEYS before starting the API")
        uvicorn.run(
            "autorouter.api:app",
            host=args.host,
            port=args.port,
            access_log=False,
            proxy_headers=False,
            server_header=False,
        )
    elif args.command == "evaluate":
        from evaluation import evaluate

        data = evaluate(
            args.dataset, batch=args.batch, repeat=args.repeat, fit=args.calibrate
        )
        if args.output:
            args.output.parent.mkdir(exist_ok=True, parents=True)
            args.output.write_text(
                json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
        print(json.dumps(data["summary"], indent=2))
    else:
        router = Router()
        policy = Policy.load()

        def display(prompt, previous=None):
            result = router.route(prompt, previous)
            target, rule = policy.resolve(result, prompt, len(prompt))
            output = asdict(result)
            output.update(
                model=target,
                rule=rule,
                level=LEVELS[result.model],
                probabilities={LEVELS[k]: v for k, v in result.probabilities.items()},
            )
            print(json.dumps(output, ensure_ascii=False))
            return result.model

        if args.command == "route":
            display(args.prompt)
            return
        previous = None
        while True:
            try:
                prompt = input("Prompt (/reset, exit)> ").strip()
            except (EOFError, KeyboardInterrupt):
                return
            if prompt.lower() == "exit":
                return
            if prompt == "/reset":
                previous = None
            elif prompt:
                previous = display(prompt, previous)


if __name__ == "__main__":
    main()
