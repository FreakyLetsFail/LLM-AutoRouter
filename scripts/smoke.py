"""Probe a local deployment and optionally exercise each chat engine."""

import argparse
import json
import os
import secrets
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--chat", action="store_true", help="Generate a short answer on every tier"
    )
    args = parser.parse_args()
    key = os.getenv("ROUTER_API_KEYS", "").split(",")[0].strip()
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def call(endpoint, body=None, method=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(
            "http://127.0.0.1:8000" + endpoint,
            data=data,
            headers=headers,
            method=method,
        )
        with client.open(req, timeout=180) as reply:
            return reply.headers.get("X-Routed-Tier"), json.loads(
                reply.read() or "null"
            )

    print("Router", call("/readyz")[1])
    sid = secrets.token_hex(16)
    try:
        for prompt in (
            "Entwirf eine verteilte Architektur mit Failover und Transaktionen.",
            "Warum?",
        ):
            _, result = call("/v1/route", {"prompt": prompt, "session_id": sid})
            print(result["model"], result["source"], result["reason"])
        if result["reason"] != "followup":
            raise RuntimeError("Unexpected follow-up routing")
    finally:
        call("/v1/sessions/" + sid, method="DELETE")
    if args.chat:
        for tier in ("mini", "chatgpt5.6", "opus"):
            actual, result = call(
                "/v1/chat/completions",
                {
                    "model": tier,
                    "max_tokens": 32,
                    "messages": [{"role": "user", "content": "Say hello."}],
                },
            )
            if actual != tier or not result["choices"][0]["message"]["content"]:
                raise RuntimeError("Failed to verify " + tier)
            print("Generation OK", tier)


if __name__ == "__main__":
    main()
