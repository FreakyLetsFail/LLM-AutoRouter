"""Probe a local deployment and optionally exercise each chat engine."""

import argparse
import json
import os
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
    print("Visible aliases", [m["id"] for m in call("/v1/models")[1]["data"]])
    messages = [
        {
            "role": "user",
            "content": "Design a distributed architecture with failover and replication.",
        }
    ]
    for question in (None, "Warum?"):
        if question:
            messages.extend(
                [
                    {"role": "assistant", "content": "Use replication."},
                    {"role": "user", "content": question},
                ]
            )
        _, result = call("/v1/route", {"messages": messages})
        print(result["model"], result["source"], result["reason"])
    if result["reason"] != "followup":
        raise RuntimeError("Unexpected follow-up routing")
    if args.chat:
        checked = set()
        for question in (
            "2 + 2",
            "Explain how bees communicate.",
            messages[0]["content"],
            "Explain Python lists.",
        ):
            _, route = call("/v1/route", {"prompt": question})
            actual, result = call(
                "/v1/chat/completions",
                {
                    "model": "auto",
                    "max_tokens": 64,
                    "messages": [{"role": "user", "content": question}],
                },
            )
            if (
                actual != route["model"]
                or not result["choices"][0]["message"]["content"]
            ):
                raise RuntimeError("Generation failed or fallback occurred")
            checked.add(actual)
        print("Verified generation on", sorted(checked))


if __name__ == "__main__":
    main()
