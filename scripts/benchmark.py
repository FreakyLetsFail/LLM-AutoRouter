"""Measure the local HTTP routing API using unique public synthetic inputs only."""

import argparse
import asyncio
import json
import math
import os
from collections import Counter
from pathlib import Path
from time import perf_counter

import httpx


async def run(args):
    examples = json.loads(
        (Path(__file__).resolve().parents[1] / "tests/data/holdout.json").read_text()
    )
    key = os.environ["ROUTER_API_KEYS"].split(",")[0].strip()
    times = []
    statuses = Counter()
    pending = iter(range(args.requests))
    async with httpx.AsyncClient(
        base_url=f"http://127.0.0.1:{args.port}",
        timeout=120,
        trust_env=False,
        headers={"Authorization": "Bearer " + key},
        limits=httpx.Limits(
            max_connections=args.concurrency, max_keepalive_connections=args.concurrency
        ),
    ) as client:
        ready = (await client.get("/readyz")).raise_for_status().json()
        (
            await client.post("/v1/route", json={"prompt": "Warm up the router"})
        ).raise_for_status()

        async def worker():
            for i in pending:
                text = examples[i % len(examples)]["prompt"] + f" [{i}]"
                tick = perf_counter()
                try:
                    response = await client.post("/v1/route", json={"prompt": text})
                    statuses[str(response.status_code)] += 1
                    if response.status_code == 200:
                        times.append((perf_counter() - tick) * 1000)
                except httpx.HTTPError:
                    statuses["transport_error"] += 1

        start = perf_counter()
        await asyncio.gather(*(worker() for _ in range(args.concurrency)))
        elapsed = perf_counter() - start
        times.sort()
        print(
            json.dumps(
                {
                    **ready,
                    "requests": args.requests,
                    "concurrency": args.concurrency,
                    "status": statuses,
                    "success_per_second": round(len(times) / elapsed, 2),
                    **{
                        f"p{q}_ms": round(times[math.ceil(q * len(times) / 100) - 1], 2)
                        if times
                        else None
                        for q in (50, 95, 99)
                    },
                }
            )
        )
        if len(times) != args.requests:
            raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.requests < 1 or not 1 <= args.concurrency <= 1024:
        parser.error("Choose a positive request count and 1–1024 clients")
    asyncio.run(run(args))
