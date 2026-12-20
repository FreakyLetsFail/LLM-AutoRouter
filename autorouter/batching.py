"""Bound the GPU queue and coalesce concurrent requests without blocking the event loop."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress

from .routing import setting


class Batcher:
    def __init__(self, router):
        self.router = router
        self.queue = asyncio.Queue(setting("ROUTER_QUEUE_SIZE", 128, 1, 4096, int))
        self.size = setting("ROUTER_BATCH_SIZE", 8, 1, 128, int)
        self.delay = (
            setting("ROUTER_BATCH_MS", 2 if router.network else 0, 0, 100) / 1000
        )
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inference")
        self.task = asyncio.create_task(self._run())

    async def close(self):
        self.task.cancel()
        with suppress(asyncio.CancelledError):
            await self.task
        self.pool.shutdown(wait=True, cancel_futures=True)

    async def route(self, query):
        future = asyncio.get_running_loop().create_future()
        self.queue.put_nowait((query, future))
        return await future

    async def _run(self):
        loop = asyncio.get_running_loop()
        while True:
            batch = [await self.queue.get()]
            if self.delay and self.size > 1 and self.queue.qsize() < self.size - 1:
                await asyncio.sleep(self.delay)
            while len(batch) < self.size and not self.queue.empty():
                batch.append(self.queue.get_nowait())
            active = [(q, f) for q, f in batch if not f.cancelled()]
            if not active:
                continue
            try:
                results = await loop.run_in_executor(
                    self.pool, self.router.route_many, [q for q, _ in active]
                )
                for (_, future), result in zip(active, results, strict=True):
                    if not future.done():
                        future.set_result(result)
            except Exception as exc:
                for _, future in active:
                    if not future.done():
                        future.set_exception(exc)
