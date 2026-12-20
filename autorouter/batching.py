"""Bound the inference queue and coalesce concurrent requests without retaining completed batches."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from time import perf_counter

from .routing import setting


class Batcher:
    def __init__(self, router):
        self.router = router
        self.queue = asyncio.Queue(setting("ROUTER_QUEUE_SIZE", 128, 1, 4096, int))
        self.size = setting("ROUTER_BATCH_SIZE", 8, 1, 128, int)
        self.delay = (
            setting("ROUTER_BATCH_MS", 2 if router.network else 0, 0, 100) / 1000
        )
        self.timeout = setting("ROUTER_TIMEOUT", 15, 0.01, 300)
        self.stats = dict(
            batches=0, requests=0, failed=0, rejected=0, timeouts=0, inference_ms=0.0
        )
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inference")
        self.task = asyncio.create_task(self._run())

    async def close(self):
        self.task.cancel()
        with suppress(asyncio.CancelledError):
            await self.task
        while not self.queue.empty():
            self.queue.get_nowait()[1].cancel()
            self.queue.task_done()
        self.pool.shutdown(wait=True, cancel_futures=True)

    async def route(self, query):
        future = asyncio.get_running_loop().create_future()
        try:
            self.queue.put_nowait((query, future))
            async with asyncio.timeout(self.timeout):
                return await future
        except asyncio.QueueFull:
            self.stats["rejected"] += 1
            raise
        except TimeoutError:
            self.stats["timeouts"] += 1
            raise

    async def _run(self):
        while True:
            # A separate frame prevents the idle worker from holding the previous request.
            await self._batch(await self.queue.get())

    async def _batch(self, first):
        batch = [first]
        try:
            if self.delay and self.size > 1 and self.queue.qsize() < self.size - 1:
                await asyncio.sleep(self.delay)
            while len(batch) < self.size and not self.queue.empty():
                batch.append(self.queue.get_nowait())
            active = [(q, f) for q, f in batch if not f.cancelled()]
            if not active:
                return
            start = perf_counter()
            self.stats["batches"] += 1
            self.stats["requests"] += len(active)
            try:
                results = await asyncio.get_running_loop().run_in_executor(
                    self.pool, self.router.route_many, [q for q, _ in active]
                )
                for (_, future), result in zip(active, results, strict=True):
                    if not future.done():
                        future.set_result(result)
            except Exception:
                self.stats["failed"] += len(active)
                for _, future in active:
                    if not future.done():
                        future.set_exception(RuntimeError("Inference failed"))
            finally:
                self.stats["inference_ms"] += (perf_counter() - start) * 1000
        finally:
            for _, future in batch:
                if not future.done():
                    future.cancel()
                self.queue.task_done()
