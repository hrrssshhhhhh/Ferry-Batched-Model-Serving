import asyncio
from concurrent.futures import ThreadPoolExecutor

from app.models.base import Model


class BatcherStopped(Exception):
    """Raised to callers whose request was still waiting when the batcher stopped."""


class QueueFull(Exception):
    """Raised by submit when `max_queue_size` requests are already waiting."""


class QueueTimeout(Exception):
    """Raised to a caller whose request waited `queue_timeout_ms` without being dispatched."""


class Batcher:
    """Dynamic batcher for ONE model: groups concurrent requests into one model call.

    A batch closes when it holds `max_batch_size` items or `max_wait_ms` has passed since its
    first item, whichever comes first. `workers` threads run the model, so at most `workers` batches overlap
    (default 1: never).
    At most `max_queue_size` requests wait; a request not dispatched within `queue_timeout_ms` of
    entering the queue fails with QueueTimeout. Once dispatched, a request always runs to completion.
    Assigning `model` swaps models between batches: each batch reads it once when dispatched, so a running batch
    finishes on the old model. Every version must preprocess identically (queued items were preprocessed by the old one).
    """

    def __init__(self, model: Model, max_batch_size: int, max_wait_ms: float,
                 max_queue_size: int = 64, queue_timeout_ms: float = 2000, on_batch=None,
                 workers: int = 1, init_worker=None):
        self.model = model
        self.on_batch = on_batch or (lambda size: None)  # called with the size of every model call
        self.max_batch_size = max_batch_size
        self.max_wait = max_wait_ms / 1000
        self.max_queue_size = max_queue_size
        self.queue_timeout = queue_timeout_ms / 1000
        self.workers = workers
        # init_worker runs once in each inference thread (e.g. to set its torch thread count)
        self._pool = ThreadPoolExecutor(workers, f"infer-{model.name}", init_worker)
        self._queue: asyncio.Queue | None = None
        self._task: asyncio.Task | None = None
        self._inflight: set[asyncio.Task] = set()  # batches currently executing, at most `workers`
        self._stopped = False

    def start(self) -> None:
        self._queue = asyncio.Queue(self.max_queue_size)
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        """Stop collecting. Batches already executing finish and their callers get results;
        everything not yet executing fails with BatcherStopped."""
        self._stopped = True
        if self._task is None:
            return
        self._task.cancel()
        await asyncio.gather(self._task, return_exceptions=True)
        await asyncio.gather(*self._inflight)
        while not self._queue.empty():
            self._fail([self._queue.get_nowait()])
        self._pool.shutdown(wait=True)

    def full(self) -> bool:
        """True if submit would raise QueueFull right now. A cheap early check only: the queue can fill
        between this call and submit, so submit's put_nowait stays the authoritative check."""
        return self._queue is not None and self._queue.full()

    async def submit(self, item) -> tuple[dict, int, Model]:
        """Queue one already-preprocessed item; return `(result, batch_size, model)` where result is its
        postprocessed dict, batch_size is how many items shared its model call and model is the one that ran it.
        Raises the item's own exception if it failed, QueueFull, QueueTimeout or BatcherStopped."""
        if self._stopped or self._queue is None:
            raise BatcherStopped("batcher is not running")
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        # Not wait_for on the future: that would cancel it even after dispatch and discard the result.
        # Dispatch cancels this timer instead, so only a still-waiting request can time out.
        timer = loop.call_later(self.queue_timeout, _expire, fut)
        try:
            self._queue.put_nowait((item, fut, loop.time(), timer))
        except asyncio.QueueFull:
            timer.cancel()
            raise QueueFull(f"{self.max_queue_size} requests already waiting") from None
        return await fut

    @staticmethod
    def _fail(entries) -> None:
        for _, fut, _, _ in entries:
            if not fut.done():
                fut.set_exception(BatcherStopped("batcher stopped before the request ran"))

    async def _loop(self) -> None:
        loop = asyncio.get_running_loop()
        batch: list = []
        try:
            while True:
                batch = [await self._queue.get()]
                deadline = batch[0][2] + self.max_wait  # from the first item's arrival, not from when we picked it up
                while len(batch) < self.max_batch_size:
                    remaining = deadline - loop.time()
                    try:
                        if remaining <= 0:  # also covers max_wait_ms=0: take only what is already queued
                            batch.append(self._queue.get_nowait())
                        else:
                            batch.append(await asyncio.wait_for(self._queue.get(), remaining))
                    except (asyncio.QueueEmpty, TimeoutError):
                        break
                # Collecting overlapped with running batches; if every worker is busy, wait for one to finish.
                if len(self._inflight) >= self.workers:
                    # asyncio.wait never cancels the batches, even when we are cancelled while waiting
                    await asyncio.wait(self._inflight, return_when=asyncio.FIRST_COMPLETED)
                    # Items may have timed out during that wait; drop them so they do not hold batch slots.
                    batch = [e for e in batch if not e[1].done()]
                    # A worker is free now: top up with whatever arrived while it was busy, so a saturated
                    # server runs full batches instead of whatever the short wait window caught.
                    while len(batch) < self.max_batch_size and not self._queue.empty():
                        e = self._queue.get_nowait()
                        if not e[1].done():
                            batch.append(e)
                live = [e for e in batch if not e[1].done()]  # skip callers that gave up
                if live:
                    for e in live:
                        e[3].cancel()  # dispatched: no longer allowed to time out
                    task = asyncio.create_task(self._execute(live))
                    self._inflight.add(task)
                    task.add_done_callback(self._inflight.discard)  # runs before the wait above wakes
                batch = []
        except asyncio.CancelledError:
            self._fail(batch)  # collected but never dispatched
            raise

    @staticmethod
    def _run_batch(model: Model, items: list) -> list[dict]:
        results = model.postprocess(model.predict(items))
        if len(results) != len(items):
            raise RuntimeError(f"model returned {len(results)} results for {len(items)} items")
        return results

    async def _execute(self, live: list) -> None:
        """Never raises: every future in `live` ends up with a result or an exception."""
        try:
            await self._execute_batch(live)
        except Exception as e:  # a bug outside the guarded model calls (e.g. on_batch): fail the callers, never hang them
            for _, fut, _, _ in live:
                if not fut.done():
                    fut.set_exception(e)
        except BaseException:  # cancelled (event loop shutting down): callers still get an answer
            self._fail(live)
            raise

    async def _execute_batch(self, live: list) -> None:
        loop = asyncio.get_running_loop()
        items = [e[0] for e in live]
        model = self.model  # read once: a swap during this batch (predict, postprocess, retries) applies to the next one
        self.on_batch(len(items))
        try:
            results = await loop.run_in_executor(self._pool, self._run_batch, model, items)
            outcomes = [(r, len(live), model) for r in results]
        except Exception as batch_error:
            if len(live) == 1:
                outcomes = [batch_error]
            else:  # find the bad item by running each alone
                outcomes = []
                for item in items:
                    self.on_batch(1)
                    try:
                        outcomes.append(((await loop.run_in_executor(self._pool, self._run_batch, model, [item]))[0], 1, model))
                    except Exception as e:
                        outcomes.append(e)
        for (_, fut, _, _), out in zip(live, outcomes):
            if fut.done():
                continue
            if isinstance(out, Exception):
                fut.set_exception(out)
            else:
                fut.set_result(out)


def _expire(fut: asyncio.Future) -> None:
    if not fut.done():
        fut.set_exception(QueueTimeout("request waited too long in the queue"))
