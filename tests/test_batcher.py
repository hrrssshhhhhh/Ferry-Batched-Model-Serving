import asyncio
import gc
import threading
import time
import weakref

import pytest

from app.batcher import Batcher, BatcherStopped, QueueFull, QueueTimeout
from app.models.base import Model


class EchoModel(Model):
    """Echoes ints. A negative item makes the whole predict call raise (a 'bad' item)."""

    name = "echo"
    input_kind = "text"

    def __init__(self, delay=0.0):
        self.delay = delay
        self.gate = None  # a threading.Event: predict blocks until it is set
        self.batch_sizes = []
        self.running = 0
        self.max_running = 0
        self._lock = threading.Lock()

    def load(self):
        pass

    def preprocess(self, raw):
        return raw

    def predict(self, batch):
        with self._lock:
            self.running += 1
            self.max_running = max(self.max_running, self.running)
            self.batch_sizes.append(len(batch))
        try:
            time.sleep(self.delay)
            if self.gate is not None:
                self.gate.wait(5)
            if any(x < 0 for x in batch):
                raise ValueError("bad item")
            return list(batch)
        finally:
            with self._lock:
                self.running -= 1

    def postprocess(self, outputs):
        return [{"value": o} for o in outputs]


def run(coro):
    return asyncio.run(coro)


async def with_batcher(model, max_batch_size, max_wait_ms, body):
    b = Batcher(model, max_batch_size, max_wait_ms)
    b.start()
    try:
        return await body(b)
    finally:
        await b.stop()


def test_batch_never_exceeds_max_and_batches_form():
    m = EchoModel(delay=0.02)

    async def body(b):
        return await asyncio.gather(*(b.submit(i) for i in range(25)))

    out = run(with_batcher(m, 8, 50, body))
    assert max(m.batch_sizes) <= 8
    assert max(m.batch_sizes) > 1
    assert sum(m.batch_sizes) == 25
    assert all(1 <= size <= 8 for _, size, _ in out)


def test_results_route_to_the_right_caller():
    async def body(b):
        return await asyncio.gather(*(b.submit(i) for i in range(30)))

    out = run(with_batcher(EchoModel(delay=0.01), 8, 20, body))
    assert [r for r, _, _ in out] == [{"value": i} for i in range(30)]


def test_lone_request_returns_within_max_wait():
    async def body(b):
        start = time.perf_counter()
        result = await b.submit(7)
        return result, time.perf_counter() - start

    (result, size, _), elapsed = run(with_batcher(EchoModel(), 8, 100, body))
    assert result == {"value": 7} and size == 1
    assert 0.05 <= elapsed < 1.0  # waited for the window, then ran


def test_zero_wait_does_not_wait():
    async def body(b):
        start = time.perf_counter()
        await b.submit(1)
        return time.perf_counter() - start

    assert run(with_batcher(EchoModel(), 8, 0, body)) < 0.5


def test_bad_item_fails_only_itself_and_loop_survives():
    m = EchoModel(delay=0.01)

    async def body(b):
        res = await asyncio.gather(*(b.submit(x) for x in [1, 2, -1, 3, 4]), return_exceptions=True)
        later = await b.submit(9)
        return res, later

    res, later = run(with_batcher(m, 8, 50, body))
    assert [r[0] if isinstance(r, tuple) else type(r) for r in res] == [{"value": 1}, {"value": 2}, ValueError, {"value": 3}, {"value": 4}]
    assert later[0] == {"value": 9}


def test_error_outside_model_call_fails_callers_instead_of_hanging():
    calls = []

    def on_batch(size):
        calls.append(size)
        if len(calls) == 1:
            raise RuntimeError("metrics broke")

    async def body():
        b = Batcher(EchoModel(), 8, 5, on_batch=on_batch)
        b.start()
        try:
            first = await asyncio.wait_for(asyncio.gather(b.submit(1), b.submit(2), return_exceptions=True), 2)
            return first, await asyncio.wait_for(b.submit(3), 2)
        finally:
            await b.stop()

    first, later = run(body())
    assert [type(r) for r in first] == [RuntimeError, RuntimeError]
    assert later[0] == {"value": 3}


def test_only_one_batch_executes_at_a_time():
    m = EchoModel(delay=0.03)

    async def body(b):
        await asyncio.gather(*(b.submit(i) for i in range(20)))

    run(with_batcher(m, 4, 5, body))
    assert m.max_running == 1
    assert len(m.batch_sizes) > 1


def test_cancelled_caller_is_skipped():
    m = EchoModel()

    async def body(b):
        doomed = asyncio.create_task(b.submit(1))
        await asyncio.sleep(0)  # let it enqueue
        doomed.cancel()
        result = await b.submit(2)
        return result

    result, _, _ = run(with_batcher(m, 8, 50, body))
    assert result == {"value": 2}
    assert m.batch_sizes == [1]  # the cancelled item was never run


def test_request_arriving_during_a_running_batch_is_served():
    m = EchoModel(delay=0.1)

    async def body(b):
        first = asyncio.create_task(b.submit(1))
        await asyncio.sleep(0.05)  # batch 1 is now executing
        second = await b.submit(2)
        return (await first), second

    first, second = run(with_batcher(m, 8, 0, body))
    assert first[0] == {"value": 1} and second[0] == {"value": 2}
    assert m.max_running == 1


def test_stop_fails_queued_requests_and_finishes_inflight_batch():
    m = EchoModel(delay=0.2)

    async def main():
        b = Batcher(m, 1, 0)
        b.start()
        running = asyncio.create_task(b.submit(1))
        await asyncio.sleep(0.05)  # item 1 executing
        queued = [asyncio.create_task(b.submit(i)) for i in (2, 3)]
        await asyncio.sleep(0.02)
        await asyncio.wait_for(b.stop(), 5)
        res = await asyncio.wait_for(asyncio.gather(running, *queued, return_exceptions=True), 5)
        with pytest.raises(BatcherStopped):
            await b.submit(4)
        return res

    res = run(main())
    assert res[0][0] == {"value": 1}  # in-flight batch still delivered
    assert all(isinstance(r, BatcherStopped) or r[0] in ({"value": 2}, {"value": 3}) for r in res[1:])
    assert any(isinstance(r, BatcherStopped) for r in res[1:])


def test_cancelled_while_batch_runs_does_not_break_loop():
    async def body(b):
        doomed = asyncio.create_task(b.submit(1))
        await asyncio.sleep(0.05)  # its batch is executing (0.2 s)
        doomed.cancel()
        return await b.submit(2)

    result, _, _ = run(with_batcher(EchoModel(delay=0.2), 8, 0, body))
    assert result == {"value": 2}


def test_pending_batch_keeps_filling_while_model_is_busy():
    m = EchoModel(delay=0.3)

    async def body(b):
        tasks = [asyncio.create_task(b.submit(0))]  # batch 1: runs ~0.01-0.31 s
        await asyncio.sleep(0.1)
        tasks.append(asyncio.create_task(b.submit(1)))  # first of batch 2; its 10 ms window closes at once
        await asyncio.sleep(0.05)
        tasks += [asyncio.create_task(b.submit(i)) for i in (2, 3)]  # arrive while batch 1 still runs
        await asyncio.gather(*tasks)

    run(with_batcher(m, 8, 10, body))
    assert m.batch_sizes == [1, 3]


def test_full_queue_rejects_immediately():
    async def main():
        b = Batcher(EchoModel(), 8, 50, max_queue_size=2)
        b.start()
        tasks = [asyncio.create_task(b.submit(i)) for i in range(3)]  # all enqueue before the loop drains any
        res = await asyncio.gather(*tasks, return_exceptions=True)
        await b.stop()
        return res

    res = run(main())
    assert res[0][0] == {"value": 0} and res[1][0] == {"value": 1}
    assert isinstance(res[2], QueueFull)


def test_queued_request_times_out_but_dispatched_one_finishes():
    m = EchoModel(delay=0.3)

    async def main():
        b = Batcher(m, 1, 0, queue_timeout_ms=100)
        b.start()
        running = asyncio.create_task(b.submit(1))
        await asyncio.sleep(0.02)  # item 1 dispatched; runs 0.3 s, longer than the timeout
        start = time.perf_counter()
        with pytest.raises(QueueTimeout):
            await b.submit(2)  # stuck behind item 1
        waited = time.perf_counter() - start
        first = await running
        await b.stop()
        return first, waited

    first, waited = run(main())
    assert first[0] == {"value": 1}  # dispatched before its deadline, so it kept its result
    assert waited < 0.25  # failed at its own deadline, not when the model freed up
    assert m.batch_sizes == [1]  # the timed-out item never ran


def test_requests_that_expire_while_waiting_do_not_take_batch_slots():
    m = EchoModel(delay=0.3)

    async def main():
        b = Batcher(m, 4, 0, queue_timeout_ms=200)
        b.start()
        first = asyncio.create_task(b.submit(0))
        await asyncio.sleep(0.02)  # item 0 runs until ~0.32 s
        dead = [asyncio.create_task(b.submit(i)) for i in (1, 2)]  # collected next; expire at ~0.22 s
        await asyncio.sleep(0.13)
        live = [asyncio.create_task(b.submit(i)) for i in (3, 4, 5)]  # still queued when the model frees
        res = await asyncio.gather(first, *dead, *live, return_exceptions=True)
        await b.stop()
        return res

    res = run(main())
    assert all(isinstance(r, QueueTimeout) for r in res[1:3])
    assert [r[0]["value"] for r in res[3:]] == [3, 4, 5]
    assert m.batch_sizes == [1, 3]  # not [1, 2, 1]: expired items 1, 2 must not hold slots in the batch


def test_two_workers_run_two_batches_at_once():
    m = EchoModel(delay=0.2)

    async def main():
        b = Batcher(m, 2, 0, workers=2)
        b.start()
        out = await asyncio.gather(*(b.submit(i) for i in range(8)))
        await b.stop()
        return out

    out = run(main())
    assert [r for r, _, _ in out] == [{"value": i} for i in range(8)]
    assert m.max_running == 2  # overlapped, and never more than `workers`
    assert max(m.batch_sizes) <= 2


def test_stop_finishes_every_executing_batch():
    m = EchoModel()
    m.gate = threading.Event()  # both batches stay executing until the test releases them: no timing race

    async def main():
        b = Batcher(m, 1, 0, workers=2)
        b.start()
        running = [asyncio.create_task(b.submit(i)) for i in (1, 2)]
        for _ in range(500):
            if m.running == 2:
                break
            await asyncio.sleep(0.01)
        queued = asyncio.create_task(b.submit(3))
        await asyncio.sleep(0.02)
        stopping = asyncio.create_task(b.stop())
        await asyncio.sleep(0.05)
        waited = not stopping.done()  # stop must wait for both executing batches
        m.gate.set()
        await asyncio.wait_for(stopping, 5)
        return waited, await asyncio.wait_for(asyncio.gather(*running, queued, return_exceptions=True), 5)

    try:
        waited, res = run(main())
    finally:
        m.gate.set()
    assert waited
    assert [r[0] for r in res[:2]] == [{"value": 1}, {"value": 2}]
    assert isinstance(res[2], BatcherStopped)
    assert m.max_running == 2


def test_swap_with_two_batches_executing():
    old, new = EchoModel(delay=0.2), EchoModel()

    async def main():
        b = Batcher(old, 1, 0, workers=2)
        b.start()
        running = [asyncio.create_task(b.submit(i)) for i in (1, 2)]
        await asyncio.sleep(0.05)  # both batches hold `old`
        b.model = new
        later = await b.submit(3)
        first = await asyncio.gather(*running)
        await b.stop()
        return [m for _, _, m in first], later[2]

    served_first, served_later = run(main())
    assert served_first == [old, old] and served_later is new
    assert old.batch_sizes == [1, 1] and new.batch_sizes == [1]


def test_old_model_freed_after_its_batches_finish():
    old = EchoModel(delay=0.1)
    ref = weakref.ref(old)

    async def main(b):
        b.start()
        running = [asyncio.create_task(b.submit(i)) for i in (1, 2)]
        await asyncio.sleep(0.03)
        b.model = EchoModel()
        await asyncio.gather(*running)  # results (which hold `old`) are dropped here
        await b.submit(3)
        await b.stop()

    b = Batcher(old, 1, 0, workers=2)
    del old
    run(main(b))
    gc.collect()
    assert ref() is None
