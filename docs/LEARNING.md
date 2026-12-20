# Ferry: what I built and why

Study notes for interviews. Each idea is written twice: first in proper technical language (the way to say it in an interview), then **In simple words** right below it. The file grows with every phase.

Code references point at the real files, so you can open them while reading.

---

## Part 0 · The project in one breath

Ferry is an ML inference server written from scratch in Python. It accepts concurrent HTTP requests for two models (ResNet-50 for image classification, DistilBERT SST-2 for sentiment), groups concurrent requests into batches with a hand-written dynamic batcher, and runs each batch in a single forward pass. Later phases add backpressure, caching, ONNX/INT8 acceleration, live model swaps, monitoring and a cloud deployment. Every design choice is measured with load tests rather than assumed.

**In simple words:** Ferry is a waiter for AI models. Lots of people send it pictures or sentences at the same time. Instead of cooking one order at a time, it collects a few orders that arrived together and cooks them in one go, then hands each person their own plate. Then I measured whether that actually makes things faster.

### Why this project exists

"Design a system that serves a model to many users" is a classic system-design interview question. Most candidates answer from blog posts. Ferry lets me answer with numbers I measured myself, including the cases where my idea did not work.

**In simple words:** Anyone can say "batching makes it faster". I can say "I tried it, here is when it was 25% faster and here is when it was 20% slower, and here is why."

---

## Part 1 · Phase 0: setup

### Python 3.12 + uv, CPU-only PyTorch

The project uses `uv` for dependency and environment management (`pyproject.toml` + `uv.lock`). PyTorch and torchvision are pulled from the `pytorch-cpu` index via `[tool.uv.sources]`, because the default wheels bundle CUDA and are over 2 GB, which would bloat the Docker image in Phase 5.

**In simple words:** `uv` installs the libraries and locks their exact versions so the project runs the same on any machine. I picked the small CPU-only version of PyTorch because my laptop has no usable GPU for this, and the normal version is huge.

### Lock file and reproducibility

`uv.lock` pins every transitive dependency to an exact version and hash. Anyone running `uv sync` gets an identical environment, which matters because benchmark numbers can change between library versions.

**In simple words:** The lock file is a shopping list with exact brands and sizes. If someone else buys from the same list, they get exactly my setup, so my speed numbers can be repeated.

---

## Part 2 · Phase 1: the naive server and baseline numbers

### The Model interface (`app/models/base.py`)

Every model implements one abstract base class with four methods: `load()` (load weights, switch to eval mode), `preprocess(raw)` (one raw request → one model-ready item, raising `ValueError` on bad input), `predict(batch)` (one forward pass over a list of items) and `postprocess(outputs)` (one JSON-serialisable dict per item, in order). The server and batcher only talk to this interface, so adding a model, or swapping PyTorch for ONNX Runtime in Phase 4, does not touch the serving code.

**In simple words:** Every model has to follow the same four-step recipe: get ready, clean up the input, think, and write the answer nicely. Because all models follow the same recipe, the server does not care which model it is talking to. I can plug in a new model like a new appliance into the same socket.

### Why `predict` takes a list, even in the naive server

`predict` always receives a batch (a list of length ≥ 1). The naive server just passes a list of one. This means the batcher needs no special model code: batching is purely a serving concern.

**In simple words:** The model always expects a tray of orders. Without batching, the tray has one order on it. With batching, the tray has eight. The model does not need to know the difference.

### ResNet-50 (`app/models/resnet.py`)

ResNet-50 is a 50-layer convolutional neural network trained on ImageNet (1,000 classes). Preprocessing decodes the JPEG with Pillow, converts it to RGB, then applies the weights' own transforms (resize, centre crop to 224×224, normalise with ImageNet mean/std). `predict` stacks the tensors with `torch.stack` into shape `[batch, 3, 224, 224]` and runs a forward pass under `torch.inference_mode()`. `postprocess` applies softmax and returns the top-5 labels with probabilities.

**In simple words:** ResNet-50 looks at a photo and guesses what's in it out of 1,000 things (cat, car, pizza…). Before it looks, every photo is resized to the same small square so they can be stacked together like a deck of cards. It returns its five best guesses with how sure it is.

### `torch.inference_mode()` and `.eval()`

`.eval()` switches layers like dropout and batch-norm to inference behaviour. `inference_mode()` disables autograd tracking (no gradient graph is built), which saves memory and time. Both are required for correct and fast serving.

**In simple words:** During training the model keeps notes so it can learn from mistakes. When serving, it is not learning anymore, so I tell it to stop keeping notes. That makes it faster and use less memory.

### DistilBERT SST-2 (`app/models/distilbert.py`)

DistilBERT is a distilled (smaller, about 40% fewer parameters, about 60% faster) version of BERT, a transformer language model. The checkpoint used is fine-tuned on SST-2 (Stanford Sentiment Treebank), a binary sentiment task: POSITIVE or NEGATIVE. Preprocessing tokenizes the text into input IDs, truncated at 512 tokens (the model's maximum sequence length).

**In simple words:** DistilBERT reads a sentence and says if it is happy or unhappy. Before reading, the sentence is chopped into word pieces and each piece becomes a number. Anything longer than 512 pieces is cut off because the model cannot read more than that.

### FastAPI, Uvicorn and ASGI

FastAPI is a Python web framework built on Starlette; Uvicorn is the ASGI server that runs it. ASGI (Asynchronous Server Gateway Interface) lets one process handle many connections concurrently on a single event loop. The API has `POST /predict/{model}` (multipart file for ResNet, JSON `{"text": ...}` for DistilBERT) and `GET /health`.

**In simple words:** FastAPI is the menu and the rules for ordering. Uvicorn is the front door that takes the orders in. ASGI is what lets one front desk handle many customers at once instead of finishing one completely before greeting the next.

### The event loop, and `async def` vs plain `def` routes

FastAPI runs `async def` handlers directly on the event loop, so any blocking call inside them (like a 100 ms model forward pass) freezes every other request. Plain `def` handlers are run in a thread pool (AnyIO's default limit is 40 threads), so they run in parallel without blocking the loop. The naive server uses a plain `def` route on purpose.

**In simple words:** The event loop is one very fast receptionist. If the receptionist personally cooks a meal, nobody else gets served until it's done. A plain `def` route hands the cooking to one of about 40 kitchen helpers, so the receptionist stays free.

### What "naive" means here (the fair baseline)

The naive server is parallel and unbatched: each request runs its own `predict([item])` in a thread-pool thread, so up to ~40 model calls run at the same time. This is the fair comparison for batching. An optional serial variant (`FERRY_SERIAL=1`, a lock around the model call) exists as a weaker reference line. Comparing batching against a serial server would inflate the gain.

**In simple words:** To prove batching helps, I compare it against a server that is already doing its best without batching: many requests at once, each on its own. Comparing against a server that does one request at a time would be cheating, like racing a car against someone walking.

### Torch threads (intra-op parallelism) and oversubscription

PyTorch parallelises each operation (for example a matrix multiply) across `torch.get_num_threads()` threads, by default one per core. With 40 concurrent requests each using 10 threads, the OS juggles 400 busy threads on 10 cores: this is oversubscription, and context switching and cache thrashing make everything slower. Setting `FERRY_TORCH_THREADS=1` for the naive server ("tuned naive") gives each request one thread, so ten requests fill ten cores cleanly. `configure_torch_threads()` in `base.py` applies the setting and `/health` reports it.

**In simple words:** Each request can split its work among helpers. If every one of 40 requests grabs 10 helpers, you have 400 helpers fighting over 10 desks, and they waste time swapping seats. Giving each request just one helper means 10 requests sit at 10 desks and just work. The "untuned" server was up to 3× slower only because of this.

### Load testing with Locust (`loadtest/locustfile.py`)

Locust simulates N concurrent users. Each user sends a request, waits for the reply, then sends the next (`wait_time = constant(0)`), which is a closed-loop load model. Inputs are varied (50 JPEGs, 200 sentences) so caches and identical-input effects do not flatter the numbers. Runs are headless with `--csv` for repeatable output.

**In simple words:** Locust is a crowd of fake users. Each fake user orders, waits for the food, then immediately orders again. I give them different photos and sentences so the server can't cheat by remembering the last answer.

### Closed loop vs open loop

In a closed-loop test, the number of users is fixed and each waits for its reply, so a slow server automatically receives fewer requests: load self-regulates. In an open-loop test, requests arrive at a fixed rate regardless of how fast the server replies, which is how real overload happens. Phase 3 and Experiment 4 need open loop (Locust `constant_throughput`) to actually overload the server.

**In simple words:** In my normal tests, customers wait politely for their food before ordering again, so the kitchen can never be truly flooded. Real life isn't polite: new customers keep walking in no matter how slow the kitchen is. To test overload, I need the impolite version.

### Throughput, latency and percentiles (p50 / p95 / p99)

Throughput is successful requests per second. Latency is the time for one request. p50 is the median; p95 means 95% of requests were faster than this; p99 is the slowest 1% boundary. Averages hide the tail: one 10-second request among a hundred 50 ms ones barely moves the average but ruins that user's experience. Production SLOs are written in percentiles.

**In simple words:** Throughput is how many plates leave the kitchen per second. Latency is how long one customer waits. p95 means "95 out of 100 people waited less than this". I care about the slowest people, not the average, because the average hides the person who waited ten minutes.

### Little's Law (a sanity check on my own numbers)

For a stable system, L = λ × W: the number of requests in the system equals throughput times average time in the system. In a closed loop with 50 users, L = 50, so at 22.5 req/s the average latency must be about 50 / 22.5 ≈ 2.2 s. My measured numbers match this, which is a quick way to catch a broken benchmark.

**In simple words:** If 50 people are always in the restaurant and 22 leave per second, each person must be staying about 2 seconds. If my measurements had said 0.1 seconds, I'd know something was broken.

### Benchmark hygiene (`scripts/run_baseline.py`)

The laptop is an Intel i5-13450HX with performance cores (P-cores) and efficiency cores (E-cores). The runner pins the server to logical cores 0–9 and Locust to 10–11 with CPU affinity (Locust's `--processes` is unsupported on Windows), leaving 12–15 for background apps. A 10-second preflight aborts if the laptop is on battery or the benchmark cores are over 15% busy. Every point gets a 30-second discarded warm-up, then a 60-second measured run. Each CSV row records CPU, cores, RAM, commit hash, torch threads and batcher settings.

**In simple words:** A speed test is only fair if the track is the same every time. So the server and the fake users get their own CPU cores and don't fight. The test refuses to run on battery (the laptop slows itself down on battery). It warms up first, like stretching before a race, and writes down every setting so anyone can repeat it.

### Lesson learned: one run is not a result

Early single runs drifted up to 50% between sessions (battery power, busy E-cores). The fix was to repeat runs, alternate the two configurations (naive, batched, naive, batched) so drift hits both equally, and report the median with min–max. The README explicitly marks the old single-run numbers as unreliable instead of quietly deleting them.

**In simple words:** I once got a result that looked amazing (1.8× faster) and it turned out the laptop was just in a different mood that day. Now I run each test several times, take the middle value, and admit when an old number was wrong.

---

## Part 3 · Phase 2: the dynamic batcher (`app/batcher.py`)

### Why batching should help at all

A forward pass has fixed per-call overhead (Python dispatch, kernel launch, memory allocation) and is built from matrix multiplies, which run more efficiently on larger matrices (better cache reuse and SIMD utilisation). Running eight inputs as one `[8, …]` tensor amortises the overhead and turns several small matrix multiplies into one bigger one. On GPUs this effect is huge; on CPUs it is modest.

**In simple words:** Starting the oven has a cost, whatever you bake. Baking eight cookies on one tray costs much less than turning the oven on eight times. On a GPU the tray is enormous; on a CPU the tray is small, so the saving is smaller.

### Dynamic batching: the size-or-timeout rule

Each model has its own `Batcher` with an `asyncio.Queue`. A background task takes the first request, then keeps collecting until either `max_batch_size` items are collected (default 8) or `max_wait_ms` (default 5 ms) has passed since the first item arrived, whichever comes first. This is the same rule as Triton's dynamic batcher and Ray Serve's `@serve.batch`. The deadline is measured from the first item's arrival time (stored with it in the queue), not from when the loop picked it up, so a busy loop does not silently stretch the wait.

**In simple words:** The bus leaves when it's full (8 seats) or when the first passenger has waited 5 ms, whichever happens first. Busy times: full buses leave quickly. Quiet times: a lonely passenger never waits more than 5 ms. The clock starts when the first passenger reaches the stop, not when the driver notices them.

### The trade-off: latency vs throughput

A larger `max_batch_size` and longer `max_wait_ms` increase throughput under load but add queueing delay to each request, especially at low load where a request waits for others that never come. Experiments 2 and 3 measure this curve.

**In simple words:** Waiting longer to fill the bus moves more people per hour but each person waits longer at the stop. There is no free lunch; you pick the balance.

### Futures: how each caller gets its own answer

`submit(item)` creates an `asyncio.Future`, puts `(item, future, arrival_time)` on the queue, and `await`s the future. After the batch runs, the batcher calls `future.set_result(...)` on each entry in order, so result *i* goes to caller *i*. Each caller also gets the `batch_size` it was part of.

**In simple words:** Each customer gets a numbered ticket (the future) and waits. When the batch is cooked, each plate is handed to the matching ticket number. Nobody gets someone else's food.

### Preprocess before queueing

Image decoding and tokenizing happen in each request's handler (`asyncio.to_thread(m.preprocess, raw)` in `app/main.py`), in parallel, off the event loop. Only ready tensors or token IDs enter the queue. Otherwise the single batcher loop would decode every image one by one and become the bottleneck. It also means most bad inputs are rejected with 400 before they can reach a batch.

**In simple words:** Each customer chops their own vegetables before joining the line, so the chef only cooks. If the chef had to chop for everyone, the chef would be the slow part. And if a customer brings rotten vegetables, they're turned away at the door, not in the middle of cooking.

### Inference off the event loop, one worker thread per model

The model call runs via `loop.run_in_executor` on a `ThreadPoolExecutor(max_workers=1)` per model. Off the loop, because a blocking forward pass would freeze all request handling. Exactly one worker, so two batches of the same model never compete for the same cores; the batched server uses all 10 torch threads inside that one call. PyTorch releases the GIL inside its C++ kernels, so this thread does real parallel work.

**In simple words:** One dedicated chef per model, working in the back kitchen so the receptionist stays free. Only one chef, so two batches never fight over the stove. That chef uses all 10 burners for each batch.

### Overlapping collection with execution, then topping up

While batch N runs in the worker thread, the loop is already collecting batch N+1. Before dispatching, it awaits the in-flight batch (wrapped in `asyncio.shield` so cancelling the loop cannot cancel a running batch), then tops up with anything that arrived while the model was busy. Under saturation this produces full batches rather than whatever the 5 ms window caught.

**In simple words:** While the chef cooks one tray, the next tray is being filled. When the chef is free, the waiter grabs everyone else who showed up in the meantime and adds them to the tray, so the chef always cooks a full tray when the restaurant is busy.

### Skipping callers that gave up

When forming a batch, entries whose future is already `done()` (for example the client disconnected or was cancelled) are dropped, so the model never wastes compute on requests nobody is waiting for. Phase 3's per-request timeout builds on this.

**In simple words:** If someone left the restaurant before their food was cooked, don't cook it.

### Dynamic padding for DistilBERT

Transformers need a rectangular tensor, so shorter sentences in a batch are padded. Ferry pads each batch only to its longest sentence (`tokenizer.pad`), not to a fixed 512, and passes an attention mask so the model ignores padding. The padded-token fraction is logged at debug level. The cost: one long sentence in a batch makes every sentence in that batch pay for its length. Sorting or bucketing by length would reduce that (optional, not done).

**In simple words:** To stack sentences like bricks they must be the same length, so short ones get blank filler. I only fill up to the longest sentence in that group, not to the maximum possible size. A "mask" tells the model "ignore the filler". The downside: one very long sentence makes the whole group slow.

### Error isolation: one bad input fails only itself

If a whole batch call raises, `_execute` retries each item alone; each request then gets its own result or its own exception. A single bad input therefore cannot fail seven good requests. `_execute` is written so that it never raises: every future always ends up resolved, so no caller hangs forever.

**In simple words:** If a tray of eight burns, the chef cooks each one separately to find the bad ingredient. Seven people still get food; only the one with the bad order gets an error. And every customer always gets *some* answer, never silence.

### Graceful stop (`Batcher.stop`) and 503

On shutdown the collecting loop is cancelled. A batch already executing finishes and its callers get results; items collected but never dispatched, and anything still queued, fail with `BatcherStopped`, which the API turns into HTTP 503. The thread pool is shut down with `wait=True`. Phase 3 extends this to full graceful shutdown.

**In simple words:** At closing time, food already in the oven is finished and served. People still in line are told politely "we're closed" (503) instead of being left waiting forever.

### Testing with a dummy model (`tests/dummy_model.py`)

Unit tests use a tiny `DummyModel` that doubles numbers and records every batch size it sees, with an optional delay. This lets tests check exact batching behaviour (never above `max_batch_size`, a lone request returns within `max_wait_ms` + inference time, results go to the right caller, a bad item fails alone) in milliseconds, with no model downloads. Tests that load real weights are marked `integration` and excluded by default (`addopts = "-m 'not integration'"`), which also keeps CI fast later.

**In simple words:** To test the waiter, I don't need a real chef. A fake chef that just doubles numbers and writes down tray sizes is enough to prove the waiter is doing its job, and the tests run in a blink.

---

## Part 4 · Phase 2 results, and why they came out this way

### The numbers (repeated runs, 50 users, medians)

| model | tuned naive | batched | ratio |
|---|---|---|---|
| DistilBERT | 112 req/s | 140 req/s | 1.25× faster |
| ResNet-50 | 28.5 req/s | 22.5 req/s | 0.79× (slower) |

**In simple words:** Batching made the sentence model 25% faster and the photo model 20% slower.

### Why ResNet-50 got slower on CPU (likely cause, not yet proven)

ResNet-50 is compute-heavy: each image is already a large convolution workload. With 1 thread per request, 10 concurrent requests keep all 10 cores fully busy with no coordination cost. A batched call instead splits one big workload across 10 intra-op threads, which scales sub-linearly (synchronisation between threads, memory bandwidth limits, serial parts of the graph). On a GPU the opposite holds, because a single image cannot fill thousands of GPU cores.

**In simple words:** Each photo is already a big job. Ten workers each doing one whole photo is perfectly efficient. Ten workers sharing one giant tray of photos have to keep coordinating, and that wastes time. On a GPU, with thousands of tiny workers, one photo can't keep them busy, so batching wins there.

### Why DistilBERT got faster

Short sentences produce small matrix multiplies with high per-call overhead relative to the actual math. Grouping them gives bigger, more efficient matrix operations and amortises Python and dispatch overhead, which outweighs the padding cost.

**In simple words:** Each sentence is a tiny job, so the "turning the oven on" cost is a big part of it. Grouping tiny jobs saves that cost. Photos were big jobs, so there was little overhead to save.

### How to talk about a negative result

The plan's target ("clearly higher than baseline at 50+ users") was met modestly for DistilBERT and not met for ResNet-50. That is reported as-is. A possible follow-up (Phase 2b, not done) is a batched ResNet with two inference workers of 5 threads each, combining batching with some request-level parallelism.

**In simple words:** I didn't hide the bad result. Saying "here is where my idea failed, here is my best explanation, and here is what I'd try next" is more convincing in an interview than claiming everything worked.

---

## Part 5 · Phase 3: reliability (backpressure, limits, timeouts, cache, shutdown)

Phase 3 is about what happens when things go wrong: more traffic than the server can handle, hostile or huge inputs, Redis going down, and the server being stopped mid-request. Settings are in `app/main.py` (environment variables) and the README's "Reliability settings" section.

**In simple words:** Phases 1 and 2 made the restaurant fast. Phase 3 makes sure it doesn't fall apart when it gets crowded, when someone orders something ridiculous, or when it's closing time.

### Why an unbounded queue is dangerous

In Phase 2 the batcher's `asyncio.Queue` had no size limit. If requests arrive faster than the model can serve them (an open-loop overload), the queue grows forever. By Little's Law (L = λ × W), if L keeps growing while throughput λ is fixed at the server's capacity, the wait W keeps growing too: latency has no upper bound. Memory grows with every queued tensor, and eventually every request is late, because each new request waits behind all the old ones. The server is still "working" but useful throughput (answers that arrive in time) drops towards zero. Phase 2 already showed the symptom in a closed loop: ResNet p50 was 5.5 s at 100 users (noted in `scripts/run_baseline.py`).

**In simple words:** If the bus stop line can grow forever, then in a rush hour the line just gets longer and longer. Everyone eventually gets a bus, but they all arrive hours late, so nobody is happy. A line that never stops growing also needs more and more space.

### Bounded queue and load shedding: 429 + Retry-After

The queue is now created as `asyncio.Queue(max_queue_size)` (default 64 per model, `FERRY_MAX_QUEUE_SIZE`; `FERRY_MAX_QUEUE_SIZE_<MODEL>` overrides it for one model, see "Sizing the queue" below). `submit` uses `put_nowait`; if the queue is full it raises `QueueFull` immediately, and the API answers **429 Too Many Requests** with `Retry-After: 1`. This is load shedding: rejecting extra work fast and cheaply, so the requests already accepted still finish in reasonable time. A fast "no" also lets a client or load balancer retry elsewhere, instead of hanging.

**In simple words:** When the line at the bus stop is full, new people are told straight away "come back in a second" instead of joining a line that will make everyone late. Turning a few people away quickly keeps the bus on time for the people already waiting.

### Where the bound really is

`max_queue_size` limits only the `asyncio.Queue`. The batcher loop also pulls up to `max_batch_size` (8) items out of the queue into the batch it is collecting, and one more batch can be executing in the worker thread. So per model, up to 64 requests wait in the queue, plus up to 8 in the batch being collected, plus up to 8 in the batch currently running: about 80 accepted requests at most. Requests still being decoded or tokenized (before `submit`) are not counted at all. Queue size alone is not a time limit: at the Phase 2 ResNet rate (about 22.5 req/s), 64 queued requests are roughly 2.8 s of work, more than the 2 s queue timeout. For ResNet the timeout is what actually caps the wait; the last requests in a full queue would time out before their turn. The overload test confirmed this (about 23% 504s), which is why ResNet now runs with a per-model bound of 24 (below).

All of this (queue bound, 429, 504) exists only in batched mode. Naive mode has no queue of its own: requests wait for Starlette's thread pool (40 threads) with no bound and no timeout, so only `--limit-concurrency` limits it.

**In simple words:** The "64 people" sign is only on the waiting line. Eight more people may already be standing at the bus door, and up to eight more are on the bus that is driving, so about 80 in total. And for the slow photo model, 64 people is already more than two seconds of work, so the people at the back of a full line run out of time (the two-second rule, below) before their turn. These rules only exist in the batching restaurant; the simple one-cook-per-order version has no line limit.

### 429 vs 503 vs 504

- **429** (Too Many Requests): this model's queue is full right now. Retry later (`Retry-After: 1`). A client problem in the sense of "you (all) are sending too much".
- **503** (Service Unavailable): the server cannot take work at all: it is shutting down (`BatcherStopped`), or Uvicorn's `--limit-concurrency` is reached.
- **504** (Gateway Timeout): the request was accepted but waited longer than `FERRY_QUEUE_TIMEOUT_MS` (default 2000) without being dispatched, so it was dropped and never ran. The clock starts when the request enters the queue (after decoding), not when it reached the server. Strictly, 504 is meant for gateways and proxies; I use it because it says "timed out" and is clearly different from 429 and 503.

All three are mapped in `infer_batched` in `app/main.py`, and the full table is in the README.

**In simple words:** 429 means "the line is full, try again in a second". 503 means "we're closed" (or the building is packed to the doors). 504 means "you were in line, but you waited too long, so we gave up on your order".

### Limits at the edge (413 and 400)

Every input is capped before it can cost real work:
- Uploads (the whole multipart body) are capped at 5 MiB (`MAX_UPLOAD_BYTES`), JSON bodies for text models at 64 KiB (`MAX_TEXT_BODY_BYTES`), and the text itself at 2,000 characters (`MAX_TEXT_CHARS`). Over the limit is **413 Payload Too Large**.
- `read_body` checks the `Content-Length` header first, but also counts the bytes as they stream in, because Content-Length can lie or be missing (chunked uploads). The multipart form is then parsed from those already-capped bytes, not from the raw stream, and the form is closed afterwards because uploads over 1 MiB spool to temp files.
- A small compressed image can decode into a huge bitmap (a decompression bomb). `app/models/resnet.py` sets `Image.MAX_IMAGE_PIXELS = 25_000_000`. Pillow checks the size when the image is opened, before decoding: from 25 to 50 MP it only emits a `DecompressionBombWarning` and the image is still processed; above twice the limit (50 MP, about 150 MB of RGB) it raises `DecompressionBombError`, which `preprocess` turns into `ValueError` → **400**. So the real hard limit is 50 MP, not 25.
- `json.loads` raises `RecursionError` (not `ValueError`) on deeply nested arrays like 30,000 `[` characters, which fit inside 64 KiB. That used to be a 500; it is now caught and returned as **400**.
- Uvicorn runs with `--limit-concurrency 512`: once 512 connections are open (idle keep-alive connections count too) or 512 requests are running, it answers 503 before our code runs. It is far above the 100 users the closed-loop benchmarks use, so there it is only a safety net against abuse. But each Locust user keeps its own connection open, so an open-loop run with more than about 500 users (the 1,400-user DistilBERT overload run below) would hit it and get 503s; that run used `--limit-concurrency 4096` (see "Benchmark traps" below).

**In simple words:** The doorman checks bags before anyone gets in. Bags over a size are refused. He doesn't just trust the label on the bag; he weighs what's actually inside. A tiny zipped photo that would explode into something gigantic is refused (a big-but-reasonable one only gets a warning; past 50 megapixels it's refused). A message that is just brackets inside brackets inside brackets is refused instead of crashing the server. And if 512 people are already inside, even ones just sitting at a table doing nothing, the door stays shut, which is why my 1,400-customer flood test needs a bigger door number.

### Per-request queue timeout with timers, not `asyncio.wait_for`

In `Batcher.submit`, each request gets a timer: `loop.call_later(queue_timeout, _expire, fut)`. If it fires, `_expire` sets `QueueTimeout` on the future (→ 504). When the batcher dispatches a batch, it cancels each entry's timer (`e[3].cancel()`), so a dispatched request can no longer time out. The obvious alternative, `asyncio.wait_for(fut, timeout)`, would be wrong: it cancels the future whenever the time runs out, including after the batch has already started, so the model would do the work and the result would be thrown away. Rule: **once dispatched, always finishes**. Timed-out entries still in the queue are skipped when a batch is formed (`fut.done()` is already true), so the model never computes them.

**In simple words:** Each person in line gets a two-second egg timer. If it rings while they're still in line, they're sent home. The moment they step onto the bus, their timer is switched off, so nobody gets thrown off a moving bus. The lazy version would have kicked people off mid-ride, after the fuel was already spent.

### The bug a review found: dead entries holding batch slots

While the collected batch waited for the running batch to finish, some of its entries could time out. They still counted toward `max_batch_size`, so the top-up step thought the batch was fuller than it was and left live requests in the queue; those could then time out (504) behind dead ones. The fix (commit `b0ede2f`) drops finished entries right after the wait and before topping up, and the top-up also skips dead entries. It mattered exactly under overload, which is the only time requests time out, and when every batch slot counts. Covered by `test_requests_that_expire_while_waiting_do_not_take_batch_slots`.

**In simple words:** Some people at the bus door had already gone home, but their seats were still counted as taken. So the driver left real passengers waiting in line, and some of them ran out of time too. Now the driver first checks who is actually still there, then fills the empty seats.

### Redis result cache (`app/cache.py`)

An optional cache (`FERRY_CACHE=1`, both modes) stores each prediction in Redis.
- **Key:** `"ferry:" + sha256(...)` over three parts: model name, `model.version`, and the raw input bytes (text is `json.dumps`-ed, so the string `"4"` and the number `4` differ). Each part is length-prefixed, so two fields cannot run together and collide (for example "ab"+"c" vs "a"+"bc").
- **Why the version is in the key:** new weights can give a different answer for the same input. `ResNet50.version` is the weights name (for example `IMAGENET1K_V2`), `DistilBert.version` is its model ID. Changing the model changes every key, so stale answers are never served.
- **Checked before preprocessing**, on the raw input, so a hit skips decoding, the queue and the model. A hit returns `"cached": true` and `batch_size: 0` (no model call ran).
- **TTL** `FERRY_CACHE_TTL_S` (default 3600 s), so entries expire on their own.
- **Errors are never cached:** `cache.set` only runs after a successful inference.
- **Fail-open:** any Redis error is logged and treated as a miss; a stored value that isn't valid JSON is also a miss (commit `a341031`), not a 500. The client uses 0.5 s socket and connect timeouts and no retries, so a Redis outage costs about half a second per cache call instead of hanging the request. A miss makes two calls (`get`, then `set` after inference), so during an outage a request can lose about 1 s in total. (If Redis is simply not running, the connection is refused at once and almost no time is lost; the 0.5 s case is a Redis that is unreachable or hung.)
- **No request coalescing:** two identical requests arriving at the same time both miss and both run the model; only later ones hit.
- **A hit never touches the queue**, so it cannot get 429 or 504.
- **OFF in experiments:** the load tests reuse 50 images and 200 sentences, so with the cache on almost every request would be a hit and the numbers would measure Redis, not the model.

**In simple words:** The kitchen keeps a notebook: "this exact photo, this exact model version, answer was cat". If the same order comes in, the answer is read from the notebook and nobody cooks. The model version is written next to each answer so that when the recipe changes, old answers aren't reused. If the notebook is lost (Redis down), the kitchen simply cooks as normal; at worst it wastes about a second per order looking for the notebook (half a second to read it, half a second to write the answer down). I keep the notebook switched off during speed tests, because my fake customers repeat the same few orders and the notebook would make the kitchen look impossibly fast.

### The naive endpoint is now `async`, but behaves the same

Phase 1's naive route was a plain `def` handler, which FastAPI runs in Starlette's thread pool. Phase 3 has one `async def predict` for both modes, because the cache client is async. The naive path now calls `run_in_threadpool(infer_naive_sync, ...)`, which is the same thread pool a plain `def` endpoint used. So requests still run in parallel, each with its own `predict([item])`, and the Phase 1 baseline is unchanged.

**In simple words:** The receptionist now has to check the notebook first, which needs the "async" style. But the cooking is still handed to the same 40 kitchen helpers as before, so the baseline kitchen works exactly like it did.

### Graceful shutdown

On Ctrl+C or SIGTERM, Uvicorn stops accepting new connections and waits up to `--timeout-graceful-shutdown` seconds (30 in the README) for open requests to finish. The batcher is still running during this time, so queued requests are served normally. Then the lifespan shutdown runs `Batcher.stop()` for each model: a batch already executing finishes and returns 200; anything still queued or collected gets `BatcherStopped` → 503. The Redis client is closed last.

Two honest caveats. First, with the 2 s queue timeout every queued request ends (200 or 504) within a few seconds, far inside the 30 s drain, so under real Uvicorn the queue is normally empty by the time `Batcher.stop()` runs; the 503 is a safety net, and the test reaches it by driving the lifespan by hand. Second, if the 30 s run out, Uvicorn cancels the still-open request tasks before the lifespan shutdown, so those clients see a dropped connection, not a 503. A second Ctrl+C forces exit and skips the lifespan shutdown altogether.

**In simple words:** At closing time the door is locked, but everyone already inside still gets served for up to 30 seconds. After that, food already in the oven is still finished and served, and anyone still in line is told "sorry, we're closed". In practice the line is empty long before 30 seconds, because nobody is allowed to wait more than two seconds anyway.

### Open-loop Locust users for overload (`loadtest/locustfile.py`)

`ResnetOpenUser` and `DistilbertOpenUser` use `wait_time = constant_throughput(0.2)`: each user sends one request every 5 s regardless of how long the reply takes, so the arrival rate is users / 5 (1,000 users ≈ 200 req/s). This stays open loop only while responses take under 5 s; if one takes longer, that user sends its next request at once and briefly acts like a closed-loop user. In batched mode the 2 s queue timeout keeps responses well under 5 s (2 s of waiting plus one batch run), but that is not a hard guarantee: decoding before the queue is not timed, and naive mode has no timeout at all. Each Locust user also holds one open connection, so 1,000 users need Uvicorn's `--limit-concurrency` raised above 1,000, or the run measures Uvicorn's 503s instead of the queue. A closed loop cannot overload a server: each user waits for its reply, so a slower server automatically gets fewer requests. 429 is the expected overload answer, so it is marked as success and reported under its own name `"<path> [429]"`. Everything else non-2xx (5xx, other 4xx) and connection errors count as Locust failures.

**In simple words:** The new fake customers arrive on a schedule, like a train timetable, whether or not the kitchen is keeping up. That is the only way to actually flood the kitchen. (If an answer takes longer than the timetable gap, that customer just comes straight back, so the schedule only holds while answers are reasonably fast.) Being told "line is full, come back" is counted as the system working correctly, not as a failure.

### Why `run_baseline.py` overrides the new limits

`scripts/run_baseline.py` sets `FERRY_MAX_QUEUE_SIZE=100000` and `FERRY_QUEUE_TIMEOUT_MS=600000` for its servers. Phase 1 and 2 numbers were measured with an unbounded queue; with the Phase 3 defaults, a rerun at 100 users would turn some requests into 429s and 504s and the old and new numbers could no longer be compared. It also passes `--limit-concurrency 512`, far above its users, as a safety net only. One catch: it copies the shell's environment, so a `FERRY_MAX_QUEUE_SIZE_<MODEL>` left set in the shell (for example `_RESNET50=24` from an overload run) still wins over the 100,000 for that model. Unset it before running baselines.

**In simple words:** When I rerun the old speed tests, I switch the new "line is full" and "waited too long" rules off, so I'm still comparing like with like.

### How Phase 3 is tested

- **Batcher** (`tests/test_batcher.py`): full queue rejects immediately; a queued request times out while a dispatched one finishes; expired entries don't take batch slots.
- **API** (`tests/test_api.py`): 429 with `Retry-After`, 504, 413 for uploads and text, the body limit enforced without Content-Length, deeply nested JSON is 400.
- **Shutdown**: `test_shutdown_finishes_inflight_and_fails_queued` drives the app with `httpx.AsyncClient(transport=httpx.ASGITransport(app))` and enters `app.router.lifespan_context(app)` by hand, because `TestClient` tears down its event loop on exit and would kill the open requests. It checks the in-flight request gets 200 and the queued one 503.
- **Cache** (`tests/test_cache.py`): `fakeredis` replaces Redis in memory (monkeypatching `app.cache.from_url`), covering hits in both modes, errors not cached, Redis outage never failing a request, key contents, and a corrupt stored value being a miss.
- **Models** (`tests/test_models.py`): the explicit pixel limit and that a decompression bomb is refused.

**In simple words:** For each new rule there is a small test that sets up the exact bad situation (full line, slow line, giant upload, closing time, notebook missing) and checks the server answers the right way. A fake Redis in memory means no real Redis is needed to test.

### Shed load before doing work

Looking at the code path behind the first overload run, rejecting still cost work: `infer_batched` decoded the image or tokenized the text first and only then tried `submit`, so every 429 (about 12,000 per DistilBERT run at 280 req/s) had paid for preprocessing that was thrown away. This was reasoned from the code, not profiled. Commit `7a253af` added `Batcher.full()`, and `infer_batched` now checks it before preprocessing: if this model's queue is full, it answers 429 at once. `full()` is only a cheap early check, not the real one. Preprocessing runs in a thread (`asyncio.to_thread`) and the event loop serves other requests meanwhile, so the queue can fill between the check and `submit`. That race is why `submit`'s `put_nowait` stays the authoritative check, and a `QueueFull` there still becomes 429.

**In simple words:** Before, the doorman took each customer's coat, read their whole order, and only then said "sorry, the line is full". Now he looks at the line first and turns people away before doing anything for them. But while he is taking one customer's coat, the line can fill up, so the final check at the line itself still stays: a quick glance first, the real check last.

### Sizing the queue from throughput and timeout

A queue bound is really a time bound. A request admitted at the back waits for the batch that is running, the batch being collected (up to `max_batch_size` each, taken out of the queue already) and every request queued ahead of it. For overload to be answered with 429 rather than 504, all of that must finish within the queue timeout: `queue size + 2 x batch size <= throughput (req/s) x timeout (s)`. The "2 x batch" is the running batch plus the one being collected. The rule is slightly conservative: the timer stops when the request's own batch is dispatched, so its own batch (counted inside the queue size) only has to start, not finish. For ResNet-50 on my laptop, about 20 req/s under overload, a 2 s timeout and batch 8: 20 x 2 - 16 = 24. The shared default of 64 is about 3 s of ResNet work, so requests at the back timed out (about 23% 504s). `FERRY_MAX_QUEUE_SIZE_<MODEL>` sets a per-model bound (for example `FERRY_MAX_QUEUE_SIZE_RESNET50=24`), and `/health` reports the bound each model uses under `max_queue_sizes`, so the benchmark runner records what was actually used (`38fd604`). DistilBERT has room at 64: even at its overload rate of about 84 req/s, 84 x 2 - 16 = 152. The default stays 64 because throughput depends on the machine.

**In simple words:** The line should only be as long as the bus can clear before the two-second timer rings. If the bus carries about 20 people a second and nobody may wait more than 2 seconds, that is 40 people, minus the 8 on the bus and the 8 at the door, so the line should hold 24. With a line of 64, the people at the back always ran out of time. A slow bus needs a short line; a fast bus can have a long one.

### Benchmark traps found: `--limit-concurrency` and keep-alive

Two server settings had to change before the overload test measured the queue rather than Uvicorn:
- `--limit-concurrency` counts open connections, not only running requests, and each Locust user keeps one connection open. A 25 s DistilBERT probe at 1,400 users with the old 512 got 4,402 Uvicorn 503s out of 7,000 requests. The overload runs used `--limit-concurrency 4096`.
- Uvicorn's default keep-alive timeout is 5 s, the same as each open-loop user's send period. The server closed idle connections just as clients reused them: a 30 s probe got 117 connection resets/aborts out of 8,383 requests, in bursts. With `--timeout-keep-alive 30` there were none, and the README server command now uses it (`9772cb0`). Real clients would see this less, but any client reusing a connection idle for about 5 s can hit it.

The lesson: before trusting an overload number, check which layer produced each error. A run full of 503s or resets measures the web server's settings, not my batcher.

**In simple words:** My first flood tests were partly measuring the building, not the kitchen. The door counted people sitting quietly at tables, so it shut on customers who were never even ordering. And the waiter cleared a table after exactly 5 seconds of nobody ordering, which was exactly when each customer was about to order again, so some orders were dropped mid-sentence. I raised the door number and made the waiter wait 30 seconds, and then the test measured the kitchen.

### Results: overload at 2x (Experiment 4)

Setup: batched server (batch 8, wait 5 ms, 10 torch threads), open loop at about 2x the batched max throughput: about 280 req/s for DistilBERT (1,400 users) and about 45 req/s for ResNet-50 (225 users). Limits on means the real defaults (queue 64, timeout 2 s), except the ResNet re-run with queue 24; limits off means queue 100,000 and timeout 600 s. A fresh server per run, 30 s warm-up, 60 s measured, `scripts/run_overload.py`. Full tables in `results/README.md`.

| run | 200/s | 429 | 504 | p50 / p99 of 200s (s) |
|---|---|---|---|---|
| ResNet, queue 64, first run (2 runs) | 20.8, 19.4 | 794, 838 | 597, 638 (about 23%) | 1.9 / 2.5-2.6 |
| ResNet, queue 24, re-run (2 runs) | 22.0, 19.9 | 1,359, 1,485 | 0, 0 | 1.4-1.7 / 2.1-2.3 |
| DistilBERT, queue 64, first run (2 runs) | 67.6, 83.5 | 12,687, 11,792 | 0, 0 | 0.54-0.79 / 1.0-1.9 |
| DistilBERT, queue 64, re-run with shed-before-preprocess (2 runs) | 83.4, 86.3 | 11,794, 11,620 | 0, 0 | 0.47-0.50 / 0.89-0.95 |
| limits off: DistilBERT / ResNet | 97.6 / 16.3 | 0 | 0 | 12.0 / 17.0 and 12.0 / 15.0 |

What it shows:
- The server never crashed: no 5xx, no connection errors, `/health` ok after every run.
- First run: DistilBERT met the Phase 3 goal (every answer 200 or 429). ResNet did not: about 23% got 504, because a full queue of 64 takes about 3 s to drain at about 20 req/s, longer than the 2 s timeout. That led to the sizing rule above.
- Re-run with `FERRY_MAX_QUEUE_SIZE_RESNET50=24`: 0 of 5,352 ResNet requests got 504, the 200 rate did not drop, and p50 fell. p99 of the 200s is 2.1-2.3 s, above the 2 s timeout. That is not a contradiction: the timer covers only the wait in the queue, while the 200's latency also includes preprocessing and the request's own batch run (about 0.4 s for 8 images at 20 req/s). How much margin the queue wait has was not measured; 24 held in these two runs only.
- DistilBERT after shed-before-preprocess: 83.4 and 86.3 req/s vs 67.6 and 83.5 before. The new runs agree more closely, but the old repeat already reached 83.5, so with two runs each this is **not a clear improvement**. It is still far below the closed-loop max of about 140 req/s.
- Limits off: nothing was rejected, but every request waited 12-17 s. Once replies take longer than the 5 s send period, each user sends again as soon as it gets an answer, so the test turns into a closed loop and 2x load was never reached (98 and 16.5 req/s arrived). These rows show what an unbounded queue costs in latency, not behavior at 2x.

**Correction (2026-12-20):** the load in these runs was not steady. Locust sent it as one burst per second, which is why limits-on served far below the closed-loop max; see Part 8, "The load generator was lying". The no-crash result stands; the limits-on 200 rates above understate a steady 2x load. The fix took two steps (commits 3c602af and 826f26b); the final run with spread-out arrivals is in Part 8, "Experiment 4: backpressure at 2x, with spread-out arrivals", where limits on served as much as limits off.

The cache was measured separately against a real Redis; see the next section.

**In simple words:** I flooded the restaurant with twice as many customers as it can serve. It never fell over. The text kitchen turned the extra people away politely. The photo kitchen let too many people into a long line, and about a quarter of them waited too long and were sent home with nothing; after I shortened that line to 24, nobody was sent home after waiting in either of my two test runs; the extra people were turned away at the door instead. Checking the line before taking anyone's coat didn't clearly speed up the text kitchen; two runs each are not enough to claim it. And with no line limit at all, everybody got served, but 12 to 17 seconds late, which is the whole reason the limits exist.

### Results: the cache against a real Redis

Setup: batched server, Redis 7 in Docker (bound to 127.0.0.1), 10 closed-loop users, a fresh server and an empty Redis per run, 3 runs each with the cache off and on, medians reported. The workload (`CacheUser` in `loadtest/locustfile.py`) repeats an earlier input 25% of the time and otherwise sends a new unique one (a tag on the sentence, a few random bytes after the JPEG end marker), so the hit ratio comes from the repeat rate, not from the small test set. 25% is an assumed rate, not a measured one. Runner `scripts/run_cache.py`; full table in `results/README.md`.

| model | cache | req/s | hit ratio | p50 / p95 all (ms) | hit p50 (ms) | miss p50 (ms) |
|---|---|---|---|---|---|---|
| DistilBERT | off / on | 96.1 / 116.5 (1.21x) | 24.4% | 100 / 130 vs 110 / 130 | 5 | 100 vs 110 |
| ResNet-50 | off / on | 20.4 / 24.3 (1.19x) | 23.8% | 480 / 590 vs 510 / 620 | 10 | 480 vs 520 |

What it shows:
- The hit ratio matched the repeat rate, and a hit takes 5-10 ms against 100-500 ms for a model call.
- Throughput rose about 20% (the ceiling for 24% hits, if hits cost nothing and misses ran as fast as before, is 1 / 0.76 = 1.32x). It fell short because the server answered about 8-9% fewer misses per second with the cache on (DistilBERT 96 -> 88, ResNet 20.4 -> 18.5), so misses also took longer (+10 and +40 ms at p50). Likely causes, not separated: two Redis calls per miss through Docker's port forwarding, and Docker using about 42% of a core (9% with the cache off) on cores not pinned away from the server.
- The median and p95 over all requests did not improve: at 24% hits the median request is still a miss. A cache with a low hit ratio speeds up repeats and total throughput, not new inputs.
- One run is unexplained: the first ResNet cache-on run gave no gain (20.9 req/s, 20.9% hits, miss p95 860 ms); the median includes it.
- One Redis timeout in about 25,000 measured cache-on requests plus warm-ups (it fell in a warm-up), served as a miss.
- A bug only a real Redis could show: the default URL was `redis://localhost:6379/0`. On Windows, `localhost` tried IPv6 first and took about 2 s to fall back, past the 0.5 s timeout, so every call failed open: 0 hits, about 1.1 s per request, and no error except a log warning. The default is now `127.0.0.1`, and the server now logs an error at startup if it cannot reach Redis. Fail-open hid the problem; the hit ratio exposed it.

**In simple words:** I let a quarter of the customers order exactly what someone ordered before. The notebook answered those in 5 to 10 thousandths of a second instead of cooking for a tenth to half a second, and the kitchen served about 20% more people in total, a bit less than it could have, probably because checking the notebook slowed the cooks down a little for everyone else. But a typical customer did not get served faster, because three out of four still had something new that had to be cooked, and their food now took slightly longer. The first try found nothing in the notebook at all: the kitchen was looking for it at the wrong address, gave up after half a second, and quietly cooked everything. The fix was writing the exact address down.

---

## Part 6 · Phase 4 (chunk A): ONNX Runtime and INT8

Phase 4 asks whether a faster inference engine and 8-bit weights make the same server faster, and what they cost in accuracy. Code: `app/models/onnx_backend.py`, `scripts/export_onnx.py`, `scripts/check_accuracy.py`, `scripts/run_onnx.py`. Live model swap (the model registry) is the second half of Phase 4: see Part 6b below.

**In simple words:** Same restaurant, same waiters, same line rules. I only changed the kitchen: first a faster stove (ONNX Runtime), then smaller, rougher ingredients (INT8). Then I checked whether the food still tastes right and whether it comes out faster.

### ONNX and ONNX Runtime

ONNX is a file format for a trained network: the graph of operations plus the weights, independent of the framework that trained it. ONNX Runtime (ORT) is an inference engine that loads that file, rewrites the graph (constant folding, fusing Conv+BatchNorm+ReLU or the attention block's MatMuls into bigger kernels) and runs it with its own CPU kernels. PyTorch eager mode runs one Python-dispatched operator at a time; ORT sees the whole graph up front, so it can fuse and plan memory. The usual result on CPU is the same outputs, sometimes faster.

**In simple words:** PyTorch follows the recipe one line at a time, reading each step as it goes. ONNX is the recipe written down in full; ONNX Runtime reads the whole thing first, notices which steps can be done together, and then cooks.

### Exporting: one exporter for both models (`scripts/export_onnx.py`)

Both models are exported with `torch.onnx.export(..., dynamo=True)`, the default and maintained exporter in the installed PyTorch (2.15). It traces the model with `torch.export` and needs `dynamic_shapes` to keep a dimension variable: batch for both models (the batcher sends 1 to 8 items), and sequence length for DistilBERT (dynamic padding means every batch has a different length). The example input uses batch 2, because an exporter that sees batch 1 may treat it as a constant. Files are saved as one `.onnx` each (`external_data=False`; both are far below protobuf's 2 GB limit) under `models/<name>/onnx-<precision>/model.onnx`, which `.gitignore` already excludes.

The plan said to use Hugging Face Optimum for DistilBERT. It does not work here: every `optimum-onnx` release pins `transformers < 4.58`, and the older `optimum` that does install fails to import with transformers 5.x. Downgrading transformers would change the model stack Phases 1-3 were measured on, so both models use the same PyTorch exporter instead. A side benefit: one export path to understand and test.

**In simple words:** To get the recipe written down, I used PyTorch's own tool for both models. The plan said to use a Hugging Face tool for the text model, but it only works with older library versions than mine. I marked "how many orders" and, for text, "how long the sentence is" as blanks to fill in later, so the written recipe works for any batch.

### One backend switch, same Model interface (`FERRY_BACKEND`)

`ResNet50Onnx` and `DistilBertOnnx` subclass the PyTorch models and override only `load()` and `predict()`. Preprocessing (decode, resize, tokenize) and postprocessing (softmax, top-5, labels) are inherited, so the batcher, the API and the tests don't change, and an accuracy difference can only come from the model run itself. `FERRY_BACKEND=torch|onnx|onnx-int8` picks the classes at startup; PyTorch stays the default. Each backend has its own `version` string, because the cache key includes the version and an INT8 answer must not be served for a PyTorch request.

**In simple words:** I swapped the stove but kept the same people taking orders and plating the food. If the food changes, it can only be the stove.

### Threads in ONNX Runtime

ORT keeps its own thread pool, separate from PyTorch's. `intra_op_num_threads` is set from the same `FERRY_TORCH_THREADS` setting (10 in the benchmark, one per server core), and `inter_op_num_threads = 1` (run graph nodes one after another; the batcher already runs one batch at a time per model). The count is set explicitly for two reasons: ORT's default is one thread per physical core, which is not what the benchmark pins, and with the default ORT may pin its threads to cores itself, which could ignore the core split between server and Locust. Each ORT session has its own pool, so the two loaded models have two pools of 10; only one model is under load in each benchmark run. `/health` reports the count ORT actually got as `ort_threads` (null on the PyTorch backend).

**In simple words:** The new stove brings its own cooks. I told it exactly how many (10, one per burner I gave the server) so it doesn't hire extra cooks who'd fight for the same burners, or wander over to the load tester's burners.

### INT8 quantization: dynamic vs static

Quantization stores weights (and, for static, activations) as 8-bit integers with a scale and zero point per tensor or per channel, instead of 32-bit floats: four times smaller, and integer matrix multiplies are faster on CPUs with VNNI instructions (this i5-13450HX has AVX-VNNI).
- **Dynamic (DistilBERT):** weights are converted to INT8 once; the range of each activation is measured at run time, per batch. No calibration data needed. It suits Transformers, whose activations vary a lot between inputs, and their time is mostly in MatMuls.
- **Static (ResNet-50):** activation ranges are measured once, ahead of time, by running calibration images through the model (MinMax over 100 Imagenette training images, 10 per class, never used in the accuracy check), and stored in the model. Saves the run-time range computation; suits CNNs. Format: QDQ (QuantizeLinear/DequantizeLinear pairs that ORT fuses into integer kernels), unsigned 8-bit activations, signed 8-bit per-channel weights, which is ORT's recommended setup for x86.

Both go through ORT's `quant_pre_process` first (shape inference and graph cleanup). Its symbolic-shape pass fails on the exported DistilBERT graph ("Incomplete symbolic shape inference"), so that pass is skipped for DistilBERT only. A second trap: a save inside the quantization tools dropped a 260 MB `<uuid>.data` file into the current directory (the repo root), so quantization now runs inside a temporary directory.

**In simple words:** INT8 is like rounding every ingredient to the nearest whole gram instead of weighing to the milligram: lighter to carry, quicker to measure, a little less precise. For the text model, I round the ingredients once and measure the sauce fresh each time (dynamic). For the image model, I taste 100 sample dishes first to learn the usual range of every sauce, then fix the measuring cups in advance (static).

### How the accuracy check works (`scripts/check_accuracy.py`)

Labelled data, downloaded by `scripts/fetch_eval_data.py` into `data/` (gitignored): Imagenette validation (3,925 images from 10 ImageNet classes; ImageNet-val itself is gated) and SST-2 validation (872 sentences). Every backend runs the server's own `preprocess` and `predict`, at batch 1 and at batch 8 (the server's largest batch). Reported per backend and batch size: top-1 accuracy (for ResNet over all 1,000 classes, so confusing a tench with any other fish counts as wrong), how often its top-1 agrees with PyTorch's at the same batch size (as a rate and as a count), the largest logit difference from PyTorch, and how many answers changed compared with the same backend at batch 1. Agreement is the more sensitive number: two backends can have the same accuracy while getting different images right. The first run used batches of 32, which the server never forms; the final numbers, at batch 1 and 8, are in "Results" below.

**In simple words:** I gave each kitchen the same 3,925 photos and 872 sentences with known answers, and counted correct answers. I also counted how often each one gave the same answer as the original kitchen, which shows changes even when the total score happens to stay the same.

### Dynamic INT8 depends on batch-mates

ORT's dynamic quantization (`DynamicQuantizeLinear`) computes one activation scale and zero point for the whole input tensor of each MatMul, and that tensor holds every sentence in the batch, padding included. So a sentence's INT8 logits depend on which other sentences share its batch, and in rare borderline cases its label can flip. Static INT8 (ResNet) uses fixed scales from calibration, so it does not have this effect. That is why accuracy is now reported at batch 1 (no batch-mates) and batch 8, with a column counting answers that changed between the two.

**In simple words:** For the text model, the measuring cup is resized for each tray of orders, based on the biggest item on the tray. The same sentence can be measured a bit differently depending on what else is on its tray, so I now check it alone and on a full tray of 8.

### ResNet INT8 "beating" fp32 is noise

In the first run, ResNet-50 INT8 scored 0.8744 against 0.8718 for fp32. That is about 10 images out of 3,925, while roughly 120 answers differed between the two, so it is noise, not a gain. Also, the 100 calibration images and the test images come from the same 10 Imagenette classes, which flatters static INT8: the loss on general 1,000-class traffic may be larger than this check shows.

**In simple words:** The rounded kitchen got 10 more dishes right out of almost 4,000, but it also gave a different answer on about 120 of them. That is a coin toss, not an improvement. And I tuned its measuring cups on the same 10 kinds of dish I tested on, so on the full menu it could do worse.

**Checked later (Dec 20, 2026):** on ImageNet-V2, 10,000 images from all 1,000 classes that the calibration never saw, INT8 scored 69.53% top-1 against 69.89% for fp32 (-0.36 points; top-5 -0.08), and changed the top-1 answer on 718 images. So the worry was right in direction and small in size: the 10-class check hid a loss of about a third of a point.

**In simple words:** I then tested the rounded kitchen on the full menu. It got 36 fewer dishes right out of 10,000. A small cost, but a real one, and the small test could not have shown it.

### A manifest per export (`manifest.json`)

Each exported file sits in `models/<name>/<version>/` (`onnx-fp32`, `onnx-int8`) next to a `manifest.json` with the source weights it came from (the PyTorch model's `version`: the torchvision weights name or the Hugging Face model id), the precision and the opset. On load, the backend refuses an export whose source differs from the weights the code loads now ("stale export"), before opening a session, and builds its `version` string from the source and the folder name. Without this, an update to torchvision's `DEFAULT` weights or to `MODEL_ID` would leave an old `.onnx` quietly serving answers from other weights under a new name. The folder layout and manifest are also what the model registry (Phase 4 chunk B, `POST /admin/models/{name}/activate/{version}`) will read.

**In simple words:** Every written-down recipe now carries a label saying which original recipe it was copied from. If the original changes, the kitchen refuses the old copy instead of cooking from it, and the label is how the menu board will later know which versions exist.

### Thread spin-waiting: 100% CPU is not 100% useful work

When a thread pool finishes a batch, its threads do not sleep right away: by default they spin (busy-loop on the CPU) for a while, so the next batch can start a few microseconds sooner. ONNX Runtime controls this with the session option `session.intra_op.allow_spinning` (default on), PyTorch's OpenMP pool with the environment variable `OMP_WAIT_POLICY` (`PASSIVE` = sleep when idle), which the OpenMP runtime reads once when torch loads it, so it must be set before the first `import torch`. In the batched server the inference threads share the same 10 cores with the threads that decode uploaded images (`asyncio.to_thread`). Spinning inference threads kept all 10 cores busy between batches, so the decode threads waited for a core, batches arrived late and small, and the server showed 100% CPU while doing little. Diagnostic runs (not the final benchmark table, which comes later; ResNet-50, batched, server on 10 cores, 50 Locust users, 60 s, 3-4 runs each): ONNX Runtime INT8 went from ~13.5 req/s with p50 3.4 s (and one run at 33.9 req/s, so unstable) to 100-110 req/s with p50 ~470 ms and stable runs once spinning was off; PyTorch went from 17-22 to 26-28 req/s with `OMP_WAIT_POLICY=PASSIVE`. Both are now off by default: `app/models/onnx_backend.py` sets `allow_spinning=0`, and `app/__init__.py` sets `OMP_WAIT_POLICY=PASSIVE` with `setdefault`, so an explicit value in the environment still wins; `/health` reports it as `omp_wait_policy`. The Phase 2 batched PyTorch numbers in `results/README.md` were measured with spinning on, so they understate batched PyTorch. The same runs showed that background Windows processes (Defender, WMI providers) used about one core during a run, so `scripts/run_onnx.py` now records that as `other_cpu_cores` and warns above 1.0. The lesson: 100% CPU is not 100% useful work; check throughput, not utilisation.

**In simple words:** Between orders, the cooks paced in place next to the burners instead of stepping aside, so the prep cooks who unwrap the ingredients could not get to a burner. The kitchen looked flat out but served few dishes. Telling the cooks to step aside when idle made the same kitchen serve several times more.

### The machine went to sleep mid-benchmark

One unattended `run_onnx.py` run reported 12 req/s with a 340 ms median at 50 closed-loop users. Those two numbers cannot both be true: 50 users each waiting ~0.34 s per request would make about 140 req/s. Locust's per-second stats history (`*_stats_history.csv`) had no rows from t=35 s to t=425 s, and one request took 390 s. The Windows System log showed Kernel-Power 506 ("entering Modern Standby") and 507 ("exiting") at exactly those times: the laptop's power plan sleeps after 10 minutes without user input, even on AC, and that froze the whole machine, server and Locust included. An earlier "stalled" benchmark was most likely the same. The fix: `preflight()` now calls `keep_awake()`, which asks Windows (`SetThreadExecutionState`) not to sleep while the script runs, with no admin rights and no permanent settings change; and `max_gap_s` reads the largest gap in the stats history, so a run with a gap over 3 s is discarded and repeated (`run_onnx.py`) or fails (`run_swap.py`). The lesson: a number that contradicts another number from the same run is a measurement bug, not a result.

**In simple words:** The stopwatch said the kitchen served very few dishes, yet each dish was quick. That cannot both be true, and it turned out the whole building had dozed off for six minutes in the middle of the timing. Now the building is told to stay awake, and any timing with a hole in it is thrown away and done again.

### Results: PyTorch vs ONNX vs INT8 (Experiment 3)

Setup: 50 closed-loop users, server on cores 0-9, Locust on 10-11, 30 s warm-up, 60 s measured, cache off, a fresh server per run, 3 runs per point with the backend order rotated, spin-waiting off everywhere, on AC. Batched = batch 8, wait 5 ms, 10 threads; naive = unbatched, each request its own call on 1 thread, many in parallel (see "What 'naive' means here"). Medians of 3; full table with min-max and the accuracy table in `results/README.md`. One ResNet INT8 run was invalid (the laptop slept, see above) and was replaced by a re-run.

| model | backend | batched req/s (p95 ms) | naive req/s (p95 ms) | top-1 accuracy (batch 1 / 8) |
|---|---|---|---|---|
| ResNet-50 | PyTorch | 27.9 (2,000) | 29.9 (2,200) | 87.18% / 87.18% |
| ResNet-50 | ONNX fp32 | 51.0 (1,100) | 55.8 (1,300) | 87.18% / 87.18% |
| ResNet-50 | ONNX static INT8 | 141.7 (400) | 162.8 (480) | 87.44% / 87.44% |
| DistilBERT | PyTorch | 142.7 (420) | 118.2 (500) | 91.06% / 91.06% |
| DistilBERT | ONNX fp32 | 152.8 (400) | 181.4 (490) | 91.06% / 91.06% |
| DistilBERT | ONNX dynamic INT8 | 272.3 (240) | 621.9 (98) | 90.25% / 90.14% |

What it shows:
- ONNX Runtime fp32 gave exactly PyTorch's answers on both test sets and was faster: about 1.8-1.9x for ResNet-50, about 1.1-1.5x for DistilBERT (same mode).
- Static INT8 made ResNet-50 about 5x faster than PyTorch with no measurable accuracy loss: 120 of 3,925 answers differ from PyTorch's and the score moved +0.26 points (about 10 images), which is noise (see "ResNet INT8 'beating' fp32 is noise"). Dynamic INT8 made DistilBERT 1.9x (batched) to 5.3x (naive) faster than PyTorch in the same mode, for about 0.8-0.9 accuracy points, and 17 of 872 sentences changed label between batch 1 and batch 8 (see "Dynamic INT8 depends on batch-mates").
- **Naive beat batched** in every ONNX case and for ResNet-50 on PyTorch. Only DistilBERT on PyTorch gained from batching (1.21x). The faster the model, the bigger the gap: DistilBERT INT8 naive 621.9 vs batched 272.3 req/s. Possible reasons, **not tested**: one call spread over 10 threads scales worse than 10 one-thread calls side by side; a DistilBERT batch pads every sentence to the longest one, so it does work one-at-a-time does not; dynamic INT8 recomputes its scales for each batch over that padded tensor.
- With spinning off, PyTorch batched / naive is 0.93x for ResNet-50 (Phase 2 measured 0.79x with spinning on) and 1.21x for DistilBERT (Phase 2: 1.25x). Part 4's numbers are superseded for this comparison.
- Background processes (mostly a WMI provider, likely polled by a hardware-monitoring app, plus Defender) used 2.3-4.1 cores (median 3.2) in every valid run. That is steady, so the comparisons are fair, but absolute numbers on a clean machine would probably be higher.

**In simple words:** The faster stove (ONNX Runtime) cooked the same dishes, exactly the same, about twice as fast for photos and a bit faster for text. Rounded ingredients (INT8) were the big win: the photo kitchen served about five times as many customers as the original and got the same answers as often. The text kitchen got two to five times faster but made a few more mistakes, and a few of its answers depended on what else was on the tray. And the surprise: with these fast stoves, cooking one order at a time on ten small burners beat grouping eight orders onto one big burner. I have guesses why, but I have not tested them.

---

## Part 6b · Phase 4 (chunk B): model registry and live swap

Change which version of a model serves traffic while the server is under load, without failing a single request. Code: `app/models/registry.py`, the `/admin` routes in `app/main.py`, `app/batcher.py`, `scripts/run_swap.py`. The swap load test result is at the end of this part.

**In simple words:** Changing the stove in the middle of dinner service without any customer noticing.

### A model registry from folders (`app/models/registry.py`)

A model's versions are `torch` (the built-in PyTorch weights, always there) plus every folder `models/<name>/<version>/` that holds a `manifest.json`, which is exactly what the export script writes. `build(name, version)` returns a new, unloaded model object of the right class: `ResNet50`/`DistilBert` for `torch`, `ResNet50Onnx`/`DistilBertOnnx` with the folder name otherwise. Startup uses the same function: `FERRY_BACKEND=onnx` simply means "start on `onnx-fp32`". The registry id (`onnx-int8`) and the model's `version` string (`IMAGENET1K_V2-onnx-int8`, source weights plus folder) are different things: the id picks the folder, the string goes into the cache key and the response.

**In simple words:** The menu board is the shelf of written recipes: if a recipe has its label, it is on the menu. The original cookbook is always on the menu.

### Hot swap between batches, never mid-batch

`POST /admin/models/{name}/activate/{version}` builds the new model and runs its `load()` in a worker thread (`asyncio.to_thread`), so the event loop keeps taking requests and the old model keeps serving while the new weights load. Then, on the event loop and with no `await` in between, it points `app.state.models[name]` and the batcher's `model` at the new object. Nothing stops or drains: requests that arrive afterwards go to the new model, the batch already running finishes on the old one. Mid-batch is ruled out because a batch is one `predict` call plus one `postprocess` call on one object; mixing two objects would postprocess one version's outputs with the other's code (other labels, other output shapes). One swap per model at a time (a second gets 409), and a failed load (missing file, stale export) answers 500 and leaves the old version active.

**In simple words:** The new stove is set up next to the old one while the old one keeps cooking. When it is hot, the next order goes on the new stove. The dish already on the old stove finishes there; nothing is moved between stoves halfway through.

### Read the model reference once per batch

The batcher used to call `self.model.predict(...)` and then `self.model.postprocess(...)`. With swaps, `self.model` can change between those two lines (the swap runs on the event loop while the batch runs in the inference thread), so one batch could mix two versions. Now `_execute` copies `model = self.model` once when it dispatches a batch and passes that object to `predict`, `postprocess` and any one-by-one retries, and returns it with each result. `predict()` uses the returned model for the response's `"version"` and for the cache key: a request that looked up the cache under the old version, then waited in the queue during a swap, is stored under the version that actually ran it. Items in the queue were preprocessed by the old object and run on the new one, which is only correct if every version of a model preprocesses identically. They do (the ONNX classes inherit `preprocess`), and the swap refuses a model class whose `preprocess` differs.

**In simple words:** The cook looks at which stove to use once per tray, not once per step, so a tray is never started on one stove and finished on another. The receipt says which stove cooked it.

### Freeing the old model

Python frees an object when the last reference to it disappears. After a swap, the old model is referenced only by the batch still running on it and by the requests that were holding it; when they finish it is freed (the ORT session or the torch module with it). A test holds a `weakref` to the old model and checks it is dead after a swap and a `gc.collect()`. That test found a real leak: the startup code loaded models in a `for m in ...` loop inside the lifespan function, which stays suspended at its `yield` for the server's whole life, so its local `m` kept the last startup model alive forever. The loop variable is now cleared after loading.

**In simple words:** The old stove is carried out once the last dish on it is served. A test checks it really leaves the kitchen; the first time, it didn't, because the opening-shift checklist still had a finger on it.

### Where the free happens, and why one process

The last reference to the old model usually goes when its last in-flight response finishes, which happens on the event loop thread. So the ORT session's (or torch module's) destructor runs there: a millisecond-scale pause of the loop, not a failure. The swap state (which version is active, the loaded model objects) lives in one process's memory, so the server must run as a single Uvicorn worker: with several workers, a swap call reaches only one of them and the others keep the old version. That matters for the Docker image in Phase 5, which must also take `FERRY_ADMIN_TOKEN` at run time (`docker run -e ...`), never baked into the image, where anyone who can pull it can read it.

**In simple words:** The old stove is carried out by the waiter who serves its last dish, which holds him up for a moment. And there is only one kitchen: with two, a swap would change the stove in just one of them. The key to the stove room is handed over at opening time, never painted on the door.

### Admin auth: a secret token, constant-time compare, off by default

Every `/admin/*` route sits on one `APIRouter` whose dependency checks the token, so a future admin route cannot forget it. The token comes from `FERRY_ADMIN_TOKEN` and must arrive as `Authorization: Bearer <token>`, otherwise 401. The comparison uses `hmac.compare_digest`, which takes the same time however many leading characters match; a plain `==` stops at the first differing character, and over many requests that timing difference can reveal the token one character at a time. Without the variable, admin is disabled and every `/admin/*` route answers 404 (logged once at startup): a forgotten setting then fails closed instead of exposing an unprotected model switch. The token is never logged, and the swap test generates a fresh random one each run.

**In simple words:** Only someone with the key can change the stove. The lock takes the same time to say no to any wrong key, so nobody can guess the key from how long it takes. And if no key was ever cut, the door to the stove room just isn't there.

### Results: five live swaps under load, 0 failed requests

Setup (`scripts/run_swap.py`): batched ResNet-50 server starting on PyTorch, the shipped limits (queue 64, 2 s queue timeout), cache off, 30 closed-loop users for 90 s, server on cores 0-9, Locust on 10-11. First a control run with no swaps, to show the load alone fails nothing; then the same load with a swap every 15 s. 30 users, not 50, because at about 28 req/s 50 users already wait about 1.8 s per request (p95 2.0 s in the Experiment 3 table), at the edge of the 2 s timeout.

| run | swaps | requests | failed | req/s | max gap in Locust history |
|---|---|---|---|---|---|
| control | none | 2,540 | 0 | 28.3 | 2 s |
| swap | fp32 -> INT8 -> PyTorch -> fp32 -> INT8, all HTTP 200, 0.17-0.79 s each | 6,737 | 0 | 75.0 | 1 s |

What it shows: every swap succeeded, each took under a second from the call to the switch (the INT8 load is the fastest, PyTorch the slowest), and no request failed. The swap run's higher req/s is not a swap effect: it spent about two thirds of its time on the faster ONNX versions, while the control stayed on PyTorch. One run of each, at one load level.

**In simple words:** During dinner service, I changed the stove five times, each in under a second, and not one customer out of 6,737 was turned away or left waiting too long.

---

## Part 7 · Phase 5: monitoring, Docker and CI

Make the server observable (Prometheus metrics, a Grafana dashboard), package it so `docker compose up` starts the whole stack, and run lint, tests and an image build on every push. Code: `app/metrics.py`, `/metrics` in `app/main.py`, `Dockerfile`, `docker-compose.yml`, `monitoring/`, `.github/workflows/ci.yml`.

**In simple words:** Putting a dashboard and a gauge panel on the kitchen wall, boxing the whole kitchen so it can be set up anywhere in one go, and hiring an inspector who checks every change before it is accepted.

### Prometheus: pull, not push

The server only keeps counters in memory and serves them as text at `GET /metrics`. A separate Prometheus server scrapes that URL on a schedule (every 5 s here) and stores each value with a timestamp. The app never knows who is watching, needs no database, and a dead app shows up as a failed scrape. Grafana is only the drawing layer: it asks Prometheus questions in PromQL and plots the answers.

**In simple words:** The kitchen keeps a tally board on the wall. A clerk walks by every few seconds and copies it into a notebook; the board never has to call anyone. If the board goes blank, the clerk notices.

### Counter, gauge, histogram

A counter only goes up (`ferry_requests_total`); you never read it raw, you ask for `rate()` or `increase()` over a window, which also survives a restart (a drop to 0 is treated as a reset). A gauge goes up and down and is read as is (`ferry_queue_length`, set at scrape time from `queue.qsize`, so it is never stale). A histogram counts observations into fixed buckets (`le="0.1"` means "took at most 0.1 s") plus a sum and a count (`ferry_request_latency_seconds`, `ferry_batch_size`).

**In simple words:** A counter is the odometer of a car, a gauge is the fuel needle, and a histogram is a set of bins where each finished trip is dropped into the bin for its duration.

### Why percentiles come from buckets, and why averages hide tails

Prometheus cannot store every request time. It stores, for each bucket, a running count of requests that fell at or below its edge, and `histogram_quantile(0.99, sum by (le) (rate(..._bucket[1m])))` finds the bucket where 99% of the recent requests are below and interpolates inside it. Consequences: the answer is only as fine as the bucket edges (`.005 ... 10` s here, so a p99 between 2.5 and 5 s is a guess inside that bucket); you take `rate` first and the quantile after, so the window decides how fast the line reacts (1 m smooths; a window shorter than two scrapes, 10 s here, returns no data); and you cannot average percentiles from different series, only add buckets. The mean (`_sum / _count`) is cheap but hides tails: 98 requests at 50 ms and two at 5 s average about 150 ms, while p99 lands in the 5 s bucket, and users feel the slow ones.

**In simple words:** You cannot keep every trip's stopwatch time, only a tally of "how many trips took under 1 min, under 5 min, under 10 min". From the tally you can say "99 of 100 trips took under 5 min". An average of "about 2 min" would hide the few trips that took an hour.

### Label cardinality: why unknown model names are not labels

Every distinct label combination is its own time series in memory and on disk. `model`, `version` and `status` have a handful of values each, so a few dozen series. If a request for `/predict/anything-a-stranger-types` created a `model="anything-a-stranger-types"` series, a bot could create millions and exhaust Prometheus's memory. So the code counts only names that exist, and 404s for unknown models and 4xx raised while reading the body (before the model is even known to be valid) are not counted at all. The rule: label values must come from a small set the server controls, never from user input.

**In simple words:** If the tally board gets a new column for every name a stranger shouts at the door, the board fills the whole wall. Only columns for dishes actually on the menu.

### Labelling by the served version

`ferry_requests_total` and the latency histogram carry `version`, taken from the model object that actually ran the request (the same value as the response's `"version"`), not from `/health`'s `backend`, which stays at the startup value after a swap. After `POST /admin/models/distilbert/activate/onnx-fp32` a second series with the new `version` appears and the old one stops growing, so the swap is visible as two lines crossing on the dashboard, and per-version latency can be compared on the same traffic.

**In simple words:** Each receipt notes which stove cooked the dish, so on the wall chart you can watch the old stove's line fade and the new stove's line take over.

### One registry per app, for tests

The default prometheus_client registry is global: building the app twice in one process (every test does) would raise "Duplicated timeseries". `make_metrics()` creates a fresh `CollectorRegistry` plus its metrics for each app, and `/metrics` renders that registry only.

**In simple words:** Each test gets its own tally board instead of all tests scribbling on one.

### Docker layers and baking weights before the app code

Each Dockerfile instruction makes a layer, cached while its inputs are unchanged; one changed layer invalidates everything after it. So the order is: base image, `uv sync --frozen --no-dev` (changes when dependencies change), download the model weights, and only then `COPY app`. Editing a Python file then rebuilds just the last tiny layer instead of re-downloading several hundred MB of CPU-only PyTorch wheels and 100s of MB of weights. Weights are baked into the image (not downloaded at start) so a container starts offline and `docker compose up` never re-downloads them.

**In simple words:** Pack the suitcase with the heavy things you never change at the bottom and the things you change daily on top, so changing a shirt does not mean unpacking the whole case.

### HF_HUB_OFFLINE and a non-root user

After the weights are in the image, `HF_HUB_OFFLINE=1` stops the Hugging Face library from trying to reach the network at startup (slow retries and a hard failure on a machine without internet); a missing file is then an immediate error. The container runs as a non-root user: if someone breaks into the app they are not root inside the container, which shrinks what they can do to the mounted files and the kernel's attack surface.

**In simple words:** Once the ingredients are in the pantry, the cook is told not to phone the supplier mid-service. And the cook gets a staff key, not the master key.

### One uvicorn worker

Live-swap state (the active version and the loaded model objects) is in one process's memory. With several workers, an activate call reaches one of them and the others keep serving the old version; the metrics would also be split across processes, and every worker would load its own copy of the models. So the image runs one worker, and the batcher and the inference thread already use all the cores.

**In simple words:** One kitchen, so changing the stove changes it for everyone; two kitchens would each need their own stove changed.

### The Compose network, and secrets from `.env`

Compose puts all services on a private network where they reach each other by service name (`redis://redis:6379`, `api:8000`). Only the lines with `ports:` are published on the host. Redis has none, so the cache is reachable by other containers but not from the laptop's network, where an open Redis with no password is a classic hole. Secrets come from a git-ignored `.env`: `${GRAFANA_ADMIN_PASSWORD:?...}` makes Compose refuse to start without one instead of falling back to `admin/admin`, and `FERRY_ADMIN_TOKEN` is injected into the container at run time, never into the image.

**In simple words:** Redis is a room inside the building with no door to the street; only the kitchen staff can walk in. The safe's combination is on a note in the manager's pocket (`.env`), not engraved on the safe.

### Shutdown timing: stop_grace_period vs the graceful timeout

`docker compose stop` sends SIGTERM, waits the grace period, then SIGKILL. Uvicorn on SIGTERM drains open requests for up to `--timeout-graceful-shutdown 30`. If Docker's grace period were the default 10 s, requests could be killed 20 s before Uvicorn's own deadline, so the compose file sets 35 s, just above 30.

**In simple words:** Closing time is announced at 30 minutes to finish the last orders. The building manager must not cut the power after 10, so he is told to wait 35.

### CI: dummy model, pinned linter, least privilege

The GitHub Actions workflow runs ruff, pytest and a Docker build on every push. Unit tests use the dummy models in `tests/dummy_model.py`, so CI never downloads ResNet-50 or DistilBERT; real-model tests are marked `integration` and run locally. Ruff is pinned to an exact version so a new release cannot turn an unchanged commit red. The workflow's `GITHUB_TOKEN` gets only `contents: read`, so a compromised step cannot push code or edit the repo. `concurrency` cancels an older run when a newer commit lands on the same branch, and `uv sync --frozen` fails if the lock file is out of date instead of silently resolving new versions.

**In simple words:** The inspector checks every change with a toy version of the machine, so no one waits for the real one to arrive. He uses one fixed ruler (not whatever is newest today) and is given only the keys to read the repo, not to change it.

### What the end-to-end run showed (and did not)

I ran the whole stack from a clean build and drove it with Locust from the host: Prometheus saw the request counters, batch sizes, latency buckets and queue length move, a live swap created a second `version` series, and an overload burst created `status="429"` series. This was a smoke test of the plumbing on a laptop in Docker, not a benchmark: no numbers from it go in the results.

**In simple words:** I checked that every wire from the kitchen to the wall panel is connected and the needles move. I did not time the chefs.

---

## Part 8 · Phase 6: the five experiments, and the public demo

Phase 6 turns "I built a server" into "I measured what each design choice buys". Full tables in `results/README.md` ("Phase 6").

**In simple words:** Earlier phases built the restaurant. This phase timed it properly, many times, and wrote down what each idea was really worth.

### The experiment harness (`scripts/run_experiments.py`)

One entry point runs all five experiments and writes one CSV per experiment. Every run gets a fresh server, a 30 s warm-up that is thrown away and a 60 s measured window; the server is pinned to logical cores 0-9 and Locust to 10-11; a preflight refuses to start on battery or with busy cores, and AC is re-checked before every run. Each point runs 3 times, and the repeat is the **outer** loop: every point runs once before any point runs twice, so a slow drift over the night (temperature, background jobs) hits all points alike instead of landing on one. The table reports the median of 3. Every row also records the background CPU of all other processes (`other_cpu_cores`), the longest gap in Locust's per-second history (a gap over 3 s means the machine stalled; the run is repeated on a fresh server), the number of attempts, and the commit. Rows are written as soon as each run finishes and `--resume` skips finished points, because a 7-hour job on a laptop will be interrupted. It was, twice, and still finished: 216 rows, 0 errors, 0 retries.

**In simple words:** A robot runs every test three times in a fair order, writes each result down the moment it has it, and notes how busy the rest of the laptop was. If the laptop dozes off or gets interrupted, the robot picks up where it stopped.

### Why the median of 3, and why background CPU is recorded

A single run on a laptop is not a result. Windows' WMI provider and Defender wake up in bursts and took 0.3-4.1 cores during the benchmarks; 1-user runs moved by up to about 50% between repeats, and the fast outlier was the quiet run (one DistilBERT 1-user run gave 50.1 req/s with 0.3 background cores, against 31.5-32.4 with about 2.4); one run cannot show that the background load caused it. The median of 3 ignores one bad run, the min-max shows the spread, and `other_cpu_cores` lets a reader check whether a strange row was a noisy one (more than 3 background cores: 23 of 120 rows in Experiment 1, almost all ResNet-50 at 50-200 users).

**In simple words:** The laptop has housemates who sometimes start the washing machine while I'm timing the kitchen. Running each test three times and taking the middle one, and noting when the washing machine was on, keeps one noisy evening from fooling me.

### Experiment 1: batching on vs off, and several smaller batches

Three server modes at 1-200 users. **Naive** is not a one-at-a-time server: it is a plain `def` route, so Starlette's thread pool runs many requests in parallel, each its own model call on 1 torch thread. **Batched** is one batch worker on all 10 threads. **Multi-N** (`FERRY_BATCH_WORKERS=N`) runs up to N batches per model at once, each on 10 / N threads.

| | naive peak | batched peak | multi-5 peak |
|---|---|---|---|
| DistilBERT req/s | 125.3 | 148.0 | 197.9 |
| ResNet-50 req/s | 36.4 (at 10 users) | 28.9 | 32.3 |

DistilBERT gains from batching (1.21x at 50 users, the same as Phase 4) and gains more from splitting the cores across several smaller batches: 5 workers on 2 threads each served 1.34x one worker on 10 threads, with lower p95 (360 vs 410 ms). ResNet-50 batching never comes near naive's peak (36.4 at 10 users). A likely reason, not tested: ten one-thread requests side by side already keep the ten cores busy with large convolutions, and a batch on 10 intra-op threads pays for splitting and synchronising each layer's work. Splitting into 2 workers closes the gap from 50 users up (31.1 vs 30.2 req/s naive at 50 users, 1.03x; the naive runs there had more than 3 background cores) but stays far below that peak. Batching does help the tail under heavy load: at 200 users ResNet-50 p99 was 7.2 s batched against 12 s naive, DistilBERT 1.5 s against 5.0 s.

The general lesson about CPU batching: batching amortises fixed per-call overhead and turns many small matrix multiplies into fewer bigger ones. On a GPU the gain is large because one request cannot fill thousands of cores. On a 10-core CPU, ten independent requests already fill the cores, so these results suggest batching only pays where per-call overhead is a large share of the work (small models like DistilBERT on short sentences) and where intra-op threading scales poorly. How many threads each call gets matters as much as batching itself.

**In simple words:** For the sentence model, grouping orders helped, and running five small trays at once on two burners each helped even more than one big tray on ten burners. For the photo model, ten cooks each making one whole dish was already about as fast as trays, so trays didn't help. Trays did keep the unluckiest customer from waiting as long when the restaurant was packed.

### Experiments 2 and 3: batch size and max wait

At 50 users, batch size 1 was clearly worst (ResNet-50 27% and DistilBERT 42% below the best); from 4 to 32 the medians differ by less than the spread between runs, so no single best size is claimed (4-8 for ResNet-50, 8-32 for DistilBERT). Batch 32 never filled (average about 25): with one batch running and one forming, 50 users cannot fill two batches of 32.

`max_wait_ms` from 0 to 50 changed nothing measurable (ResNet-50 29.2-29.7 req/s, DistilBERT 147.3-149.3, p95 flat). The queue always held about 33 requests, so every batch was full the moment it was formed and the wait timer never ran out. The wait setting only matters when the queue is short, at light load, which these runs did not cover.

The lesson is about experiment design: the fixed load decides what an experiment can show. A wait-time experiment at saturation measures nothing about waiting.

**In simple words:** The bus was always full the moment it pulled in, so telling the driver to wait longer for passengers made no difference. To see what waiting costs, I would have to test at a quiet hour, when the bus actually waits.

### Experiment 5: ONNX Runtime and INT8 again

Same batched settings at 50 users, three backends. Static INT8 served ResNet-50 at 146.4 req/s vs 26.2 on PyTorch (5.6x), p95 390 vs 2,200 ms, with no measurable accuracy loss (87.44% vs 87.18% top-1, within noise). Dynamic INT8 served DistilBERT at 272.7 vs 129.3 (2.1x), p95 220 vs 490 ms, for 0.8-0.9 accuracy points. The ONNX and INT8 numbers repeat Phase 4 within 0-6%. The PyTorch rows were lower than the same settings in other experiments that night (DistilBERT 129 vs 145-149), so these ratios are on the high side; against Experiment 3's identical point, ResNet-50 INT8 is 5.0x and DistilBERT INT8 1.83x (p95 cut 80% and 46%).

In a closed loop with a fixed number of users, latency is about users divided by throughput (Little's law), so "INT8 cut p95 by 82%" is the throughput gain seen from the user's side, not the time of one forward pass.

**In simple words:** Rounded ingredients again made the photo kitchen over five times faster with the same answers, and the text kitchen twice as fast with a few more mistakes. Customers waited less mostly because the line moved faster.

### The load generator was lying (Experiment 4 and Phase 3)

Experiment 4 sends an open-loop load at 2x capacity with the queue limits on and off. The first run made no sense: with limits on (queue 64, 2 s timeout), DistilBERT served about 82 req/s, far below its closed-loop peak of about 148, and limits off served more. The Phase 3 notes had guessed "rejection overhead" for the same pattern. That guess was wrong. The cause was the load generator, and it took two fixes to find all of it.

**Step 1: one burst per second.** Locust 2.48 starts `floor(spawn_rate)` users together on each 1 s tick (`locust/dispatch.py`, lines 212-214), and `constant_throughput(0.2)` keeps each user's phase: every user started on the same tick sends its request at the same instant, every 5 s. So a "steady 296 req/s" arrived as one burst of about 296 requests per second. With limits on, each burst filled the queue: about 80 were admitted (64 queued plus the batch being collected and the batch running), the rest got 429, the server worked through the 80 and then had nothing to do until the next burst. Limits off kept the whole burst in the unbounded queue, so the server never idled and served more. First fix (commit 3c602af): each open-loop user sleeps a random 0-5 s before its first request. In a same-session check (DistilBERT, 2x, one run each) limits on went from 82.3 to 102.8 served req/s, so it looked fixed.

**Step 2: the pacing clock pulled users back into their bursts.** The re-run with that fix (run 2, 3 repeats) still had limits on serving less than limits off (96.70 vs 128.47 req/s), and at 150 req/s, only about 17% over capacity, limits on still rejected 45-46% and served 81-83 req/s while the server used only 2.0-2.1 cores. So I measured both ends directly: an instrumented copy of the app logged when every request arrived and, every ~5 ms, the queue length, batches in flight and event-loop lag; a Locust file logged when every request was sent; both used `time.perf_counter`, which is one system-wide clock on Windows. Before the second fix (DistilBERT, limits on, 150 req/s):
- The client's send times were as bursty as the server's arrivals: variance/mean of requests per 100 ms about 100 (a random stream gives 1), a 0.5-0.9 s near-silence every second, 85% of sends in the first 0.1 s of each second. So the bunching came from Locust, not from the server's event loop.
- The batcher was idle with an empty queue 19% of the time, while 45-47% of requests got 429.

Reading Locust's source explained it: `constant_throughput` waits "period minus time since `_cp_last_run`", and `_cp_last_run` is set when the user is created (`locust/user/users.py`, line 151). The random start sleep counted as time already spent, so the first wait was shortened by exactly that sleep, and after one request every user was back in step with its spawn cohort. 3c602af had spread only the first request. Second fix (826f26b): reset `self._cp_last_run` at the end of `on_start`. Same setup afterwards: variance/mean 1.0 at the client and 1.3 at the server, the batcher never idle with an empty queue, 133 req/s served and 11% 429. A later check at a 150 req/s target served 131.5 and 125.6 req/s.

(Sources: `results/README.md`, "How Experiment 4 was fixed"; the before numbers come from the analysis recorded in the Phase 6 ledger and in commit 826f26b's message, because the pre-fix client log was overwritten by the post-fix run.)

The lessons:
- Validate the load generator before trusting what it says about the server. An open-loop test is only open-loop if the arrivals really are spread out.
- Verify a fix with a direct measurement of the thing you fixed, not only with the outcome. The first fix moved the headline number in the right direction (82 -> 103 in one check, 81.9 -> 96.70 in the 3-run medians), and I took that as proof. The send-time log showed in minutes that the arrivals were still bunched.
- A result that contradicts itself (limits off serving more than limits on) is a reason to check the measurement, not to invent an explanation for the server. In Phase 3 I guessed "rejection overhead", which was wrong. After run 2 I guessed sub-second bunching from event-loop or client stalls: the bunching was real, but only the send-time log showed it came from the client.

**In simple words:** I thought customers were walking in one at a time at a steady pace. Actually the doorman let them in as one big crowd once a second. The line filled instantly, most of the crowd was turned away, and the kitchen finished the few it let in and then stood around. My first fix told each customer to arrive at a random moment, and the numbers got better, so I thought it was solved. But every customer's watch had started when they were handed their ticket, not when they first walked in, so after the first visit they all came back in the same crowd again. I only found that by writing down the exact time each customer left home, instead of just counting how many got served. Lesson: when you fix something, look at the thing you fixed, not only at the score.

### Experiment 4: backpressure at 2x, with spread-out arrivals

Final run (run 3) on 2026-12-20 from 17:32 with both fixes, 3 repeats, commit 826f26b. Open loop at 2x the Experiment 1 batched peak (57.8 req/s ResNet-50, 296 req/s DistilBERT); limits on = queue 64 for both models and 2 s timeout, limits off = queue 100,000 and 600 s. Background load was 1.57-2.74 cores in 10 of 12 runs (0.77 in two), under the 3-core "noisy" mark but higher than in run 2, and it hit on and off alike, so compare on vs off within this run only. Medians of 3 (200s per second is `n_200` / 60 s; the CSV's `req_per_s` includes 429s):

| model | limits | 200s per s | 429 | 504 | p99 of 200s |
|---|---|---|---|---|---|
| ResNet-50 | on | 25.85 (25.33-28.43) | 1,208 | 492 (376-514, 12-16%) | 2.3 s |
| ResNet-50 | off | 23.85 (23.45-24.25) | 0 | 0 | about 11 s |
| DistilBERT | on | 118.93 (117.17-119.72) | 9,808 | 0 | 0.88-0.99 s |
| DistilBERT | off | 114.45 (112.27-118.50) | 0 | 0 | 11-12 s |

What it shows:
- It stays alive: 0 crashes, 0 connection errors and no 5xx other than 504 in all 12 runs.
- Backpressure buys a short tail at no throughput cost. DistilBERT with limits on served about as much as with limits off (118.93 vs 114.45 req/s, ranges overlap) while keeping p99 under 1 s instead of 11-12 s. ResNet-50 served about 8% more with limits on (25.85 vs 23.85); why was not investigated.
- Limits off never reached 2x: once replies take longer than the 5 s send period, the test turns into a closed loop at about capacity. Those rows show the latency cost of an unbounded queue. Limits on reached 94-96% of the target arrival rate, because users start over a 5 s ramp plus the 0-5 s random delay inside the 60 s window.
- ResNet-50 at the default queue of 64 got 12-16% 504s. With steady arrivals the queue stays full (average length 53-54), and 64 is deeper than ResNet can drain in 2 s at about 26 req/s. Phase 3's re-run with `FERRY_MAX_QUEUE_SIZE_RESNET50=24` turned those into 429s; this run used 64, so it does not test that again.

**In simple words:** With customers now really arriving at random moments, the restaurant never fell over. With a line limit, the people who got served got their food in under a second (text kitchen) or about two seconds (photo kitchen); without one, everybody waited about eleven seconds. And the line limit did not cost any meals: the kitchens served as many people as without it. The photo kitchen's line of 64 is too long for its speed, so some people at the back waited two seconds and were then told "sorry, too late"; a shorter line (24) fixes that.

### Public demo: Cloudflare quick tunnel, a path filter and a per-IP rate limit

The demo runs from the laptop: `cloudflared` opens an outbound tunnel to Cloudflare, so no port is opened on the router and nothing costs money. In front of the api sits a Caddy path filter that forwards only `/health` and `/predict/*`; `/metrics` (no auth), `/admin/*` and `/docs` answer 404 from outside. The rate limit lives in the app (stock Caddy has none): a fixed one-minute window per client IP on `/predict`, answering 429 with `Retry-After: 60`. Through the tunnel every request comes from the filter container, so the app takes the client IP from Cloudflare's `CF-Connecting-IP` header, but only when the connection's peer is the filter's resolved address; a direct client sending that header is keyed by its own address, so it cannot pose as someone else. IPv6 clients are keyed by their /64, because one client controls a whole /64 and could otherwise rotate addresses to dodge the limit.

Smoke test through the tunnel: `/health` and `/predict` 200; `/metrics`, `/admin/models`, `/docs`, `/openapi.json` 404; a request carrying its own `CF-Connecting-IP` got 403 from Cloudflare itself; 70 parallel predicts at a 30/min limit gave 13 x 200 and 57 x 429 (probably because the one-minute window already held earlier requests from that minute). A 30 s, 5-user Locust run with the limit raised: 897 requests, 0 failures, DistilBERT p50 110 ms, ResNet-50 p50 250 ms. Those latencies include the internet round trip, so the tunnel run is a smoke test, never a benchmark.

A fixed window allows up to 2x the limit across a window boundary (the end of one minute plus the start of the next); a sliding window or token bucket would smooth that, at the cost of more state per client.

**In simple words:** The public door is a tunnel from my laptop to Cloudflare. A bouncer at the door only lets people reach the order counter; the back office is invisible. Each visitor gets 30 orders a minute, and the bouncer reads the visitor's ID from Cloudflare's stamp, which nobody outside can forge. It's for showing the restaurant to strangers, not for timing it.

---

## Quick interview answers (so far)

- **"Why not just use Triton or Ray Serve?"** They already do dynamic batching; I built my own to understand the mechanics, then modelled the design on theirs (size-or-timeout, max queue delay).
- **"Why run inference off the event loop?"** A blocking model call on the loop would freeze every other request, including health checks.
- **"Why one inference thread per model?"** Two concurrent batches would fight over the same cores; one worker using all torch threads is cleaner.
- **"Why preprocess before queueing?"** Decoding in the batcher serialises it and makes the batcher the bottleneck.
- **"Why p99 and not average?"** Averages hide the slow tail that real users feel.
- **"Did batching help?"** Depends on the model and hardware. On this laptop CPU at 50 users, with spin-waiting off: +21% for DistilBERT on PyTorch, -7% for ResNet-50 on PyTorch, and slower in every ONNX case (DistilBERT INT8: 272 batched vs 622 req/s one-at-a-time). The Phase 2 figures (+25% / -20%) were measured with spinning on.
- **"What went wrong along the way?"** Benchmarks invalidated by battery power and busy cores; fixed with core pinning, a preflight check, repeats and medians.
- **"What happens when traffic exceeds capacity?"** In batched mode, a bounded queue per model (64 by default, 24 for ResNet-50 on my laptop via `FERRY_MAX_QUEUE_SIZE_RESNET50`) sheds the excess with 429 + `Retry-After`, and a 2 s queue timeout returns 504, so accepted requests stay fast instead of everyone getting slower forever.
- **"Why not `asyncio.wait_for` for the timeout?"** It would cancel requests whose batch is already running and throw away computed results. Per-request timers are cancelled at dispatch: once dispatched, always finishes.
- **"How do you protect the server from bad input?"** Size caps checked on Content-Length and on bytes actually received (413), a Pillow pixel limit against decompression bombs (hard error above 50 MP), nested-JSON `RecursionError` as 400, and `--limit-concurrency 512`.
- **"What's in your cache key and why?"** sha256 of length-prefixed model name, model version and raw input. The version makes a model update invalidate old answers; checking before preprocessing makes a hit skip all work.
- **"What if Redis goes down?"** Fail-open: 0.5 s timeouts, no retries, every error is a miss. The cache can never fail a request; at worst a miss loses about 1 s (a timed-out `get` plus a timed-out `set`).
- **"Did the cache help?"** With 25% repeated inputs against a real Redis: hit ratio about 24%, hits in 5-10 ms, about 20% more throughput, but median latency not improved because most requests are still new (misses got slightly slower). It also caught a Windows `localhost` (IPv6 first, about 2 s) bug that made every cache call fail open.
- **"Why is the cache off in your benchmarks?"** The load test repeats a small input set, so everything would be a hit and I'd be measuring Redis.
- **"How does shutdown work?"** Uvicorn stops accepting and drains open requests for up to 30 s (the 2 s queue timeout means the queue empties well before that); then the batcher finishes the running batch and returns 503 to anything still queued.
- **"Why open-loop load for overload tests?"** A closed loop slows down with the server and can never overload it; fixed arrival rate can.
- **"What happened at 2x overload?"** The server never crashed and gave no 5xx. DistilBERT answered every request with 200 or 429. ResNet-50 first gave about 23% 504s because its queue of 64 was about 3 s of work against a 2 s timeout; with a queue of 24 it gave 0 504s in two runs. Without limits, everyone waited 12-17 s.
- **"How did you size the queue?"** `queue + 2 x batch <= throughput x timeout`: a request at the back waits for the running batch, the batch being collected and the queue. ResNet: 20 req/s x 2 s - 16 = 24, set per model with `FERRY_MAX_QUEUE_SIZE_RESNET50`. It is slightly conservative, since a request's own batch only has to start before its timer stops.
- **"Why check for a full queue before preprocessing, and why check again?"** So a 429 doesn't pay for decoding or tokenizing. Preprocessing runs in a thread and the queue can fill meanwhile, so `put_nowait` in `submit` stays the real check.
- **"Did shedding before preprocessing help?"** Not clearly: DistilBERT 200/s went from 67.6 and 83.5 to 83.4 and 86.3. Two runs each, overlapping ranges, so I don't claim it.
- **"Any benchmark surprises?"** `--limit-concurrency` counts idle keep-alive connections (4,402 of 7,000 requests got Uvicorn 503s at 512), and a 5 s keep-alive equal to the users' 5 s send period caused connection resets; fixed with 4096 and `--timeout-keep-alive 30`.
- **"What did ONNX Runtime and INT8 buy you?"** On this laptop CPU, 50 users: static INT8 made ResNet-50 about 5x faster than PyTorch (141.7 vs 27.9 req/s batched) with no measurable accuracy loss on Imagenette (87.44% vs 87.18%, within noise) and 0.36 top-1 points lost on ImageNet-V2 across all 1,000 classes (69.53% vs 69.89%), which the 10-class check could not show. ONNX fp32 alone was about 1.8x for ResNet-50 with identical answers.
- **"Any accuracy cost?"** Dynamic INT8 cost DistilBERT about 0.8-0.9 points on SST-2 (90.25% / 90.14% vs 91.06%), and because its scales are computed per batch, 17 of 872 sentences changed label between batch 1 and batch 8. Static INT8 has fixed scales and changed none.
- **"Biggest surprise?"** With fast models, batching lost on CPU: DistilBERT INT8 served 622 req/s unbatched (each request its own 1-thread call, many in parallel), against 272 req/s in batches of 8 on 10 threads (same laptop, 50 users). I have hypotheses (thread scaling, padding to the longest sentence, per-batch INT8 scales) but haven't tested them.
- **"Can you swap models live?"** Yes: five swaps (fp32, INT8, PyTorch) every 15 s under 30-user load, each 0.17-0.79 s, 0 failed requests out of 6,737. The swap happens between batches, so a batch never mixes versions.
- **"How did you know a benchmark run was bad?"** Its numbers contradicted each other: 12 req/s with a 340 ms median at 50 users should be about 140 req/s. The laptop had entered Modern Standby for 6.5 minutes mid-run; the scripts now keep it awake and discard any run with a gap over 3 s in Locust's per-second history.
- **"How do you get p99 from Prometheus?"** Latency is a histogram: counts per bucket. `histogram_quantile(0.99, sum by (le) (rate(ferry_request_latency_seconds_bucket[1m])))` interpolates inside the bucket that holds the 99th percentile, so accuracy depends on the bucket edges. An average would hide the slow tail.
- **"Why not label metrics by whatever model name is in the URL?"** Every label value is a new time series; user-controlled values let a client create millions and exhaust Prometheus. Labels come only from a small set the server owns (model, served version, status).
- **"How can you see a live swap on the dashboard?"** Requests are labelled with the version that actually ran them, so after an activate call a second `version` series appears and the old one flattens, with no restart.
- **"Why is Redis not published in Compose, and where does the Grafana password come from?"** Redis stays on the internal network (the API reaches it by service name; nothing outside can). The Grafana password comes from a git-ignored `.env`, and Compose refuses to start without it instead of using `admin/admin`.
- **"How is the Docker image built to be fast and safe?"** Dependencies and baked model weights come before `COPY app`, so a code edit rebuilds one small layer; `HF_HUB_OFFLINE=1`, a non-root user, one uvicorn worker (swap state is per process), the admin token injected at run time, and `stop_grace_period` 35 s above uvicorn's 30 s drain.

## Quick interview answers (Phase 6)

- **"Did batching help, in the end?"** For DistilBERT yes: peak throughput 125 req/s unbatched, 148 batched, 198 with 5 batch workers on 2 threads each (1.58x). For ResNet-50 on this CPU no: unbatched peaked at 36 req/s, batched at 29. It did cut the 200-user tail (ResNet-50 p99 7.2 s vs 12 s).
- **"Why does batching help less on CPU than on GPU?"** One request already uses a CPU core fully, and ten parallel requests fill ten cores. A GPU has thousands of cores that one request cannot fill. On CPU, batching only pays where per-call overhead is a big share of the work, and the thread split matters as much as the batch.
- **"What is your naive baseline, exactly?"** Parallel unbatched requests: a sync route in the thread pool, each request its own model call on 1 torch thread. Comparing against a one-at-a-time server would flatter batching.
- **"Which batch size and wait did you pick?"** Batch 8, wait 5 ms. At 50 users anything from 4 up was equal within noise and batch 1 was 27-42% worse; the wait did nothing measurable because batches filled before the timer ran out. I would need a light-load run to see the cost of waiting.
- **"How did you make the numbers trustworthy?"** Pinned cores for server and load generator, AC and idle-core preflight, warm-up discarded, 3 repeats as the outer loop and medians, a stall check, and background CPU recorded per run. 216 runs, 0 errors, 0 retries.
- **"Tell me about a bug in your measurement."** My open-loop overload test was not open-loop. First, Locust starts each second's users together and `constant_throughput` keeps their phase, so the load arrived as one burst per second; with a bounded queue each burst was mostly rejected and the server then idled. I added a random start delay and the numbers improved, so I thought it was fixed. It was not: Locust's pacing clock starts when the user is created, so the delay was subtracted from the first wait and users fell back into their bursts. I found that only by logging client send times next to server arrival times on the same clock (variance/mean per 100 ms about 100 before, 1.0 after; served at 150 req/s 79-83 before, 133 after). Lesson: check a fix by measuring the thing you fixed, not just the result.
- **"Does backpressure keep it alive at 2x?"** Yes: in Experiment 4 (12 runs, 2x load, arrivals checked to be spread out) no crash, no connection errors and no 5xx other than 504. With limits on, p99 of served requests was 0.88-0.99 s for DistilBERT and 2.3 s for ResNet-50, against 11-12 s and about 11 s with no limit, and throughput did not drop (DistilBERT 118.9 vs 114.4 req/s served). ResNet-50 at the default queue of 64 got 12-16% 504s, because 64 is more than it drains in 2 s; a queue of 24 fixed that in Phase 3.
- **"How is the public demo protected?"** Cloudflare quick tunnel (outbound only, no open port), a Caddy filter that only passes `/health` and `/predict/*`, a per-IP limit in the app keyed by `CF-Connecting-IP` trusted only from the filter, IPv6 keyed by /64, admin routes behind a token and unreachable through the filter anyway.
- **"Why is the rate limit in the app and not the proxy?"** Stock Caddy has no rate limiter, and the app already knows the real client IP. The cost: the window lives in one process's memory, so several workers would need a shared store such as Redis.
- **"Fixed window vs token bucket?"** A fixed window is a counter per IP per minute, simplest to get right, but allows up to 2x the limit across a boundary. A token bucket or sliding window smooths bursts at the cost of more state per client.
