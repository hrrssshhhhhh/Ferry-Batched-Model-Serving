# Paper ideas (after Ferry is finished)

Status: idea only, not started. Revisit after the Phase 6 PR and the tech report. Written Dec 20, 2026.

## Goal

A paper or arXiv preprint from Ferry to support MS CS (USA) applications. A clean arXiv preprint plus the GitHub repo is the realistic baseline; a peer-reviewed workshop paper is the stretch goal.

## Honest assessment

- **Top systems venues (OSDI, NSDI, SOSP, EuroSys, MLSys main track): not realistic.** Dynamic batching is established (Clipper 2017, NVIDIA Triton, TorchServe, Ray Serve). Ferry re-implements known ideas on one laptop CPU without comparing against those systems, so reviewers would call it not novel.
- **Workshop paper: realistic with extra work** (ML-systems or performance-evaluation workshops co-located with major conferences; check current calls and deadlines).
- **arXiv preprint: possible now.** A first-time submitter in a cs category may need an endorsement from an existing arXiv author (for example a professor).
- **Avoid pay-to-publish journals** and unsolicited "fast publication for a fee" offers. They are predatory, and admissions committees recognise them; they hurt an application.

## What is publishable (the findings, not the server)

1. **When does dynamic batching help on CPUs?** On a 10-core laptop CPU, batching raised DistilBERT throughput 1.58x (with parallel batch workers) but never beat parallel unbatched requests for ResNet-50 (28.9 vs 36.4 req/s). Explain why: intra-op thread scaling, padding, convolution vs transformer compute shape.
2. **Load-generator pitfall in open-loop overload tests.** Locust 2.48 starts each second's users together and `constant_throughput` keeps their phase, so a "steady" open-loop rate arrives as one burst per second. With a bounded queue this made backpressure look about 20% worse (82 vs 103 served req/s, single diagnostic runs). Connects to known methodology work: open vs closed loop (Schroeder et al., NSDI 2006), coordinated omission.
3. Supporting results: spin-waiting threads (ORT / OpenMP) crippling CPU throughput; static INT8 giving 5.5x for ResNet-50 with no measurable top-1 loss on Imagenette.

## Extra work a workshop paper would need (estimate 2-4 weeks)

- Baseline comparison: TorchServe and/or Triton (CPU backend) on the same machine and workloads.
- More than one machine (another CPU type), or a mechanistic analysis of the results (thread scaling curves, padding cost, profiling).
- Experiment 4 is re-run with the burst fix (3 repeats, Dec 20): at 2x load, limits on kept p99 at 0.71-0.77 s for DistilBERT vs 10 s with limits off, but served 96.7 vs 128.5 req/s; the fix raised the limits-on median from 81.9 to 96.7 req/s (night vs day sessions). Still needed: an explanation of the open item. With limits on at 150 req/s, only about 17% above capacity, 45-46% of DistilBERT requests got 429 and only 81-83 req/s were served (earlier day runs: 54-74), on 2.0-2.1 server cores; server-side counts equal Locust's. Untested guess: sub-second arrival bunching (event-loop or client stalls) overflows the queue while the batcher idles. Recording arrival timestamps would test it.
- For finding 2: show the burst pattern directly (arrival timestamps), across Locust versions/settings, and the fix's effect with repeats.
- Related work reading and a paper-style write-up (problem, method, results, threats to validity).

## Open questions for the user

- Application deadlines: decide whether the workshop route (reviews take 1-3 months) can land before them, or whether "submitted to <workshop>" / arXiv is the target.
- How much time is available after Ferry is finished.

## Possible use in the application

- Statement of purpose: the "measured, found I was wrong, fixed the measurement" story (finding 2).
- Resume: link the preprint next to the GitHub repo.
