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
2. **Load-generator pitfall in open-loop overload tests (a two-step one).** Locust 2.48 starts each second's users together and `constant_throughput` keeps their phase, so a "steady" open-loop rate arrives as one burst per second. The obvious fix (a random start delay) is silently undone: `constant_throughput` paces from `_cp_last_run`, set at user creation, so the delay is subtracted from the first wait and users fall back into their bursts after one request. The outcome metric improved after the first fix (limits-on medians 81.9 -> 96.70 req/s, DistilBERT, 2x), which hid the second step; only client send times showed it (variance/mean of sends per 100 ms about 100 before the second fix, 1.0 after; 150 req/s target: 79-83 -> 133 req/s served). With both fixes, bounded-queue backpressure served as much as no limits (118.93 vs 114.45 req/s, final run) instead of looking 25% worse (96.70 vs 128.47 in the partly fixed run; different sessions). Connects to known methodology work: open vs closed loop (Schroeder et al., NSDI 2006), coordinated omission.
3. Supporting results: spin-waiting threads (ORT / OpenMP) crippling CPU throughput; static INT8 giving 5.5x for ResNet-50 for 0.36 top-1 points on ImageNet-V2 (all 1,000 classes; no loss measurable on the 10 calibration classes).

## Extra work a workshop paper would need (estimate 2-4 weeks)

- Baseline comparison: TorchServe and/or Triton (CPU backend) on the same machine and workloads.
- More than one machine (another CPU type), or a mechanistic analysis of the results (thread scaling curves, padding cost, profiling).
- Experiment 4 is done (final run Dec 20, 17:32, commit 826f26b, 3 repeats, arrivals checked with send times): at 2x load limits on kept DistilBERT p99 at 0.88-0.99 s vs 11-12 s with limits off at no throughput loss. What finding 2 still needs for a paper: repeats of the send-time measurement (the before/after comparison is one run each, and the pre-fix client log was overwritten, so only its summary numbers and the server-side dump survive); other Locust settings and versions (spawn rate, `constant_pacing`, newer releases) to see where the pitfall applies; possibly a minimal reproduction (a few dozen lines: Locust plus a server that only logs arrival times) that others can run.
- Related work reading and a paper-style write-up (problem, method, results, threats to validity).

## Open questions for the user

- Application deadlines: decide whether the workshop route (reviews take 1-3 months) can land before them, or whether "submitted to <workshop>" / arXiv is the target.
- How much time is available after Ferry is finished.

## Possible use in the application

- Statement of purpose: the "measured, found I was wrong, fixed the measurement" story (finding 2).
- Resume: link the preprint next to the GitHub repo.
