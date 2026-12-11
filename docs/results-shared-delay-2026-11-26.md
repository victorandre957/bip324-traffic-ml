# Fresh shared-delay validation — 2026-11-26

One completed capture is currently available: `ml-shared-delay-v1-001`,
`run-20261126151621-a443ee7d`. The planned campaign has three positions; only the
first has been collected in the local results directory. No simulation or
retraining was run while inspecting it. Preparation and frozen inference were run
using the existing workspace `.venv`.

## Capture checks

- Duration: 1,802.98 seconds; 831,515 captured packets; tcpdump reports zero kernel drops.
- Quality gate accepted, no errors. All 25 background clients reported useful,
  non-stale traffic and zero failed observations.
- All 39 application pods confirmed the shared netem/FIFO configuration: five
  Bitcoin Core pods and 34 background pods. Bitcoin delay/jitter pairs in ms:
  48/12, 15/3, 8/1, 61/6, 24/5. Background uses the same role-independent policy.
- Three nodes had 800 blocks imported before peering and reported IBD=false;
  the two cold nodes were not bootstrapped this way.
- Eleven blocks mined during measurement; intervals between recorded blocks
  range from 136.0 to 179.0 seconds. Thirty historical full-block requests and
  receipts occurred during measurement, in addition to one preflight exchange.
- Logs show inv, getdata, tx and block activity in every third of the capture.

These checks confirm the new deployment completed and traffic was recorded. They
do not establish Internet representativeness or continuous measurements of every
pod's queue throughout the capture. Shaper evidence is the saved startup qdisc
configuration, not an independent measurement of each packet's delay.

## Frozen-model evaluation

All 34 offline or 23 causal model inputs retain their existing definitions. No
IP, port, node identity, noise family or ground-truth log fields entered inference.
The four model weight hashes were checked unchanged by the evaluator.

Preparation produced 5,099 observed flows, including flows without supported
payload windows. The evaluated subset contains **3,296 connections and 55,433
payload windows**: 10 Bitcoin connections / 3,833 windows and 3,286 other
connections / 51,600 windows. Known transport is available for all evaluated rows.
Log pairing matched 23,919 events, with 51 unmatched; no unverified node flows.

Connection decisions use the majority of window predictions after folding
activities into Bitcoin/other, with ties positive. This is not the progressive
early-blocking policy. All models detected 10/10 Bitcoin connections, but the
false-positive rates are substantial:

| Frozen model | Bitcoin found | Other connections called Bitcoin | Other-connection false-positive rate | Precision among Bitcoin alerts |
| --- | ---: | ---: | ---: | ---: |
| XGBoost offline | 10/10 | 334/3,286 | 10.16% | 2.91% |
| CNN offline | 10/10 | 127/3,286 | 3.86% | 7.30% |
| XGBoost causal | 10/10 | 703/3,286 | 21.39% | 1.40% |
| CNN causal | 10/10 | 525/3,286 | 15.98% | 1.87% |

Window-level detection includes ambiguous activities when transport is known:

| Frozen model | Bitcoin windows missed / 3,833 | Other windows called Bitcoin / 51,600 | Window false-positive rate |
| --- | ---: | ---: | ---: |
| XGBoost offline | 0 | 5,339 | 10.35% |
| CNN offline | 0 | 5,607 | 10.87% |
| XGBoost causal | 9 | 17,233 | 33.40% |
| CNN causal | 15 | 15,823 | 30.66% |

HTTP/HTTPS are major sources of incorrect Bitcoin predictions. Among their
respective 3,126 / 11,599 background windows, offline XGBoost misclassifies
52.85% / 16.15%; offline CNN misclassifies 58.41% / 24.93%. These are window-level
rates; families are evaluation metadata, not model inputs.

## Activity evaluation limits

Unambiguous counts: handshake 5, inv 1,403, block 30, cmpctblock 40,
getdata 4, unclassified Bitcoin 515, other 51,600. Another 1,836 windows contain
mixed activities and are excluded from single-activity scoring, but remain in
binary transport scoring. There are no unambiguous tx windows: 1,825 tx-bearing
windows are mixed, and one carries the full-block labeling priority. Similarly,
1,831 getdata-bearing windows are mixed and 30 receive the full-block label.
Transactions were generated; zero isolated tx labels does not mean no tx traffic.

The eight-class macro F1 values exported by the standard evaluator are
0.2764 / 0.3173 / 0.2166 / 0.2054 in the table's model order. Those averages include
the absent tx class with score zero. They should not be compared directly to the
earlier benchmark's averages without accounting for class populations. The
artifacts also provide averages over present classes and per-class precision,
recall and support. Five handshakes and four isolated getdata windows are not
enough for stable activity-specific conclusions.

## Interpretation and next comparison

The frozen models generalize poorly to this capture, chiefly through false
positives, despite detecting all ten Bitcoin connections. The earlier small
timestamp stress also exposed sensitivity, but is a different intervention and
must not be treated as a paired baseline for this fresh capture.

This single new seed changes workload realization as well as network conditions;
it does not isolate delay as the sole cause. Complete the other two planned
captures and evaluate them with these same frozen checkpoints before retraining.
A stronger causal comparison would replay matched workload seeds under legacy
and shared-delay profiles. Training with varied network conditions, if pursued,
needs separate fresh held-out runs rather than absorbing this entire validation
set into training and reporting its scores as generalization.

Prepared data: `data-shared-delay-v1/ml-shared-delay-v1-001/`.
Results: `artifacts/evaluation/shared-delay-v1-frozen/summary.json`, with per-model
and per-capture `transport/` and `activity/` metrics, prediction tables, confusion
matrices and noise-family reports. No blog changes were made.
