# Data contract

## Passive input path

`extract` accepts supported PCAP/PCAPNG (including gzip) and emits passive flow,
timeline and observation tables plus an extraction manifest. It does not need
Core logs, a known Bitcoin port, IP ownership or a handshake detector.
`features.py` selects 34 named numeric columns, not all numeric columns in a CSV.
Endpoint values may group packets but are not classifier inputs. Absolute time,
run/flow IDs, topology, ground-truth labels and noise families are excluded.

The offline contract includes neighboring future windows, opening summaries and
completed-flow totals. Its predictions are not causal online decisions. Causal
experiments use a different explicit feature contract; do not silently mix models.

## Ground truth path

Core logs and lab metadata verify sessions and pair events to passive windows.
`ground_truth/pairing.py` keeps unmatched/ambiguous associations explicit.
`ground_truth/targets.py` assigns activity labels. A 250 ms payload window is not
one decoded message. Mixed activities are normally ambiguous; full-block priority
is the documented exception. Unclassified Bitcoin means known transport without
an assigned specific activity, not another Bitcoin command.

Prepared directories contain `event_samples.csv`, `flow_samples.csv`, pairing
CSVs and `preparation_summary.json`. The format/version and feature allowlist are
unchanged by the layout cleanup. Existing cached data remains usable. No parser
imports the old heuristic-analysis repository; legacy feature exports are only an
optional compatibility input.

## Splits and error reporting

Assign complete captures to fitting, validation or test before choosing a model.
Never split correlated windows of one capture between training and test. Duplicate
captures/run IDs are rejected. `validation-only` and randomized-port cases cannot
enter fitting. New and old domains can use different holdouts but must not be
generated differently merely because one will be a test.

Single-activity metrics exclude ambiguous targets. Binary Bitcoin/other evaluation
retains known-transport windows even when activity is ambiguous. Majority-vote
connection scores are separate from window scores and from early-blocking policies.
Report TP/FP/FN/TN, denominators, per-class support and noise confusion. Overall
accuracy alone is misleading with mostly-background traffic.

## Preservation

Completed datasets/model outputs are immutable: no destructive force option.
Incremental preparation skips valid caches; new raw captures use new destinations.
Do not remove old captures, extracted features, models or duplicate-looking
historical datasets automatically. Retention and canonical-source selection are
explicit user decisions, not consequences of this refactor.
