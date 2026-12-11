# Mixed delay-domain XGBoost results — 2026-12-07

Ten accepted 30-minute captures, 6,517,507 captured packets. Every capture confirmed shared shaping in 39 application pods and received activity across measurement thirds. One background-client observation failed in the entire campaign, within the per-client quality threshold. No new simulations or CNN fits were run.

## Split and fitting

All ten use the same generator. Whole captures 001–004 enter fitting, 005–007 validation, 008–010 testing; validation and test each include the three load profiles. The four new fitting captures join 35 previous fitting captures. Four old captures are internal validation; the original twelve test captures remain held out. Captures 001/002 had already been inspected and are fitting-only. Split and candidate settings were frozen before training or new held-out predictions.

Fitting used **2,354,227 unambiguous windows**, with no target downsampling. All 34 offline features remain unchanged; IPs, ports, log contents, noise-family labels and node identities never enter inference. No causal/online classifier is updated. One seed, two configurations; repeated-split uncertainty has not been measured.

## Internal validation

| Candidate | Training macro F1 | Previous-domain validation | New-domain validation | Mean selection score |
| --- | ---: | ---: | ---: | ---: |
| mixed-reference | 0.859 | 0.788 | 0.597 | 0.692 |
| mixed-regularized | 0.645 | 0.670 | 0.382 | 0.526 |

Selected **mixed-reference** using the mean of the two validation-domain scores, equal weighting per domain. Selection was locked before testing. The reference uses 400 trees/depth 5; the regularized candidate 150/depth 3 with stronger L1/L2 and split constraints. Neither changes the input representation.

## Connection detection on held-out captures

Majority vote over all supported payload windows with known transport; ties positive. This is not a progressive blocking policy.

| Test cohort | Model | Bitcoin found | Background called Bitcoin | False-positive rate | Alert precision |
| --- | --- | ---: | ---: | ---: | ---: |
| previous | mixed-reference | 329/331 | 4/114,180 | 0.004% | 98.80% |
| previous | original | 331/331 | 2/114,180 | 0.002% | 99.40% |
| varied-delay | mixed-reference | 29/29 | 37/8,931 | 0.414% | 43.94% |
| varied-delay | original | 29/29 | 737/8,931 | 8.252% | 3.79% |

## Window detection

| Test cohort | Model | Bitcoin windows missed | Background windows called Bitcoin | Activity macro F1 |
| --- | --- | ---: | ---: | ---: |
| previous | mixed-reference | 115/77,303 | 157/558,480 | 0.781 |
| previous | original | 18/77,303 | 95/558,480 | 0.787 |
| varied-delay | mixed-reference | 1/13,696 | 576/144,060 | 0.630 |
| varied-delay | original | 0/13,696 | 16,316/144,060 | 0.319 |

Binary detection includes mixed-activity windows when transport is known; single-activity scoring excludes ambiguous labels. Activity macro F1 is the unweighted mean across the eight activity classes. Do not interpret high background-dominated accuracy as good Bitcoin recognition.

## Activity recognition on the new test cohort

| Activity | Test windows | Original precision / recall | Updated precision / recall | Original F1 | Updated F1 |
| --- | ---: | --- | --- | ---: | ---: |
| handshake | 14 | 0.020 / 0.500 | 0.137 / 0.500 | 0.038 | 0.215 |
| inv | 5,166 | 0.568 / 0.821 | 0.891 / 0.856 | 0.671 | 0.873 |
| cmpctblock | 139 | 0.045 / 0.863 | 0.702 / 0.849 | 0.085 | 0.769 |
| tx | 234 | 0.042 / 0.944 | 0.448 / 0.944 | 0.081 | 0.608 |
| block | 113 | 0.148 / 0.478 | 0.667 / 0.566 | 0.226 | 0.612 |
| getdata | 383 | 0.283 / 0.433 | 0.435 / 0.736 | 0.342 | 0.547 |
| unclassified Bitcoin | 1,334 | 0.101 / 0.526 | 0.386 / 0.446 | 0.169 | 0.414 |
| other | 144,060 | 1.000 / 0.887 | 1.000 / 0.996 | 0.940 | 0.998 |

## Prepared coverage across all ten captures

| Ground-truth activity | Windows |
| --- | ---: |
| ambiguous | 21,378 |
| bitcoin_v2_other | 4,621 |
| block | 400 |
| compact_block | 487 |
| handshake | 38 |
| inventory | 17,202 |
| other | 481,339 |
| request | 1,644 |
| transaction | 898 |

Coverage counts are for the entire campaign, not just fitting targets. An isolated label counts a window, not one independently observed wire message. Raw received-message counts and transaction events remain in the lab artifacts.

## Interpretation

On the three new held-out captures, false-positive connections fall from 737 to 37 (about 95% fewer), with all 29 Bitcoin connections detected in both models. Alert precision is still only 43.94%: 37 false alerts versus 29 correct ones. This is a substantial improvement, not satisfactory precision for unreviewed blocking. Activity macro F1 improves 0.319→0.630; handshake recognition remains weak (7/14 labeled correctly), despite correct Bitcoin connection detection. Fourteen handshake windows provide limited evidence. On historical tests activity macro F1 changes 0.787→0.781, with two Bitcoin connections missed and four background connections misclassified, versus zero and two previously.

More varied network-condition data helped this experiment, while reducing capacity alone did not win validation. This comparison also changes the fitting-capture pool and training seed relative to the original checkpoint; it is not an isolated causal estimate of adding delay data.

## Limits and artifacts

The old benchmark was previously inspected; the three new test captures were reserved for this run. Both fitting and new tests share the lab, implementations and generator, so these results demonstrate within-lab transfer across seeds/network conditions, not prove external-network generalization or eliminate overfitting. No threshold tuning or model selection used test outcomes. No model was automatically substituted for previous checkpoints.

Reproducible code, split and capture audit: `experiments/varied-delay-20261207/`. Weights, manifests, locked selection, predictions, class/noise confusion and metrics: `artifacts/experiments/varied-delay-20261207/`. All earlier data/checkpoints are preserved. No blog changes.
