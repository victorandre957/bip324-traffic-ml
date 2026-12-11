"""Render the completed experiment's metrics without refitting or tuning."""
import json
from collections import Counter
from pathlib import Path
from run import ROOT, HERE, OUTPUT


def main():
    summary = json.loads((OUTPUT/'summary.json').read_text())
    plan = json.loads((HERE/'plan.json').read_text())
    audit = json.loads((HERE/'capture-audit.json').read_text())
    selected = summary['selected']
    lines = ['# Mixed delay-domain XGBoost results — 2026-12-07','',
             f"Ten accepted 30-minute captures, {audit['total_packets']:,} captured packets. "
             'Every capture confirmed shared shaping in 39 application pods and received activity '
             'across measurement thirds. One background-client observation failed in the entire '
             'campaign, within the per-client quality threshold. No new simulations or CNN fits were run.','',
             '## Split and fitting','',
             'All ten use the same generator. Whole captures 001–004 enter fitting, 005–007 '
             'validation, 008–010 testing; validation and test each include the three load profiles. '
             'The four new fitting captures join 35 previous fitting captures. Four old captures '
             'are internal validation; the original twelve test captures remain held out. '
             'Captures 001/002 had already been inspected and are fitting-only. Split and '
             'candidate settings were frozen before training or new held-out predictions.','',
             f"Fitting used **{summary['training_samples']:,} unambiguous windows**, with no target "
             'downsampling. All 34 offline features remain unchanged; IPs, ports, log contents, '
             'noise-family labels and node identities never enter inference. No causal/online '
             'classifier is updated. One seed, two configurations; repeated-split uncertainty '
             'has not been measured.','',
             '## Internal validation','',
             '| Candidate | Training macro F1 | Previous-domain validation | New-domain validation | Mean selection score |',
             '| --- | ---: | ---: | ---: | ---: |']
    for name,r in summary['candidates'].items():
        lines.append(f"| {name} | {r['training']['macro_f1']:.3f} | {r['validation']['previous']['activity']['macro_f1']:.3f} | {r['validation']['varied-delay']['activity']['macro_f1']:.3f} | {r['selection_score']:.3f} |")
    lines += ['',f"Selected **{selected}** using the mean of the two validation-domain scores, "
              'equal weighting per domain. Selection was locked before testing. The reference '
              'uses 400 trees/depth 5; the regularized candidate 150/depth 3 with stronger '
              'L1/L2 and split constraints. Neither changes the input representation.','',
              '## Connection detection on held-out captures','',
              'Majority vote over all supported payload windows with known transport; '
              'ties positive. This is not a progressive blocking policy.','',
              '| Test cohort | Model | Bitcoin found | Background called Bitcoin | False-positive rate | Alert precision |',
              '| --- | --- | ---: | ---: | ---: | ---: |']
    for cohort,models in summary['test'].items():
        for name,r in models.items():
            d=r['transport']['flow_detection']
            lines.append(f"| {cohort} | {name} | {d['true_positive']:,}/{d['positive_samples']:,} | {d['false_positive']:,}/{d['negative_samples']:,} | {100*d['false_positive_rate']:.3f}% | {100*d['precision']:.2f}% |")
    lines += ['','## Window detection','',
              '| Test cohort | Model | Bitcoin windows missed | Background windows called Bitcoin | Activity macro F1 |',
              '| --- | --- | ---: | ---: | ---: |']
    for cohort,models in summary['test'].items():
        for name,r in models.items():
            d=r['transport']['window_detection']
            lines.append(f"| {cohort} | {name} | {d['false_negative']:,}/{d['positive_samples']:,} | {d['false_positive']:,}/{d['negative_samples']:,} | {r['activity']['macro_f1']:.3f} |")
    lines += ['','Binary detection includes mixed-activity windows when transport is known; '
              'single-activity scoring excludes ambiguous labels. Activity macro F1 is '
              'the unweighted mean across the eight activity classes. Do not interpret '
              'high background-dominated accuracy as good Bitcoin recognition.','',
              '## Activity recognition on the new test cohort','',
              '| Activity | Test windows | Original precision / recall | Updated precision / recall | Original F1 | Updated F1 |',
              '| --- | ---: | --- | --- | ---: | ---: |']
    a=summary['test']['varied-delay']['original']['activity']['per_class']
    b=summary['test']['varied-delay'][selected]['activity']['per_class']
    names={'inventory':'inv','request':'getdata','transaction':'tx','compact_block':'cmpctblock','bitcoin_v2_other':'unclassified Bitcoin'}
    for name in ['handshake','inventory','compact_block','transaction','block','request','bitcoin_v2_other','other']:
        x,y=a[name],b[name]
        lines.append(f"| {names.get(name,name)} | {int(y['support']):,} | {x['precision']:.3f} / {x['recall']:.3f} | {y['precision']:.3f} / {y['recall']:.3f} | {x['f1-score']:.3f} | {y['f1-score']:.3f} |")
    counts=Counter()
    for path in (ROOT/'data-varied-delay-v1').glob('*/preparation_summary.json'):
        counts.update(json.loads(path.read_text())['activity_classes'])
    lines += ['','## Prepared coverage across all ten captures','',
              '| Ground-truth activity | Windows |','| --- | ---: |']
    lines += [f'| {name} | {count:,} |' for name,count in sorted(counts.items())]
    lines += ['','Coverage counts are for the entire campaign, not just fitting targets. '
              'An isolated label counts a window, not one independently observed wire message. '
              'Raw received-message counts and transaction events remain in the lab artifacts.','',
              '## Interpretation','',
              'On the three new held-out captures, false-positive connections fall from 737 '
              'to 37 (about 95% fewer), with all 29 Bitcoin connections detected in both '
              'models. Alert precision is still only 43.94%: 37 false alerts versus 29 '
              'correct ones. This is a substantial improvement, not satisfactory precision '
              'for unreviewed blocking. Activity macro F1 improves 0.319→0.630; '
              'handshake recognition remains weak (7/14 labeled correctly), despite '
              'correct Bitcoin connection detection. Fourteen handshake windows provide '
              'limited evidence. On historical tests activity macro F1 changes 0.787→0.781, '
              'with two Bitcoin connections missed and four background connections '
              'misclassified, versus zero and two previously.','',
              'More varied network-condition data helped this experiment, while reducing '
              'capacity alone did not win validation. This comparison also changes the '
              'fitting-capture pool and training seed relative to the original checkpoint; '
              'it is not an isolated causal estimate of adding delay data.','',
              '## Limits and artifacts','',
              'The old benchmark was previously inspected; the three new test captures were '
              'reserved for this run. Both fitting and new tests share the lab, implementations '
              'and generator, so these results demonstrate within-lab transfer across '
              'seeds/network conditions, not prove external-network generalization or eliminate '
              'overfitting. No threshold tuning or model selection used test outcomes. '
              'No model was automatically substituted for previous checkpoints.','',
              'Reproducible code, split and capture audit: `experiments/varied-delay-20261207/`. '
              'Weights, manifests, locked selection, predictions, class/noise confusion and '
              'metrics: `artifacts/experiments/varied-delay-20261207/`. '
              'All earlier data/checkpoints are preserved. No blog changes.','']
    target=ROOT/'docs/results-varied-delay-2026-12-07.md'
    if target.exists(): raise FileExistsError(target)
    target.write_text('\n'.join(lines))
    print(target)


if __name__ == '__main__': main()
