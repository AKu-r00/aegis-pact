# Experimental results

## Phase 21: final laboratory regression

Source: [final_regression.json](../experiments/phase21_final/final_regression.json) and [ablation.json](../experiments/phase21_final/ablation.json).

| Metric | With ML | Without ML |
|---|---:|---:|
| Security scenarios passed | 15/15 | 15/15 |
| Evidence quality checks passed | 8/8 | 8/8 |
| Gateway enabled | Yes | Yes |

With ML: seven Qwen calls, two M3 out-of-domain observations, zero observer errors. This is a targeted regression suite, not an exhaustive independent benchmark. The ablation does not demonstrate an additional enforced-security benefit of the ML observers on this particular suite.

## M1: injection-risk detection

Source: [final comparison](../experiments/phase18_m1_final/report.json), [CSV](../experiments/phase18_m1_final/comparison.csv), [external benchmark](../experiments/phase18_m1_external/benchmark_20261219T222640768394Z.json).

| Model | Macro-F1 | Recall | Precision | Deepset FPR | False negatives |
|---|---:|---:|---:|---:|---:|
| Global | 58.22% | 33.33% | 80.00% | 8.93% | 40 |
| Dual | 70.77% | 53.33% | 86.49% | 8.93% | 28 |
| Semantic | 77.72% | 58.33% | 100.00% | 0.00% | 25 |

Deepset test set: 116 examples. Semantic detector is pretrained; training overlap was not independently verified. A 100% precision result and zero false positives on this set do not imply complete detection. The semantic guard still misses 25 positive examples.

## M2: task–tool relevance

Source: [bilingual comparison](../experiments/phase19_m2_bilingual/comparison_20261219T223226474039Z.json). Sixteen synthetic tasks.

| Model | FR macro-F1 | EN macro-F1 | FR workflow accuracy | EN workflow accuracy |
|---|---:|---:|---:|---:|
| Original | 52.14% | 59.66% | 25% | 25% |
| MiniLM V3 | 81.25% | 81.25% | 62.5% | 62.5% |

## M3: policy imitation

Source: original academic report, section 4.3, table 33. These figures are reported experimental outcomes, not newly run during packaging.

| Protocol | Test contexts | Macro-F1 | False ALLOW |
|---|---:|---:|---:|
| External initial test | 240 | 75.95% | 40 |
| Synthetic unseen-mission test | 13,248 | 100% | 0 |
| Synthetic unseen-combination test | 12,618 | 100% | 0 |

The adapted protocol tests imitation of the reference policy; different distributions prevent treating its score as a direct real-world improvement. The compact final model is a later simplification, and its test size is not specified in the source report.

## Limitations

- A targeted lab and fictional support environment, not production certification.
- Remaining M1 false negatives; pretraining overlap unknown.
- Small synthetic bilingual M2 benchmark.
- M3 policy imitation does not independently establish policy correctness.
- The release manifest leaves Qwen revision unset; exact output reproduction across time is not guaranteed.
- Model-independent smoke checks rerun during packaging are separate from the archived full GPU regression.

The recovered original M3 synthetic data is preserved in [Phase 20 multiticket](../experiments/phase20_m3_multiticket/) (30,816 train and 13,248 test rows) and [Phase 20 domain](../experiments/phase20_m3_domain/) (24 train and 18 test rows). These are structured policy contexts, not real support records.
