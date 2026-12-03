# egofraud

A reproduction of [Kodate et al., *Detecting problematic transactions in a consumer-to-consumer e-commerce network*](https://link.springer.com/article/10.1007/s41109-020-00330-x) (Applied Network Science, 2020) on public data.

The paper flags fraudulent Mercari users with a random forest on 12 features computed only from each user's **ego network**: their own trades plus the trades among their trading partners. Mercari's data is private, so this repo runs the same pipeline on the SNAP [Bitcoin OTC](https://snap.stanford.edu/data/soc-sign-bitcoin-otc.html) and [Bitcoin Alpha](https://snap.stanford.edu/data/soc-sign-bitcoin-alpha.html) trust networks (Kumar et al., ICDM 2016). Users on those platforms rate the people they trade with, from −10 to +10.

Python 3.10+, CPU only.

## Headline numbers

| ROC AUC | Paper (Mercari, Table 2) | OTC | Alpha |
|---|---|---|---|
| 12 features, random split | 0.962–0.981 | 0.866 | 0.859 |
| 9 features (no neighbour-to-neighbour edges) | 0.951–0.973 | 0.856 | 0.852 |
| 12 features, graph from earlier ratings, label from later ones | not tested | 0.687 | 0.595 |
| 12 + 6 extra features, same temporal split | not tested | 0.704 | 0.651 |
| Tested on this platform, trained on the other | not tested | 0.861 | 0.874 |

The paper's pattern holds: `s/k` is the most important feature, and dropping the triangle features costs little. The absolute AUC is lower, and it falls to 0.60–0.69 when labels come from later ratings.

## High-level design

```mermaid
flowchart TD
    RAW[(SNAP csv<br/>rater, ratee, score, time)] --> LOAD[data.load]
    LOAD --> LAB[label_users<br/>sign of ratings received]
    LOAD --> G[build_graph<br/>unsigned DiGraph, weight = count]
    G --> IX[node_indices<br/>8 local indices per user]
    IX --> F12[to_features<br/>12 paper features, -1 if undefined]
    G --> EX[extra_features<br/>neighbour degree + account timing]
    LOAD --> EX
    LAB --> P
    F12 --> P[protocol.evaluate<br/>stratified 75/25 split<br/>under-sample normals in train only<br/>RF paper model or baselines<br/>x100 repeats]
    EX --> P
    F12 --> TR[protocol.fit_eval_fixed<br/>train on one platform, test on the other]
    P --> M[ROC AUC, PR AUC, precision at top 10%<br/>permutation importance]
    TR --> M
    M --> OUT[(results/tables.md<br/>results/results.json)]
    LOAD -. temporal split .-> T[ratings before cutoff -> graph<br/>ratings after cutoff -> label]
    T --> G
    T --> LAB
```

Rating signs are used only for labels. The features see an unsigned graph, just as the paper's features see transactions without knowing which ones were problematic. The random forest (300 trees) is tuned once per dataset, with a 10-fold grid search on the 12-feature random split. Every other experiment reuses those settings.

### Mapping the paper onto the Bitcoin data

| Paper (Mercari) | Here (Bitcoin OTC / Alpha) |
|---|---|
| Node = user | Node = user |
| Edge seller → buyer, weight = number of trades | Edge rater → ratee, weight = number of ratings |
| Fraudulent = sold at least one problematic item (platform-labelled) | Fraudulent = mean received rating < 0 |
| Normal = randomly sampled user | Normal = every received rating > 0 |
| Sell probability `SP = k_out / (k_in + k_out)` | Same formula, over rating links instead of sales |
| 999 normal + 416–469 seeds per fraud type (Table 1) | All labelled users (normal / fraud): OTC 4,604 / 814, Alpha 3,124 / 278 |

Both classes use the same minimum number of received ratings (1 by default). An asymmetric rule, for example "fraud needs ≥ 3 ratings", would hand the model `k = 1` as a free signal.

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -e .
.venv/bin/python -m egofraud.download                  # 0.5 MB from SNAP
.venv/bin/python -m unittest discover -s tests         # 11 feature tests
.venv/bin/python experiments/run_all.py --quick        # 10 repeats, ~5 min
.venv/bin/python experiments/run_all.py                # 100 repeats, ~25 min -> results/
.venv/bin/python experiments/plot_descriptive.py       # -> docs/descriptive_*.png
```

## Results

Full tables, with standard deviations and permutation importances, are in [results/tables.md](results/tables.md). E1, E4 and E5 average 100 random splits. E2 and the E3 baselines average 33. E6 averages 33 under-sampling seeds.

**Paper replication (E1).** ROC AUC / PR AUC / precision in the top 10%:

| | OTC | Alpha |
|---|---|---|
| 12 features | 0.866 / 0.576 / 0.65 | 0.859 / 0.409 / 0.39 |
| 9 features (no triangles) | 0.856 / 0.511 / 0.62 | 0.852 / 0.381 / 0.38 |
| 10 features, users with k ≥ 2 | 0.874 / 0.674 / 0.75 | 0.860 / 0.478 / 0.49 |
| 7 features, users with k ≥ 2 | 0.861 / 0.598 / 0.67 | 0.852 / 0.442 / 0.46 |

Base rates are 15% fraud on OTC and 8% on Alpha, so precision in the top 10% is 4–5× chance.

**What separates the classes** (OTC; Alpha is similar):

| | normal | fraudulent |
|---|---|---|
| never rated anyone back (`k_out = 0`) | 15.7% | 40.2% |
| median `s/k` | 2.0 | 1.125 |
| `k = 1` | 44.0% | 26.3% |
| cycle probability = 0 (users with a triangle) | 9.1% | 35.1% |

![OTC distributions](docs/descriptive_otc.png)

**Baselines (E3), OTC ROC AUC:** RF on raw degrees (`k`, `k_in`, `k_out`) 0.838 · logistic regression 0.855 · gradient boosting 0.855 · paper's RF 0.866. The engineered features add 0.03 ROC AUC and 0.13 PR AUC over raw degrees.

**Label strictness (E2), OTC:** requiring ≥ 5 received ratings for both classes raises ROC AUC to 0.897 and precision in the top 10% to 0.89. The base rate also rises, to 24%.

## What I learned

1. **On this data `s/k` measures reciprocity.** Each pair rates each other at most once in each direction, so `s/k = 1 + share of partners who rated back`. Normal traders rate each other mutually (median 2.0). People flagged as fraudulent get rated by victims and rarely rate back (median 1.125). That one feature carries most of the model, as in the paper.
2. **The weighted features are redundant here.** With one rating per direction, `WSP` equals `SP` for every user, and `s_out = 1` equals `k_out = 1`. Three of the 12 features add nothing on Bitcoin. They can only differ where pairs trade repeatedly.
3. **The random-split AUC is optimistic.** The ratings that define the label are also edges in the graph. Building the graph from the first 60% of ratings and taking labels from later ones drops ROC AUC from 0.866 to 0.687 on OTC and from 0.859 to 0.595 on Alpha. That temporal test also uses a different, smaller set of users. The paper's labels come from a separate moderation process, so it should not have this leak.
4. **The extra features look better on a random split.** Adding neighbour-degree and account-timing features lifts random-split ROC AUC by 0.046 on OTC. But the timing features include the label ratings' timestamps, and on the temporal split the gain shrinks to 0.017. On Alpha the gain grows from 0.028 to 0.056, and `age_days` becomes the top feature.
5. **The features transfer between the two platforms.** OTC → Alpha scores 0.874, against 0.859 in-domain. Alpha → OTC scores 0.861, against 0.866. The paper left other platforms as an open question. These two are similar Bitcoin markets, so this is a weak test of that question.
6. **The gap to the paper probably comes from who gets labelled.** On Mercari, 59% of normal users had `k = 1` versus ≤ 2% of fraudulent users (paper Table 1), which makes `k = 1` an easy split. Here it is 44% vs 26%, because one victim's negative rating is enough to label someone. Dropping `k = 1` users (the paper's Table 3 setting) changes little here, 0.874 vs 0.866, which fits that explanation.
7. **The triangle features help a little.** They add about 0.01 ROC AUC and 0.065 PR AUC on OTC, and they are the only features that need edges between neighbours. Without them the model keeps 99% of its ROC AUC and 89–93% of its PR AUC.

## Layout

```
src/egofraud/
  data.py          load SNAP csv, label users, temporal split
  features.py      8 local indices, 12 paper features, 6 extra features
  protocol.py      under-sampled RF protocol, grid search, P@10%, transfer eval
  download.py      fetch the two datasets
experiments/
  run_all.py       E1-E6 -> results/results.json, results/tables.md
  plot_descriptive.py
tests/test_features.py   every directed-triangle pattern from the paper's Fig. 2, plus toy graphs
results/          committed output of the full run
docs/             distribution plots
```

## Limitations

- A Bitcoin rating stands in for a transaction, and a negative average rating stands in for a moderation label. Neither is the same as Mercari's data.
- There are no fraud *types* (fictive item, weapons and so on), so the paper's per-type comparison isn't reproduced.
- The temporal test sets are small (706 OTC users, 475 Alpha users), so those AUCs vary by about ±0.04–0.06.
- Hyper-parameters tuned on the 12-feature random split are reused for the temporal, extra-feature and k ≥ 2 runs.

Data: [SNAP](https://snap.stanford.edu/data/) Bitcoin OTC and Alpha networks. S. Kumar, F. Spezzano, V.S. Subrahmanian, C. Faloutsos, *Edge Weight Prediction in Weighted Signed Networks*, ICDM 2016.
