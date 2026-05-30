# MakanPredict

Flags whether a Malaysian grocery item is priced **budget**, **fair**, or **premium** for where it's sold — using 191,904 real government price records — and explains every prediction with SHAP.

![Python](https://img.shields.io/badge/python-3.10+-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6-orange) ![XGBoost](https://img.shields.io/badge/XGBoost-3.2-brightgreen) ![License: MIT](https://img.shields.io/badge/License-MIT-yellow)

---

You're standing in a pasar in Kota Kinabalu holding a kilo of chicken. Is RM12 normal here, or are you about to overpay? Back in Alor Setar it felt cheaper. The "right" price depends on *what* you're buying, the *kind of shop*, and *which state* you're in — and no price tag tells you that. MakanPredict learns those patterns from real government price data and, given just an item, a shop type, and a state, predicts whether the price will land budget, fair, or premium — and shows the reasons.

## Try it

```python
from src.predict import predict_price_tier

# Holland potatoes at a hypermarket in Kedah (a low-cost state)
predict_price_tier({"item": "UBI KENTANG HOLLAND", "premise_type": "Hypermarket", "state": "Kedah"})
# {'prediction': 'budget',
#  'confidence': 0.906,
#  'probabilities': {'budget': 0.906, 'fair': 0.061, 'premium': 0.033}}

# Chicken at a wet market in Sabah (East Malaysia, higher cost of living)
predict_price_tier({"item": "AYAM BERSIH - STANDARD", "premise_type": "Pasar Basah", "state": "Sabah"})
# {'prediction': 'premium',
#  'confidence': 0.778,
#  'probabilities': {'budget': 0.034, 'fair': 0.189, 'premium': 0.778}}
```

The price is never passed in — it's what *defines* the tiers, so the model predicts the expected tier from context alone (item, shop type, state).

## Results

| Metric | Value |
|---|---|
| Best model | XGBoost |
| Weighted F1 (test) | 0.739 |
| Accuracy (test) | 0.746 |
| Majority-class baseline | 0.484 weighted F1 |
| Dataset size | 191,904 store-item price records |
| States covered | 16 (Kedah, Pulau Pinang, KL, Selangor, Johor, Sabah, Sarawak, …) |
| Grocery categories | 33 |
| Shops / premises | 2,130 |
| Features | 10 (5 categorical, 5 engineered numeric) |
| Train / test split | 80 / 20, stratified, `random_state=42` |
| SHAP plots | 3 (beeswarm, mean-importance, waterfall) |
| Tests | 10 passing |

## How it works

```
DOSM PriceCatcher      download_data.py     data_loader.py      features.py        train.py            price_classifier.pkl     predict.py
(open gov. data)  ──►  fetch raw files  ──► clean + join   ──►  label each     ──► compare 3      ──►  pipeline + feature   ──► one item →
                                            filter to food       price + build      models, save         reference + catalog      {budget|fair|premium}
                                            5 item groups        10 features        the winner
```

Each price is labelled by comparing it to **that item's national median**: below `0.90×` is `budget`, within `0.90–1.10×` is `fair`, above `1.10×` is `premium`. The headline metric is **weighted F1, not accuracy**, because `fair` is 63% of the data — a model that always guesses `fair` would look 63% accurate but catch none of the prices that are actually off. The raw price is **excluded from the features** because it defines the label; feeding it in would be circular. The standout engineered feature is `item_price_dispersion` — how widely an item's price swings nationwide — which lets the model tell a stable, price-controlled cooking oil apart from a volatile fresh vegetable. The location "price-level" features are fitted on the **training split only**, then mapped onto the test set, so the 0.739 reflects real generalisation rather than memorisation.

## Features

All ten live in `FEATURE_COLUMNS` in [`src/features.py`](src/features.py).

| Feature | Type | What it captures |
|---|---|---|
| `item_category` | categorical | food type (e.g. `SAYUR-SAYURAN` vegetables, `AYAM` chicken) — categories differ in how much their prices swing |
| `item_group` | categorical | broad grouping: fresh, dry, packaged, beverages, dairy/baby |
| `unit` | categorical | sold-by unit (`1kg`, `1 ekor`, `220ml`) — a proxy for product type and packaging |
| `premise_type` | categorical | shop format: Hypermarket, Supermarket, Pasar Mini, Kedai Runcit, Pasar Basah (wet market) |
| `state` | categorical | which of 16 states/territories — encodes regional cost of living |
| `item_median_price` | numeric (RM) | the item's typical national price — the reference the tier is measured against |
| `item_price_dispersion` | numeric | how widely the item's price varies across shops — volatile items land budget/premium more often |
| `premise_type_price_level` | numeric | how pricey that shop format usually is vs the norm (wet markets > hypermarkets) |
| `state_price_level` | numeric | how pricey that state usually is (Sabah/Sarawak > Kedah/Perak) |
| `district_price_level` | numeric | finer local price level within the state (166 districts) |

## Model comparison

Three models, same 80/20 split, same features:

| Model | Weighted F1 | Precision (macro) | Recall (macro) | Training time |
|---|---|---|---|---|
| Logistic Regression | 0.679 | 0.599 | 0.555 | ~6s |
| Random Forest | 0.732 | 0.682 | 0.629 | ~30s |
| **XGBoost** ✅ | **0.739** | **0.687** | **0.645** | ~11s |

XGBoost won on weighted F1 (0.739 vs Random Forest's 0.732) **and** on macro recall (0.645), which matters most here because `budget` and `premium` are the rare, useful classes — recall on them is what makes the model worth running. It also trains in ~11 seconds, roughly a third of Random Forest's time for the same accuracy.

## Explainability (SHAP)

A price flag people can't question is a price flag they won't trust, so every prediction is decomposed with SHAP.

![SHAP summary](reports/figures/shap_summary_beeswarm.png)

The top three signals for a `premium` call read like a Malaysian shopper's intuition: **`item_price_dispersion`** (items whose prices swing a lot nationwide are the ones that end up flagged), **`district_price_level` / `state_price_level`** (expensive areas push prices up), and **East Malaysia / federal-territory states** specifically — Sabah, Sarawak, KL, Putrajaya light up red. The model leans `budget` for **hypermarkets**, which undercut smaller shops. These match real cost-of-living patterns, which is the sign it learned signal, not noise.

![SHAP waterfall](reports/figures/shap_waterfall_example.png)

For one egg (`TELUR`) listing at a wet market in **Sarawak** that the model called `premium`, the waterfall shows the Sarawak location contributing the largest upward push, with the item's price volatility adding more, and a couple of unit features nudging the other way. In plain terms: it's flagged premium mostly because it's East Malaysia, where groceries genuinely cost more — not a black-box guess.

## Project structure

```
makanpredict/
├── src/
│   ├── download_data.py     # fetch raw DOSM PriceCatcher files
│   ├── data_loader.py       # load, validate, join lookups, filter to food, aggregate to monthly store-item prices
│   ├── features.py          # label each price (budget/fair/premium) + build the 10 model features
│   ├── make_dataset.py      # run loader + features → data/processed/
│   ├── train.py             # compare 3 models, evaluate, save the winner
│   └── predict.py           # predict_price_tier(dict) → result dict  (imported by the API project)
├── notebooks/
│   ├── 01_eda.ipynb         # tier distribution, price spread by shop type & state, signal strength
│   └── 03_modelling.ipynb   # model comparison + SHAP
├── tests/
│   ├── test_features.py     # label thresholds, feature schema, no-leakage, unseen-value handling
│   └── test_predict.py      # output shape, missing-field errors, context changes the prediction
├── data/
│   ├── raw/                 # DOSM source files (git-ignored; re-fetch with download_data.py)
│   └── processed/           # foodprice_clean.parquet (191,904 rows) + a 25k sample CSV
├── models/
│   └── price_classifier.pkl # trained pipeline + feature reference + item catalog (git-ignored)
├── reports/figures/         # EDA, confusion-matrix and SHAP PNGs
├── requirements.txt
└── README.md
```

## Quick start

**1. Clone** — the cleaned, labelled dataset ships in the repo, so you can train straight away.
```bash
git clone https://github.com/alfredwj24/makanpredict.git
cd makanpredict
```

**2. Install** — pandas, scikit-learn, xgboost, shap and five others.
```bash
pip install -r requirements.txt
```

**3. Train** — compares the three models on all 191,904 rows and saves the winner. Prints the metrics; expect weighted F1 ≈ 0.739.
```bash
python -m src.train --data data/processed/foodprice_clean.parquet
```

**4. Predict** — runs three worked examples through the saved model and prints the result dicts.
```bash
python -m src.predict
```

Run the tests:
```bash
pytest -q
# 10 passed
```

## Data

### Schema (after joining the three raw DOSM tables)

| Column | Type | Example | Why it matters for pricing |
|---|---|---|---|
| `date` | date | `2026-05-15` | when the price was recorded (one month of data) |
| `item` | string | `AYAM BERSIH - STANDARD` | the exact product (273 of them) |
| `item_category` | string | `AYAM` | food type; categories vary in how much their prices swing |
| `item_group` | string | `BARANGAN SEGAR` | fresh / dry / packaged / beverage / dairy grouping |
| `unit` | string | `1kg` | sold-by unit; proxies product type and packaging |
| `price` | float (RM) | `9.50` | the recorded price — sets the tier label, never a model input |
| `premise_type` | string | `Pasar Basah` | shop format; wet markets price differently from hypermarkets |
| `state` | string | `Sabah` | regional cost of living |
| `district` | string | `Kota Kinabalu` | finer location (166 districts) |

### Collection

Pulled straight from [DOSM PriceCatcher](https://open.dosm.gov.my/data-catalogue/pricecatcher) (open government data, CC BY 4.0) — the May 2026 release, ~2.6 million daily price readings. I kept the five edible item groups, joined the item and premise lookup tables, and aggregated the daily readings into one monthly price per (shop, item), giving 191,904 rows. Non-positive prices and rows missing a shop type or state were dropped. A single month is a deliberate scope choice for a portfolio build; `data_loader.py` already accepts multiple months, so widening the window is a one-flag change.

## Known limitations

- **One month of data (May 2026).** No view of seasonal swings like festive demand or monsoon produce. *In production:* ingest a rolling 12-month window — `download_data.py` already takes a `--months` list — and add seasonality features.
- **Flat ±10% tier boundary.** A single band around the median treats a volatile fresh vegetable and a price-controlled cooking oil identically. *In production:* set per-category bands so the cut-offs match each item's natural spread.
- **Groceries, not cooked food.** Malaysia's open data doesn't publish hawker-dish prices, so the model can't price a plate of nasi goreng. *In production:* add a cooked-food price feed (e.g. a POS partner) and a dish branch in the pipeline.
- **A store-level noise ceiling (~0.74 weighted F1).** The model reads shop-type and location effects but not one outlet's private promotions or loyalty pricing. *In production:* join per-store price history so it can learn each shop's quirks.

## Connection to MakanPredict API

Training saves one file — `models/price_classifier.pkl` — bundling the fitted pipeline, the feature reference, and the item catalog. The **MakanPredict API** (a separate FastAPI project) imports `predict_price_tier` from `src/predict.py` and loads that `.pkl` once at startup, then answers many requests from memory. The model is built here, offline and once; it's served there, online and often. Train once, serve many — the `.pkl` is the contract between the two projects.

## Tech stack

- **Data** — pandas, numpy, pyarrow
- **Modelling** — scikit-learn, xgboost
- **Explainability** — shap
- **Visualisation** — matplotlib, seaborn
- **Serialisation** — joblib
- **Testing** — pytest

## Common interview questions about this project

**Why weighted F1 and not accuracy?**
The classes are imbalanced — 63% of rows are `fair`. A model that blindly predicts `fair` scores 63% accuracy but is useless, and its weighted F1 is only 0.48. Weighted F1 averages the per-class F1 scores by how common each class is, so the model has to get the rarer `budget` and `premium` cases right to score well. Those are exactly the cases I care about — the prices that are off, not the ones that are normal.

**What is data leakage and how did you prevent it?**
Leakage is when a feature secretly carries the answer, so the test score looks great but the model flops in production. The obvious trap here is the price itself: the tier is *defined* by comparing price to the item's median, so if I fed price in, the model would just redo the arithmetic. I dropped it. The subtler trap is the location "price-level" features — I compute those from the data, so I fit them on the training split only and map them onto the test rows, never letting test data leak in. The 0.739 is on data the model never saw while fitting.

**What does the SHAP waterfall plot tell you?**
It breaks a single prediction into the exact contribution of each feature. For one egg listing at a wet market in Sarawak that came out `premium`, the waterfall showed the Sarawak location pushing it up the most, the item's price volatility adding more, and a couple of unit features pulling down slightly. So I can answer *why*, not just *what* — "premium mainly because it's East Malaysia, where groceries cost more." That's what turns a number into something a user trusts.

**How would you retrain it if prices change next year?**
One command per stage. Run `download_data.py` for the new months, `make_dataset.py` to clean and re-label — the tiers recompute automatically because they're relative to each item's *current* national median, so inflation doesn't break the labels — then `train.py` to refit and save a new `.pkl`. With several years of data I'd also add month/seasonality features. The code doesn't change; it's just fresh data through the same stages.

**How does this connect to the API project?**
`train.py` saves everything inference needs into one `.pkl`: the pipeline, the fitted feature reference, and the item catalog. The FastAPI project imports `predict_price_tier` and loads that file once at startup, then serves predictions from memory. The heavy work happens here, offline and once; the API just maps a JSON request to a dict response. Train once, serve many.

## License

MIT — see [LICENSE](LICENSE). Price data © DOSM, licensed CC BY 4.0.
