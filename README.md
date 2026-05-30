# MakanPredict — is this shop charging a fair price?

**A machine-learning model that looks at a Malaysian food item and predicts whether it's priced
_budget_, _fair_, or _premium_ for where it's sold — and explains the reason behind every call.**

Trained on **191,904 real price records** from the Malaysian government's official price tracker
(DOSM PriceCatcher): 273 products across 2,130 shops in all 16 states.

---

## See it in action

The clearest way to understand the model is to watch the **same product** get judged differently
depending on the shop:

```python
from src.predict import predict_price_tier

# The exact same chicken, in two different places:

predict_price_tier({"item": "AYAM BERSIH - STANDARD", "premise_type": "Pasar Basah", "state": "Sabah"})
#  → "premium"  (pricier than usual)  — 78% confident

predict_price_tier({"item": "AYAM BERSIH - STANDARD", "premise_type": "Hypermarket", "state": "Kedah"})
#  → "fair"     (about the normal price)
```

Same chicken — but a **wet market in Sabah** (East Malaysia, where things cost more) is flagged
**premium**, while a **hypermarket in Kedah** (a cheaper state) comes out **fair**. The model has
learned that *where* you shop matters as much as *what* you buy.

---

## What it does, in plain English

Prices for the *same* grocery item vary a lot across Malaysia — a kilo of chicken or a bag of rice
can cost noticeably more at a small-town wet market than at a big-city hypermarket. MakanPredict
learns these patterns from real government price data and, for any **item + shop type + state**,
answers one simple question:

> **"Is this priced cheaply, about normally, or expensively — compared to what this item usually
> costs across the country?"**

And it doesn't just give a verdict — it **shows the reasons** behind every prediction (see
[How it explains itself](#how-it-explains-itself)).

### At a glance

| | |
|---|---|
| **Real data** | 191,904 price records · 273 products · 2,130 shops · 16 states (May 2026) |
| **What it predicts** | one of three price tiers: `budget` / `fair` / `premium` |
| **Best model** | XGBoost — **~75% accurate** (weighted F1 0.739) |
| **Explains itself** | yes — every prediction is broken down with SHAP |
| **Built with** | Python, pandas, scikit-learn, XGBoost, SHAP |

---

## The story: how a dead end became the best part of the project

I originally set out to predict the price of cooked *hawker dishes* (nasi lemak, char kuetiau,
teh tarik). But when I went to get real data, I hit a wall: **Malaysia's open price data doesn't
actually publish cooked-food prices — only groceries.** I verified this carefully (checking five
years of data, the entire 285-dataset national catalogue, plus Kaggle and other sources) before
concluding that cooked-dish prices simply aren't publicly available.

Rather than fake it with made-up numbers, I **reframed the project around the real data that does
exist** — grocery prices — and kept everything honest. Recognising when the original plan won't
work, and adapting instead of cutting corners, is a big part of real-world data science.

---

## How well does it work?

In plain terms: the model **correctly sorts about 3 out of 4 items** (74.6% accuracy) into the
right price bracket — a large jump over the **48%** you'd get by lazily guessing "fair" every
time.

For technical readers, the headline metric is **weighted F1 = 0.739** (an accuracy-style score
that stays honest even when one category — here, "fair" — is far more common than the others):

| Model | Test weighted F1 |
|---|---|
| Logistic Regression | 0.676 |
| Random Forest | 0.728 |
| **XGBoost** (selected) | **0.739** |
| *naive "always guess fair" baseline* | *0.484* |

<p align="center">
  <img src="reports/figures/model_comparison.png" width="420">
  <img src="reports/figures/confusion_matrix.png" width="380">
</p>

The confusion matrix (right) shows the model rarely makes *big* mistakes — it almost never calls a
cheap item "expensive" or vice-versa. Most of its misses sit on the fuzzy line between "fair" and
the other two tiers.

> **An honest note on the score.** My stretch goal was 0.78; I reached **0.739** and chose to stop
> there. I made every *legitimate* improvement, but a real ceiling exists: some price variation is
> just one shop's quirky pricing that *no* amount of context can predict. Pushing higher would
> have meant "cheating" — secretly feeding the model the very price it's supposed to judge. I'd
> rather report an honest 0.74 than a misleading 0.80, and the project says so openly.

---

## How it explains itself

A model you can't question is hard to trust. MakanPredict uses **SHAP** — a standard technique
that reveals, for *every* prediction, exactly which factors pushed it toward `budget`, `fair`, or
`premium`. The model is not a black box.

<p align="center"><img src="reports/figures/shap_summary_beeswarm.png" width="640"></p>

Read like a human shopper, the model flags an item as **premium (expensive)** when:
- the item's price tends to **swing a lot** from shop to shop,
- it's sold in a **pricey district or state**,
- it's in **East Malaysia or a federal territory** (Sabah, Sarawak, KL, Putrajaya).

…and it leans **budget (cheap)** for big **hypermarkets**. These line up with real Malaysian
cost-of-living patterns — a sign the model learned something genuine, not random noise.

<p align="center">
  <img src="reports/figures/shap_bar_mean.png" width="420">
  <img src="reports/figures/shap_waterfall_example.png" width="420">
</p>

*Left: which factors matter most overall. Right: a single "premium" prediction taken apart piece
by piece.*

---

## What this project demonstrates

- **Real-world data judgment** — sourced, vetted, and pivoted around the genuine limits of public
  data instead of reaching for synthetic shortcuts.
- **A full ML pipeline, end to end** — raw download → cleaning & labelling → feature engineering →
  model comparison → a saved, reusable model.
- **Sound model selection** — three models compared (Logistic Regression, Random Forest, XGBoost)
  on a metric chosen to fit the data, not just raw accuracy.
- **Leak-free modelling** — careful never to let the model "peek" at the answer, a common and
  subtle mistake that inflates results.
- **Explainable AI** — every prediction is broken down with SHAP.
- **Production-minded engineering** — modular code, a clean `predict()` interface, automated
  tests, and a saved model ready to be served by an API.

---

## Run it yourself

```bash
pip install -r requirements.txt

python -m src.download_data --months 2026-05   # fetch the real government data
python -m src.make_dataset                      # clean it and label each price
python -m src.train                             # train + evaluate the model
python -m src.predict                           # try three worked examples
pytest -q                                       # run the test suite (10 tests)
```

Two notebooks walk through the analysis visually:
[`01_eda.ipynb`](notebooks/01_eda.ipynb) (exploring the data) and
[`03_modelling.ipynb`](notebooks/03_modelling.ipynb) (comparing models + SHAP).

---

## Under the hood (for the technically curious)

- **The label.** Each price is compared to that item's **national median**: below `0.90×` =
  `budget`, `0.90–1.10×` = `fair`, above `1.10×` = `premium`. So "premium" means *this shop charges
  more than usual for this exact item* — not that the item is intrinsically expensive.

  | Tier | Rule | Share of data |
  |---|---|---|
  | `budget` | price `< 0.90×` national median | 17.8% |
  | `fair` | `0.90×–1.10×` national median | 62.7% |
  | `premium` | price `> 1.10×` national median | 19.5% |

- **The features** describe only the *context* of a sale — item category, unit, store type,
  state/district — plus engineered "how pricey is this location / this item usually" signals. All
  feature logic lives in one place ([`src/features.py`](src/features.py)).
- **No data leakage.** The raw price (which *defines* the label) is never used as a feature, and
  the location price-level signals are learned from the training data only, then applied to the
  test/live data — so the reported score reflects genuine generalisation, not memorisation.
- **Reproducible.** Fixed random seed, stratified 80/20 split, 10 automated tests.

```
makanpredict/
├── data/
│   ├── raw/            # government source files (re-downloadable)
│   └── processed/      # cleaned, labelled dataset
├── models/             # the trained model (re-creatable via training)
├── notebooks/          # 01_eda, 03_modelling
├── src/                # download_data, data_loader, features, make_dataset, train, predict
├── tests/              # automated tests
└── reports/figures/    # all charts (EDA, results, SHAP)
```

---

## Honest limitations

- **One month of data** (May 2026) — more months would allow seasonal/time-based features.
- **The tier cut-off** (±10% around the median) is a deliberate choice that shapes the class sizes.
- **Grocery prices, not cooked dishes** — the only real Malaysian food-price data openly available.
- **A genuine accuracy ceiling** (~0.74) — the model captures systematic store-type and location
  effects, but not the random, shop-by-shop pricing quirks that no context can explain.

---

## Tech stack, data & what's next

**Built with:** Python 3.10+ · pandas · numpy · scikit-learn · **XGBoost** · **SHAP** · matplotlib
· seaborn · joblib.

**Data:** DOSM PriceCatcher, via [OpenDOSM](https://open.dosm.gov.my/data-catalogue/pricecatcher)
/ [data.gov.my](https://data.gov.my) — licensed CC BY 4.0.

**What's next:** the saved model (`models/price_classifier.pkl`) bundles everything needed for
inference, so a follow-up project can serve it as a live web API (FastAPI) with no retraining.
