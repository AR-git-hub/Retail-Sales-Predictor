import pandas as pd
import numpy as np
import lightgbm as lgb
import json

LOG = open('_exp5_log.txt', 'w', encoding='utf-8', buffering=1)

def log(msg):
    print(msg, flush=True)
    LOG.write(msg + '\n')
    LOG.flush()

def save(obj, path='_experiment5_results.json'):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

# ── Load & rename ─────────────────────────────────────────────────────────────
log("Loading data...")
df = pd.read_csv('train.csv', encoding='utf-8')
df['period'] = (df['Год'] - 2023) * 12 + df['Месяц']

RENAME = {
    'Год': 'god', 'Месяц': 'mesyac',
    'Среднее количество промо товаров в чеке':   'promo',
    'Среднее количество товаров в чеке':         'cheque_items',
    'Среднее количество отмен':                  'cancellations',
    'Рабочие часы в день':                       'hours',
    'Дата открытия, категориальный':             'open_date_cat',
    'Торговая площадь, категориальный':          'area_cat',
    'Населенный пункт':                          'city',
    'Регион':                                    'region',
    'Численность населения':                     'population',
    'Количество домохозяйств':                   'households',
    'Трафик пеший, в час':                       'traffic_foot',
    'Трафик авто, в час':                        'traffic_car',
    'Маркетплейсы, доставки, постаматы (100 м)': 'marketplaces_100m',
    'Медицинские уч. и аптеки (300 м)':          'medical_300m',
    'Школы (300 м)':                             'schools_300m',
    'Остановки (300 м)':                         'stops_300m',
    'Продуктовые магазины (500 м)':              'grocery_500m',
    'Пятерочки (500 м)':                         'pyat_500m',
    'Количество касс':                           'cashiers',
    'Флаг алкогольной лицензии':                 'alcohol_flag',
    'РТО':                                       'rto',
}
df = df.rename(columns=RENAME)
df = df.sort_values(['new_id', 'period']).reset_index(drop=True)
log(f"Loaded: {df.shape}")

# ── Features (config 0, no dropna) ────────────────────────────────────────────
log("Building features...")
g = df.groupby('new_id')
df['lag_1']  = g['rto'].shift(1)
df['lag_2']  = g['rto'].shift(2)
df['lag_3']  = g['rto'].shift(3)
df['lag_6']  = g['rto'].shift(6)
df['rolling_mean_3'] = g['lag_1'].transform(lambda x: x.rolling(3).mean())
df['rolling_mean_6'] = g['lag_1'].transform(lambda x: x.rolling(6).mean())
df['promo_lag_1']         = g['promo'].shift(1)
df['cheque_items_lag_1']  = g['cheque_items'].shift(1)
df['cancellations_lag_1'] = g['cancellations'].shift(1)
df['hours_lag_1']         = g['hours'].shift(1)

cat_features = ['mesyac', 'new_id', 'open_date_cat', 'area_cat', 'region']
for c in cat_features:
    df[c] = df[c].astype('category')

BASE_LAG = ['lag_1','lag_2','lag_3','lag_6','rolling_mean_3','rolling_mean_6',
            'promo_lag_1','cheque_items_lag_1','cancellations_lag_1','hours_lag_1']
BASE_CAT = ['mesyac','new_id','open_date_cat','area_cat','region']
BASE_NUM = ['population','households','traffic_foot','traffic_car',
            'marketplaces_100m','medical_300m','schools_300m','stops_300m',
            'grocery_500m','pyat_500m','cashiers','alcohol_flag']
ALL_FEATURES = BASE_LAG + BASE_CAT + BASE_NUM
log("Features done.")

# ── Folds ─────────────────────────────────────────────────────────────────────
folds = [
    ('S', 14, 15),
    ('A', 23, 24),
    ('B', 24, 25),
    ('C', 25, 26),
]

BASE_PARAMS = dict(
    num_leaves=63, learning_rate=0.05, n_estimators=2000,
    min_child_samples=50, feature_fraction=0.8,
    bagging_fraction=0.8, bagging_freq=5,
    verbose=-1, random_state=42,
)

def mape_overall(y_true, y_pred):
    return float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)

def mape_tail(y_true, y_pred, pct=99):
    """MAPE on worst 1% stores by APE."""
    ape = np.abs(y_pred - y_true) / y_true
    threshold = np.percentile(ape, pct)
    mask = ape >= threshold
    if mask.sum() == 0:
        return float('nan')
    return float(np.mean(ape[mask]) * 100)

results = {}

# ══════════════════════════════════════════════════════════════════════════════
# PART 1 — quantile, alpha grid
# ══════════════════════════════════════════════════════════════════════════════
log("\n" + "="*60)
log("=== PART 1: quantile alpha grid ===")
alpha_grid = [0.42, 0.44, 0.46, 0.48, 0.50]

part1 = {}
for alpha in alpha_grid:
    log(f"\n-- alpha={alpha} --")
    alpha_res = {}
    for fn, tm, tp in folds:
        tr = df[df['period'] <= tm].copy()
        te = df[df['period'] == tp].copy()
        log(f"  Fold {fn}: fitting...")
        model = lgb.LGBMRegressor(objective='quantile', alpha=alpha, **BASE_PARAMS)
        model.fit(tr[ALL_FEATURES], tr['rto'].values, categorical_feature=BASE_CAT)
        preds = model.predict(te[ALL_FEATURES])
        y_te = te['rto'].values
        mo = round(mape_overall(y_te, preds), 4)
        mt = round(mape_tail(y_te, preds), 4)
        alpha_res[fn] = {'mape_overall': mo, 'mape_tail': mt}
        log(f"  Fold {fn}: MAPE_overall={mo:.4f}%, MAPE_tail={mt:.4f}%")
    part1[str(alpha)] = alpha_res
    results['part1'] = part1
    save(results)

# Summary table part 1
log("\n=== PART 1 SUMMARY TABLE ===")
log(f"{'alpha':<8} {'fold':<6} {'MAPE_overall':>14} {'MAPE_tail':>12}")
for alpha in alpha_grid:
    for fn in ['S','A','B','C']:
        r = part1[str(alpha)][fn]
        log(f"{alpha:<8} {fn:<6} {r['mape_overall']:>14.4f} {r['mape_tail']:>12.4f}")

# ══════════════════════════════════════════════════════════════════════════════
# PART 2 — L2 + asymmetric shrinkage
# ══════════════════════════════════════════════════════════════════════════════
log("\n" + "="*60)
log("=== PART 2: L2 + asymmetric shrinkage ===")
k_grid = [1.0, 0.9, 0.8, 0.7]

# First, fit L2 on all folds and store raw predictions + lag_1
raw_preds = {}
actuals   = {}
lag1_vals = {}

for fn, tm, tp in folds:
    tr = df[df['period'] <= tm].copy()
    te = df[df['period'] == tp].copy()
    log(f"\nFold {fn}: fitting L2...")
    model = lgb.LGBMRegressor(objective='regression', **BASE_PARAMS)
    model.fit(tr[ALL_FEATURES], tr['rto'].values, categorical_feature=BASE_CAT)
    raw_preds[fn] = model.predict(te[ALL_FEATURES])
    actuals[fn]   = te['rto'].values
    lag1_vals[fn] = te['lag_1'].values
    log(f"  Fold {fn} raw L2: MAPE_overall={mape_overall(actuals[fn], raw_preds[fn]):.4f}%")

# Apply asymmetric shrinkage for each k
part2 = {}
log("\n=== Part 2: applying k grid ===")
for k in k_grid:
    log(f"\n-- k={k} --")
    k_res = {}
    for fn in ['S','A','B','C']:
        raw  = raw_preds[fn].copy()
        l1   = lag1_vals[fn]
        y_te = actuals[fn]

        # Where pred > lag_1: shrink growth by factor k
        # Where pred <= lag_1: leave as is
        # Where lag_1 is NaN: leave pred as is (no lag_1 available)
        adjusted = raw.copy()
        grow_mask = (raw > l1) & ~np.isnan(l1)
        adjusted[grow_mask] = l1[grow_mask] + k * (raw[grow_mask] - l1[grow_mask])

        mo = round(mape_overall(y_te, adjusted), 4)
        mt = round(mape_tail(y_te, adjusted), 4)
        k_res[fn] = {'mape_overall': mo, 'mape_tail': mt}
        log(f"  Fold {fn}: MAPE_overall={mo:.4f}%, MAPE_tail={mt:.4f}%")
    part2[str(k)] = k_res
    results['part2'] = part2
    save(results)

# Summary table part 2
log("\n=== PART 2 SUMMARY TABLE ===")
log(f"{'k':<6} {'fold':<6} {'MAPE_overall':>14} {'MAPE_tail':>12}")
for k in k_grid:
    for fn in ['S','A','B','C']:
        r = part2[str(k)][fn]
        log(f"{k:<6} {fn:<6} {r['mape_overall']:>14.4f} {r['mape_tail']:>12.4f}")

save(results)
LOG.close()
log("DONE")
