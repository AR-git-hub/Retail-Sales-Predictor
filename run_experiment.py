import pandas as pd
import numpy as np
import lightgbm as lgb
import json, sys, os

LOG = open('_exp_log.txt', 'w', encoding='utf-8', buffering=1)

def log(msg):
    print(msg, flush=True)
    LOG.write(msg + '\n')
    LOG.flush()

def save(obj, path='_experiment_results.json'):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

# ── Load ──────────────────────────────────────────────────────────────────────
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

# ── Features ──────────────────────────────────────────────────────────────────
log("Building features...")
g = df.groupby('new_id')
df['lag_1'] = g['rto'].shift(1)
df['lag_2'] = g['rto'].shift(2)
df['lag_3'] = g['rto'].shift(3)
df['lag_6'] = g['rto'].shift(6)
df['rolling_mean_3'] = g['lag_1'].transform(lambda x: x.rolling(3).mean())
df['rolling_mean_6'] = g['lag_1'].transform(lambda x: x.rolling(6).mean())
df['promo_lag_1']         = g['promo'].shift(1)
df['cheque_items_lag_1']  = g['cheque_items'].shift(1)
df['cancellations_lag_1'] = g['cancellations'].shift(1)
df['hours_lag_1']         = g['hours'].shift(1)

lag_features = ['lag_1','lag_2','lag_3','lag_6',
                'rolling_mean_3','rolling_mean_6',
                'promo_lag_1','cheque_items_lag_1','cancellations_lag_1','hours_lag_1']
cat_features = ['mesyac','new_id','open_date_cat','area_cat','region']
num_features = ['population','households','traffic_foot','traffic_car',
                'marketplaces_100m','medical_300m','schools_300m','stops_300m',
                'grocery_500m','pyat_500m','cashiers','alcohol_flag']
all_features = lag_features + cat_features + num_features

for c in cat_features:
    df[c] = df[c].astype('category')

log("Features done.")

# ── Folds ─────────────────────────────────────────────────────────────────────
folds = [('A', 23, 24), ('B', 24, 25), ('C', 25, 26)]

BASE = dict(num_leaves=63, learning_rate=0.05, n_estimators=2000,
            min_child_samples=50, feature_fraction=0.8,
            bagging_fraction=0.8, bagging_freq=5,
            verbose=-1, random_state=42)

def mape(y_true, y_pred):
    return float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)

def get_fold(train_max, target_p):
    tr = df[df['period'] <= train_max].dropna(subset=lag_features).copy()
    te = df[df['period'] == target_p].copy()
    return tr, te

# ── Diagnostics ───────────────────────────────────────────────────────────────
log("\n=== FOLD DIAGNOSTICS ===")
for fn, tm, tp in folds:
    tr, te = get_fold(tm, tp)
    log(f"Fold {fn}: train_rows={len(tr):,}  target_rows={len(te):,}  unique_target_new_id={te['new_id'].nunique():,}")

results = {}

# ── MODEL A ───────────────────────────────────────────────────────────────────
log("\n=== MODEL A (L1, weight=1/rto) ===")
mape_A = {}
for fn, tm, tp in folds:
    log(f"  Fitting fold {fn}...")
    tr, te = get_fold(tm, tp)
    y_tr = tr['rto'].values
    model = lgb.LGBMRegressor(objective='regression_l1', **BASE)
    model.fit(tr[all_features], y_tr, sample_weight=1.0/y_tr,
              categorical_feature=cat_features)
    preds = model.predict(te[all_features])
    m = mape(te['rto'].values, preds)
    mape_A[fn] = m
    log(f"  Fold {fn}: MAPE={m:.4f}%")
    results['mape_A'] = mape_A
    save(results)

# ── MODEL B: quantile alpha search ────────────────────────────────────────────
log("\n=== MODEL B: quantile — alpha search (folds A+B) ===")
alpha_grid  = [0.30, 0.35, 0.40, 0.45, 0.50]
alpha_mapes = {a: [] for a in alpha_grid}

for fn, tm, tp in [('A', 23, 24), ('B', 24, 25)]:
    tr, te = get_fold(tm, tp)
    y_te = te['rto'].values
    for alpha in alpha_grid:
        log(f"  Fold {fn}, alpha={alpha} fitting...")
        model = lgb.LGBMRegressor(objective='quantile', alpha=alpha, **BASE)
        model.fit(tr[all_features], tr['rto'].values,
                  categorical_feature=cat_features)
        preds = model.predict(te[all_features])
        m = mape(y_te, preds)
        alpha_mapes[alpha].append(m)
        log(f"  Fold {fn}, alpha={alpha}: MAPE={m:.4f}%")

mean_by_alpha = {a: float(np.mean(v)) for a, v in alpha_mapes.items()}
best_alpha = min(mean_by_alpha, key=mean_by_alpha.get)
log(f"\n  Mean MAPE by alpha: {mean_by_alpha}")
log(f"  Best alpha: {best_alpha}")
results['best_alpha'] = best_alpha
results['alpha_mean_mapes'] = {str(k): round(v,4) for k,v in mean_by_alpha.items()}
save(results)

log(f"\n=== MODEL B (alpha={best_alpha}) all folds ===")
mape_B = {}
for fn, tm, tp in folds:
    log(f"  Fitting fold {fn}...")
    tr, te = get_fold(tm, tp)
    model = lgb.LGBMRegressor(objective='quantile', alpha=best_alpha, **BASE)
    model.fit(tr[all_features], tr['rto'].values,
              categorical_feature=cat_features)
    preds = model.predict(te[all_features])
    m = mape(te['rto'].values, preds)
    mape_B[fn] = m
    log(f"  Fold {fn}: MAPE={m:.4f}%")
    results['mape_B'] = mape_B
    save(results)

# ── MODEL C: L2 + multiplier c ────────────────────────────────────────────────
log("\n=== MODEL C: L2 — c search (folds A+B) ===")
c_grid = [0.90, 0.92, 0.94, 0.96, 0.98, 1.00]
raw_preds_C = {}
actuals_C   = {}

for fn, tm, tp in [('A', 23, 24), ('B', 24, 25)]:
    log(f"  Fitting fold {fn} for c-search...")
    tr, te = get_fold(tm, tp)
    model = lgb.LGBMRegressor(objective='regression', **BASE)
    model.fit(tr[all_features], tr['rto'].values,
              categorical_feature=cat_features)
    raw_preds_C[fn] = model.predict(te[all_features])
    actuals_C[fn]   = te['rto'].values
    log(f"  Fold {fn} raw L2 MAPE={mape(actuals_C[fn], raw_preds_C[fn]):.4f}%")

c_mean_mapes = {}
for c in c_grid:
    ms = [mape(actuals_C[fn], raw_preds_C[fn]*c) for fn in ['A','B']]
    c_mean_mapes[c] = float(np.mean(ms))
    log(f"  c={c}: mean MAPE (A+B)={np.mean(ms):.4f}%")

best_c = min(c_mean_mapes, key=c_mean_mapes.get)
log(f"\n  Best c: {best_c}")
results['best_c'] = best_c
results['c_mean_mapes'] = {str(k): round(v,4) for k,v in c_mean_mapes.items()}
save(results)

log(f"\n=== MODEL C (c={best_c}) all folds ===")
mape_C = {}
for fn, tm, tp in folds:
    log(f"  Fitting fold {fn}...")
    tr, te = get_fold(tm, tp)
    model = lgb.LGBMRegressor(objective='regression', **BASE)
    model.fit(tr[all_features], tr['rto'].values,
              categorical_feature=cat_features)
    preds = model.predict(te[all_features]) * best_c
    m = mape(te['rto'].values, preds)
    mape_C[fn] = m
    log(f"  Fold {fn}: MAPE={m:.4f}%")
    results['mape_C'] = mape_C
    save(results)

# ── Summary ───────────────────────────────────────────────────────────────────
log("\n\n=== FINAL TABLE ===")
log(f"{'Model':<12} {'Fold A':>9} {'Fold B':>9} {'Fold C':>9} {'Mean':>9} {'Std':>9}")
for label, mapes in [('Model A', mape_A), ('Model B', mape_B), ('Model C', mape_C)]:
    vals = [mapes['A'], mapes['B'], mapes['C']]
    log(f"{label:<12} {vals[0]:>9.4f} {vals[1]:>9.4f} {vals[2]:>9.4f} "
        f"{np.mean(vals):>9.4f} {np.std(vals):>9.4f}")

log(f"\nModel B best alpha : {best_alpha}")
log(f"Model C best c     : {best_c}")

results['mape_A'] = mape_A
results['mape_B'] = mape_B
results['mape_C'] = mape_C
save(results)

LOG.close()
log("DONE")
