import pandas as pd
import numpy as np
import lightgbm as lgb
import json

LOG = open('_diag_log.txt', 'w', encoding='utf-8', buffering=1)

def log(msg):
    print(msg, flush=True)
    LOG.write(msg + '\n')
    LOG.flush()

def save(obj, path='_diagnostic_results.json'):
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

# ── Build features (config 0, no dropna) ──────────────────────────────────────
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

BASE_PARAMS = dict(
    objective='regression',
    num_leaves=63, learning_rate=0.05, n_estimators=2000,
    min_child_samples=50, feature_fraction=0.8,
    bagging_fraction=0.8, bagging_freq=5,
    verbose=-1, random_state=42,
)

log("Features done.")

# ── Per-store volatility (using all available train months per fold) ───────────
# We'll compute per fold: std/mean of rto for each store over train period

def compute_volatility(train_df):
    vol = (train_df.groupby('new_id')['rto']
           .agg(lambda x: x.std() / x.mean() if x.mean() != 0 and len(x) > 1 else np.nan))
    return vol

# ── Helper: run fold, return per-store diagnostic df ─────────────────────────
def run_fold(fold_name, train_max, target_p):
    tr = df[df['period'] <= train_max].copy()
    te = df[df['period'] == target_p].copy()

    log(f"\nFold {fold_name}: train={len(tr):,}, target={len(te):,}")

    model = lgb.LGBMRegressor(**BASE_PARAMS)
    model.fit(tr[ALL_FEATURES], tr['rto'].values, categorical_feature=BASE_CAT)
    preds = model.predict(te[ALL_FEATURES])

    # Per-store result
    res = te[['new_id', 'rto', 'open_date_cat', 'area_cat', 'population', 'cashiers']].copy()
    res['pred'] = preds
    res['ape'] = np.abs(preds - te['rto'].values) / te['rto'].values
    res['lag_1'] = te['lag_1'].values

    # Volatility from train
    vol = compute_volatility(tr)
    res = res.merge(vol.rename('volatility'), on='new_id', how='left')

    # open_date_cat and area_cat as raw strings
    res['open_date_cat'] = res['open_date_cat'].astype(str)
    res['area_cat'] = res['area_cat'].astype(str)

    return res

# ── Percentile helper ─────────────────────────────────────────────────────────
def pct_stats(series):
    return {
        'p25':    round(float(np.percentile(series.dropna(), 25)), 4),
        'median': round(float(np.percentile(series.dropna(), 50)), 4),
        'p75':    round(float(np.percentile(series.dropna(), 75)), 4),
    }

# ── Run both folds ─────────────────────────────────────────────────────────────
log("\n=== Fitting folds ===")
res_S = run_fold('S', 14, 15)   # train ≤ Feb-2024, target = Mar-2024
res_C = run_fold('C', 25, 26)   # train ≤ Jan-2025, target = Feb-2025

results = {}

tail_ids = {}

for fold_name, res in [('S', res_S), ('C', res_C)]:
    log(f"\n{'='*60}")
    log(f"=== FOLD {fold_name} DIAGNOSTICS ===")

    n_total = len(res)
    n_tail  = max(1, int(np.ceil(n_total * 0.01)))
    log(f"Total stores: {n_total}, tail (1%): {n_tail}")

    threshold = np.percentile(res['ape'], 99)
    tail_mask = res['ape'] >= threshold
    tail  = res[tail_mask]
    rest  = res[~tail_mask]

    log(f"APE p99 threshold: {threshold:.4f}")
    log(f"Tail size: {len(tail)}, Rest size: {len(rest)}")

    tail_ids[fold_name] = set(tail['new_id'].tolist())

    fold_result = {}

    # 1. open_date_cat distribution
    log(f"\n-- open_date_cat --")
    cats_od = sorted(res['open_date_cat'].unique())
    od_tail = tail['open_date_cat'].value_counts(normalize=True).to_dict()
    od_rest = rest['open_date_cat'].value_counts(normalize=True).to_dict()
    open_date_dist = {}
    for c in cats_od:
        tv = round(od_tail.get(c, 0.0), 4)
        rv = round(od_rest.get(c, 0.0), 4)
        log(f"  {c}: tail={tv:.4f}, rest={rv:.4f}")
        open_date_dist[c] = {'tail': tv, 'rest': rv}
    fold_result['open_date_cat'] = open_date_dist

    # 2. area_cat distribution
    log(f"\n-- area_cat --")
    cats_ac = sorted(res['area_cat'].unique())
    ac_tail = tail['area_cat'].value_counts(normalize=True).to_dict()
    ac_rest = rest['area_cat'].value_counts(normalize=True).to_dict()
    area_dist = {}
    for c in cats_ac:
        tv = round(ac_tail.get(c, 0.0), 4)
        rv = round(ac_rest.get(c, 0.0), 4)
        log(f"  {c}: tail={tv:.4f}, rest={rv:.4f}")
        area_dist[c] = {'tail': tv, 'rest': rv}
    fold_result['area_cat'] = area_dist

    # 3. RTO target
    log(f"\n-- rto (target month) --")
    for grp_name, grp in [('tail', tail), ('rest', rest)]:
        s = pct_stats(grp['rto'])
        log(f"  {grp_name}: p25={s['p25']:.2f}, median={s['median']:.2f}, p75={s['p75']:.2f}")
    fold_result['rto_target'] = {'tail': pct_stats(tail['rto']), 'rest': pct_stats(rest['rto'])}

    # 4. lag_1
    log(f"\n-- lag_1 --")
    for grp_name, grp in [('tail', tail), ('rest', rest)]:
        s = pct_stats(grp['lag_1'])
        log(f"  {grp_name}: p25={s['p25']:.2f}, median={s['median']:.2f}, p75={s['p75']:.2f}")
    fold_result['lag_1'] = {'tail': pct_stats(tail['lag_1']), 'rest': pct_stats(rest['lag_1'])}

    # 5. volatility
    log(f"\n-- volatility (std/mean rto over train) --")
    for grp_name, grp in [('tail', tail), ('rest', rest)]:
        s = pct_stats(grp['volatility'])
        log(f"  {grp_name}: p25={s['p25']:.4f}, median={s['median']:.4f}, p75={s['p75']:.4f}")
    fold_result['volatility'] = {'tail': pct_stats(tail['volatility']), 'rest': pct_stats(rest['volatility'])}

    # 6. population
    log(f"\n-- population --")
    for grp_name, grp in [('tail', tail), ('rest', rest)]:
        s = pct_stats(grp['population'])
        log(f"  {grp_name}: p25={s['p25']:.0f}, median={s['median']:.0f}, p75={s['p75']:.0f}")
    fold_result['population'] = {'tail': pct_stats(tail['population']), 'rest': pct_stats(rest['population'])}

    # 7. cashiers
    log(f"\n-- cashiers --")
    for grp_name, grp in [('tail', tail), ('rest', rest)]:
        s = pct_stats(grp['cashiers'])
        log(f"  {grp_name}: p25={s['p25']:.1f}, median={s['median']:.1f}, p75={s['p75']:.1f}")
    fold_result['cashiers'] = {'tail': pct_stats(tail['cashiers']), 'rest': pct_stats(rest['cashiers'])}

    # 8. bias: underpredict vs overpredict
    n_under = int((tail['pred'] < tail['rto']).sum())
    n_over  = int((tail['pred'] >= tail['rto']).sum())
    frac_under = round(n_under / len(tail), 4)
    frac_over  = round(n_over  / len(tail), 4)
    log(f"\n-- bias in tail --")
    log(f"  pred < actual (underpredict): n={n_under}, share={frac_under:.4f}")
    log(f"  pred >= actual (overpredict): n={n_over},  share={frac_over:.4f}")
    fold_result['bias'] = {
        'n_underpredict': n_under, 'share_underpredict': frac_under,
        'n_overpredict':  n_over,  'share_overpredict':  frac_over,
    }

    results[fold_name] = fold_result

# ── Intersection of tail across both folds ────────────────────────────────────
intersection = tail_ids['S'] & tail_ids['C']
log(f"\n{'='*60}")
log(f"=== CHRONIC TAIL (in both folds S and C) ===")
log(f"Tail S: {len(tail_ids['S'])}, Tail C: {len(tail_ids['C'])}, Intersection: {len(intersection)}")
results['chronic_tail'] = {
    'n_tail_S': len(tail_ids['S']),
    'n_tail_C': len(tail_ids['C']),
    'n_intersection': len(intersection),
    'new_ids': sorted(list(intersection)),
}

save(results)
LOG.close()
log("DONE")
