import pandas as pd
import numpy as np
import lightgbm as lgb
from catboost import CatBoostRegressor
import json
from scipy.stats import pearsonr

LOG = open('_exp6_log.txt', 'w', encoding='utf-8', buffering=1)

def log(msg):
    print(msg, flush=True)
    LOG.write(msg + '\n')
    LOG.flush()

def save(obj, path='_experiment6_results.json'):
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

# ── Features ──────────────────────────────────────────────────────────────────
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
log("Features done.")

# ── Feature column lists ──────────────────────────────────────────────────────
BASE_LAG = ['lag_1','lag_2','lag_3','lag_6','rolling_mean_3','rolling_mean_6',
            'promo_lag_1','cheque_items_lag_1','cancellations_lag_1','hours_lag_1']
BASE_NUM = ['population','households','traffic_foot','traffic_car',
            'marketplaces_100m','medical_300m','schools_300m','stops_300m',
            'grocery_500m','pyat_500m','cashiers','alcohol_flag']

# LightGBM cats (pandas Categorical)
LGB_CAT_COLS = ['mesyac','new_id','open_date_cat','area_cat','region']
LGB_ALL = BASE_LAG + LGB_CAT_COLS + BASE_NUM

# CatBoost cats: same set + city (Населенный пункт)
CB_CAT_COLS = ['mesyac','new_id','open_date_cat','area_cat','region','city']
CB_ALL = BASE_LAG + CB_CAT_COLS + BASE_NUM

# Prepare LGB version (pandas Categorical)
for c in LGB_CAT_COLS:
    df[c] = df[c].astype('category')

# Prepare CatBoost version: cats as strings (CatBoost needs str or int, not pd.Categorical)
df_cb = df.copy()
for c in CB_CAT_COLS:
    df_cb[c] = df_cb[c].astype(str)

# ── Params ────────────────────────────────────────────────────────────────────
LGB_PARAMS = dict(
    objective='regression', num_leaves=63, learning_rate=0.05, n_estimators=2000,
    min_child_samples=50, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=5,
    verbose=-1, random_state=42,
)
CB_PARAMS = dict(
    loss_function='RMSE', iterations=2000, learning_rate=0.05, depth=6,
    random_seed=42, verbose=0,
)

folds = [('S', 14, 15), ('A', 23, 24), ('B', 24, 25), ('C', 25, 26)]

def mape(y_true, y_pred):
    return float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)

results = {}

# ── PART 1: CatBoost ──────────────────────────────────────────────────────────
log("\n" + "="*60)
log("=== PART 1: CatBoost ===")

mape_cb  = {}
preds_cb = {}
actuals  = {}

for fn, tm, tp in folds:
    tr = df_cb[df_cb['period'] <= tm].copy()
    te = df_cb[df_cb['period'] == tp].copy()
    log(f"\nFold {fn}: train={len(tr):,}, target={len(te):,}  fitting CatBoost...")

    model = CatBoostRegressor(**CB_PARAMS)
    model.fit(tr[CB_ALL], tr['rto'].values, cat_features=CB_CAT_COLS)

    preds = model.predict(te[CB_ALL])
    y_te  = te['rto'].values
    m = mape(y_te, preds)
    mape_cb[fn]  = round(m, 4)
    preds_cb[fn] = preds
    actuals[fn]  = y_te
    log(f"  Fold {fn}: MAPE={m:.4f}%")

vals_cb = [mape_cb[fn] for fn in ['S','A','B','C']]
log(f"\nCatBoost: mean={np.mean(vals_cb):.4f}%  std={np.std(vals_cb):.4f}%")
results['catboost'] = {'mapes': mape_cb,
                       'mean': round(float(np.mean(vals_cb)), 4),
                       'std':  round(float(np.std(vals_cb)),  4)}
save(results)

# ── PART 1b: LightGBM config 0 (for ensemble) ─────────────────────────────────
log("\n" + "="*60)
log("=== LightGBM config 0 (for ensemble) ===")

mape_lgb  = {}
preds_lgb = {}

for fn, tm, tp in folds:
    tr = df[df['period'] <= tm].copy()
    te = df[df['period'] == tp].copy()
    log(f"\nFold {fn}: fitting LGB...")

    model = lgb.LGBMRegressor(**LGB_PARAMS)
    model.fit(tr[LGB_ALL], tr['rto'].values, categorical_feature=LGB_CAT_COLS)

    preds = model.predict(te[LGB_ALL])
    y_te  = actuals[fn]
    m = mape(y_te, preds)
    mape_lgb[fn]  = round(m, 4)
    preds_lgb[fn] = preds
    log(f"  Fold {fn}: MAPE={m:.4f}%")

vals_lgb = [mape_lgb[fn] for fn in ['S','A','B','C']]
log(f"\nLightGBM: mean={np.mean(vals_lgb):.4f}%  std={np.std(vals_lgb):.4f}%")
results['lightgbm'] = {'mapes': mape_lgb,
                       'mean': round(float(np.mean(vals_lgb)), 4),
                       'std':  round(float(np.std(vals_lgb)),  4)}
save(results)

# ── PART 2: Ensemble 50/50 ────────────────────────────────────────────────────
log("\n" + "="*60)
log("=== PART 2: Ensemble 50/50 ===")

mape_ens = {}
for fn in ['S','A','B','C']:
    pred_ens = 0.5 * preds_lgb[fn] + 0.5 * preds_cb[fn]
    m = mape(actuals[fn], pred_ens)
    mape_ens[fn] = round(m, 4)
    log(f"  Fold {fn}: MAPE={m:.4f}%")

vals_ens = [mape_ens[fn] for fn in ['S','A','B','C']]
log(f"\nEnsemble: mean={np.mean(vals_ens):.4f}%  std={np.std(vals_ens):.4f}%")
results['ensemble'] = {'mapes': mape_ens,
                       'mean': round(float(np.mean(vals_ens)), 4),
                       'std':  round(float(np.std(vals_ens)),  4)}
save(results)

# ── PART 3: Summary + APE correlation on fold S ──────────────────────────────
log("\n" + "="*60)
log("=== PART 3: Summary table ===")

log(f"\n{'Model':<18} {'Fold S':>8} {'Fold A':>8} {'Fold B':>8} {'Fold C':>8} {'Mean':>8} {'Std':>8}")
for label, mapes_d in [('LightGBM', mape_lgb), ('CatBoost', mape_cb), ('Ensemble 50/50', mape_ens)]:
    vals = [mapes_d['S'], mapes_d['A'], mapes_d['B'], mapes_d['C']]
    log(f"{label:<18} {vals[0]:>8.4f} {vals[1]:>8.4f} {vals[2]:>8.4f} {vals[3]:>8.4f} "
        f"{np.mean(vals):>8.4f} {np.std(vals):>8.4f}")

# Correlation of per-store APE on fold S
ape_lgb_S = np.abs(preds_lgb['S'] - actuals['S']) / actuals['S']
ape_cb_S  = np.abs(preds_cb['S']  - actuals['S']) / actuals['S']
corr_S, pval_S = pearsonr(ape_lgb_S, ape_cb_S)
log(f"\nPearson corr (per-store APE, fold S): r={corr_S:.4f}  p={pval_S:.2e}")
results['ape_corr_fold_S'] = {'pearson_r': round(float(corr_S), 4),
                               'p_value':   float(pval_S)}
save(results)

LOG.close()
log("DONE")
