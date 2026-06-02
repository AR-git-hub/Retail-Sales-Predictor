import pandas as pd
import numpy as np
import lightgbm as lgb
import json

LOG = open('_final_log.txt', 'w', encoding='utf-8', buffering=1)

def log(msg):
    print(msg, flush=True)
    LOG.write(msg + '\n')
    LOG.flush()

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
log(f"Loaded: {df.shape}, periods {df['period'].min()}..{df['period'].max()}")
log(f"Unique stores: {df['new_id'].nunique()}")

# ── Build features on full train ──────────────────────────────────────────────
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

CAT_COLS = ['mesyac', 'new_id', 'open_date_cat', 'area_cat', 'region']
for c in CAT_COLS:
    df[c] = df[c].astype('category')

BASE_LAG = ['lag_1','lag_2','lag_3','lag_6','rolling_mean_3','rolling_mean_6',
            'promo_lag_1','cheque_items_lag_1','cancellations_lag_1','hours_lag_1']
BASE_CAT = ['mesyac','new_id','open_date_cat','area_cat','region']
BASE_NUM = ['population','households','traffic_foot','traffic_car',
            'marketplaces_100m','medical_300m','schools_300m','stops_300m',
            'grocery_500m','pyat_500m','cashiers','alcohol_flag']
ALL_FEATURES = BASE_LAG + BASE_CAT + BASE_NUM
log("Features done.")

# ── Train on full data (periods 1..26) ────────────────────────────────────────
log("Training on full data (all 26 periods)...")
train_full = df.copy()   # all rows, no dropna
log(f"Train rows: {len(train_full):,}")

PARAMS = dict(
    objective='regression',
    num_leaves=63, learning_rate=0.05, n_estimators=2000,
    min_child_samples=50, feature_fraction=0.8,
    bagging_fraction=0.8, bagging_freq=5,
    verbose=-1, random_state=42,
)
model = lgb.LGBMRegressor(**PARAMS)
model.fit(train_full[ALL_FEATURES], train_full['rto'].values,
          categorical_feature=BASE_CAT)
log("Model trained.")

# ── Build predict rows for March 2025 (period 27) ─────────────────────────────
log("Building prediction features for March 2025 (period 27)...")

# Period references:
# lag_1  = Feb 2025  = period 26
# lag_2  = Jan 2025  = period 25
# lag_3  = Dec 2024  = period 24
# lag_6  = Sep 2024  = period 21
# rolling_mean_3 = mean(lag_1, lag_2, lag_3) = mean(p26, p25, p24)
# rolling_mean_6 = mean(p26..p21)
# promo/cheque/cancellations/hours lag_1 = Feb 2025 values (period 26)

p = {i: df[df['period'] == i].set_index('new_id') for i in [21,24,25,26]}

# Check all 18657 stores have Feb 2025 data
feb25 = p[26]
assert len(feb25) == 18657, f"Feb 2025 has {len(feb25)} stores, expected 18657"

stores = feb25.index  # all 18657 new_id values

pred_rows = pd.DataFrame({'new_id': stores})
pred_rows = pred_rows.set_index('new_id')

# RTO lags
pred_rows['lag_1'] = feb25['rto']
pred_rows['lag_2'] = p[25]['rto'].reindex(stores)
pred_rows['lag_3'] = p[24]['rto'].reindex(stores)
pred_rows['lag_6'] = p[21]['rto'].reindex(stores)

# Rolling means from lag_1 window
pred_rows['rolling_mean_3'] = (
    pred_rows['lag_1'].fillna(0) * pred_rows['lag_1'].notna() +
    pred_rows['lag_2'].fillna(0) * pred_rows['lag_2'].notna() +
    pred_rows['lag_3'].fillna(0) * pred_rows['lag_3'].notna()
) / np.maximum(
    pred_rows['lag_1'].notna().astype(int) +
    pred_rows['lag_2'].notna().astype(int) +
    pred_rows['lag_3'].notna().astype(int), 1
)
# But use NaN if ALL three are NaN
all_nan_3 = pred_rows['lag_1'].isna() & pred_rows['lag_2'].isna() & pred_rows['lag_3'].isna()
pred_rows.loc[all_nan_3, 'rolling_mean_3'] = np.nan

# For rolling_mean_6 collect periods 26,25,24,23,22,21
lag_vals_6 = []
for per in [26, 25, 24, 23, 22, 21]:
    if per in p:
        lag_vals_6.append(p[per]['rto'].reindex(stores))
    else:
        lag_vals_6.append(pd.Series(np.nan, index=stores))

rm6_df = pd.concat(lag_vals_6, axis=1)
pred_rows['rolling_mean_6'] = rm6_df.mean(axis=1, skipna=True)
all_nan_6 = rm6_df.isna().all(axis=1)
pred_rows.loc[all_nan_6, 'rolling_mean_6'] = np.nan

# Operational lags (values of Feb 2025)
pred_rows['promo_lag_1']         = feb25['promo']
pred_rows['cheque_items_lag_1']  = feb25['cheque_items']
pred_rows['cancellations_lag_1'] = feb25['cancellations']
pred_rows['hours_lag_1']         = feb25['hours']

# Static features from Feb 2025 row
for col in BASE_CAT + BASE_NUM:
    if col == 'mesyac':
        pred_rows['mesyac'] = 3   # March
    elif col == 'new_id':
        pass  # it's the index
    else:
        pred_rows[col] = feb25[col].reindex(stores)

pred_rows = pred_rows.reset_index()   # new_id back as column

# Categoricals
for c in CAT_COLS:
    # use same categories as train
    train_cats = df[c].cat.categories
    pred_rows[c] = pd.Categorical(pred_rows[c].astype(str),
                                  categories=[str(x) for x in train_cats])

log(f"Prediction rows built: {len(pred_rows)}")
log(f"Unique stores in pred: {pred_rows['new_id'].nunique()}")

# ── Predict ───────────────────────────────────────────────────────────────────
log("Predicting...")
preds = model.predict(pred_rows[ALL_FEATURES])
log(f"Predictions done. Shape: {preds.shape}")

# ── Sanity checks ─────────────────────────────────────────────────────────────
log("\n=== SANITY CHECKS ===")

# 1. Row count
log(f"Rows in submission: {len(pred_rows)}")
assert len(pred_rows) == 18657

# 2. NaN in predictions
n_nan = int(np.isnan(preds).sum())
log(f"NaN in rto: {n_nan}")

# 3. Negative/zero
n_neg  = int((preds < 0).sum())
n_zero = int((preds == 0).sum())
log(f"Negative rto: {n_neg}")
log(f"Zero rto: {n_zero}")

# 4. Distribution comparison: pred vs Feb 2025 actual
feb_rto = feb25['rto'].values
log(f"\nDistribution comparison:")
log(f"{'':25} {'pred_mar2025':>15} {'actual_feb2025':>16}")
log(f"{'min':25} {preds.min():>15.2f} {feb_rto.min():>16.2f}")
log(f"{'median':25} {np.median(preds):>15.2f} {np.median(feb_rto):>16.2f}")
log(f"{'mean':25} {preds.mean():>15.2f} {feb_rto.mean():>16.2f}")
log(f"{'max':25} {preds.max():>15.2f} {feb_rto.max():>16.2f}")

# ── Save submission ───────────────────────────────────────────────────────────
submission = pd.DataFrame({
    'new_id': pred_rows['new_id'].values,
    'rto':    preds,
})
submission.to_csv('test.csv', index=False)
log(f"\nSaved test.csv: {len(submission)} rows, columns: {list(submission.columns)}")
log(f"File path: test.csv")

log("\nDONE")
LOG.close()
