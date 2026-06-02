import pandas as pd
import numpy as np
import lightgbm as lgb

LOG = open('_fixed_log.txt', 'w', encoding='utf-8', buffering=1)

def log(msg):
    print(msg, flush=True)
    LOG.write(msg + '\n')
    LOG.flush()

# ── Load & rename ─────────────────────────────────────────────────────────────
log("Loading data...")
df = pd.read_csv('train.csv', encoding='utf-8')
df['period'] = (df['Год'] - 2023) * 12 + df['Месяц']

RENAME = {
    'Год':'god','Месяц':'mesyac',
    'Среднее количество промо товаров в чеке':'promo',
    'Среднее количество товаров в чеке':'cheque_items',
    'Среднее количество отмен':'cancellations',
    'Рабочие часы в день':'hours',
    'Дата открытия, категориальный':'open_date_cat',
    'Торговая площадь, категориальный':'area_cat',
    'Населенный пункт':'city','Регион':'region',
    'Численность населения':'population','Количество домохозяйств':'households',
    'Трафик пеший, в час':'traffic_foot','Трафик авто, в час':'traffic_car',
    'Маркетплейсы, доставки, постаматы (100 м)':'marketplaces_100m',
    'Медицинские уч. и аптеки (300 м)':'medical_300m','Школы (300 м)':'schools_300m',
    'Остановки (300 м)':'stops_300m','Продуктовые магазины (500 м)':'grocery_500m',
    'Пятерочки (500 м)':'pyat_500m','Количество касс':'cashiers',
    'Флаг алкогольной лицензии':'alcohol_flag','РТО':'rto',
}
df = df.rename(columns=RENAME)
df = df.sort_values(['new_id','period']).reset_index(drop=True)
log(f"Loaded: {df.shape}")

# ── Build features ────────────────────────────────────────────────────────────
log("Building features...")
g = df.groupby('new_id')
df['lag_1'] = g['rto'].shift(1);  df['lag_2'] = g['rto'].shift(2)
df['lag_3'] = g['rto'].shift(3);  df['lag_6'] = g['rto'].shift(6)
df['rolling_mean_3'] = g['lag_1'].transform(lambda x: x.rolling(3).mean())
df['rolling_mean_6'] = g['lag_1'].transform(lambda x: x.rolling(6).mean())
df['promo_lag_1']         = g['promo'].shift(1)
df['cheque_items_lag_1']  = g['cheque_items'].shift(1)
df['cancellations_lag_1'] = g['cancellations'].shift(1)
df['hours_lag_1']         = g['hours'].shift(1)

CAT_COLS = ['mesyac','new_id','open_date_cat','area_cat','region']
for c in CAT_COLS:
    df[c] = df[c].astype('category')

BASE_LAG = ['lag_1','lag_2','lag_3','lag_6','rolling_mean_3','rolling_mean_6',
            'promo_lag_1','cheque_items_lag_1','cancellations_lag_1','hours_lag_1']
BASE_CAT = ['mesyac','new_id','open_date_cat','area_cat','region']
BASE_NUM = ['population','households','traffic_foot','traffic_car',
            'marketplaces_100m','medical_300m','schools_300m','stops_300m',
            'grocery_500m','pyat_500m','cashiers','alcohol_flag']
ALL_F = BASE_LAG + BASE_CAT + BASE_NUM
log("Features done.")

PARAMS = dict(objective='regression',num_leaves=63,learning_rate=0.05,n_estimators=2000,
              min_child_samples=50,feature_fraction=0.8,bagging_fraction=0.8,
              bagging_freq=5,verbose=-1,random_state=42)

def mape(yt, yp):
    return float(np.mean(np.abs((yt - yp) / yt)) * 100)

# ── Core: build_pred_rows — clone previous month's df row, patch lag features ─
def build_pred_rows(df_all, prev_period, target_mesyac):
    """
    Start from rows of prev_period (which have correct categoricals, static features).
    Patch: mesyac, all lag features.
    This preserves the EXACT pd.Categorical objects from df — no re-encoding.
    """
    base = df_all[df_all['period'] == prev_period].copy()
    base = base.sort_values('new_id').reset_index(drop=True)
    stores = base['new_id'].values

    tp = prev_period + 1   # target period

    def rto_at(per):
        s = df_all[df_all['period'] == per].set_index('new_id')['rto']
        return s.reindex(stores).values

    def op_at(per, col):
        s = df_all[df_all['period'] == per].set_index('new_id')[col]
        return s.reindex(stores).values

    # lag features for target period tp
    lag1 = rto_at(tp - 1)
    lag2 = rto_at(tp - 2)
    lag3 = rto_at(tp - 3)
    lag6 = rto_at(tp - 6)

    # rolling_mean_3[tp] = mean(lag_1[tp], lag_1[tp-1], lag_1[tp-2])
    #                    = mean(rto[tp-1], rto[tp-2], rto[tp-3])
    rm3 = np.mean(np.column_stack([lag1, lag2, lag3]), axis=1)

    # rolling_mean_6[tp] = mean(rto[tp-1]..rto[tp-6])
    rm6_cols = [rto_at(tp - i) for i in range(1, 7)]
    rm6 = np.nanmean(np.column_stack(rm6_cols), axis=1)

    # operational lags: values of prev month (tp-1)
    promo_l1        = op_at(tp - 1, 'promo')
    cheque_l1       = op_at(tp - 1, 'cheque_items')
    cancel_l1       = op_at(tp - 1, 'cancellations')
    hours_l1        = op_at(tp - 1, 'hours')

    # Patch lag features in base
    base['lag_1']  = lag1;  base['lag_2'] = lag2
    base['lag_3']  = lag3;  base['lag_6'] = lag6
    base['rolling_mean_3'] = rm3
    base['rolling_mean_6'] = rm6
    base['promo_lag_1']         = promo_l1
    base['cheque_items_lag_1']  = cheque_l1
    base['cancellations_lag_1'] = cancel_l1
    base['hours_lag_1']         = hours_l1

    # Patch mesyac: keep same pd.Categorical structure, just change values
    mesyac_cats = df_all['mesyac'].cat.categories   # integer [1..12]
    base['mesyac'] = pd.Categorical(
        np.full(len(base), target_mesyac, dtype=mesyac_cats.dtype),
        categories=mesyac_cats
    )

    return base

# ── STEPS 1-2: Verify fix on folds S, A, B, C ────────────────────────────────
# fold: (name, train_max_period, target_period, target_mesyac, prev_period)
fold_defs = [
    ('S', 14, 15,  3, 14),
    ('A', 23, 24, 12, 23),
    ('B', 24, 25,  1, 24),
    ('C', 25, 26,  2, 25),
]
expected = {'S': 4.2065, 'A': 3.9116, 'B': 4.7573, 'C': 5.8475}

log("\n=== STEPS 1-2: FOLD VERIFICATION ===")
log(f"{'Fold':<6} {'predict-script':>16} {'training-loop':>15} {'delta':>8}")

fold_mapes = {}
for fn, tm, tp, mes, prev_p in fold_defs:
    tr = df[df['period'] <= tm].copy()
    model = lgb.LGBMRegressor(**PARAMS)
    model.fit(tr[ALL_F], tr['rto'].values, categorical_feature=BASE_CAT)

    pred_rows = build_pred_rows(df, prev_p, mes)
    target_df = df[df['period'] == tp]
    y  = target_df.sort_values('new_id')['rto'].values
    m  = mape(y, model.predict(pred_rows[ALL_F]))
    fold_mapes[fn] = m
    delta = m - expected[fn]
    log(f"{fn:<6} {m:>15.4f}% {expected[fn]:>14.4f}% {delta:>+7.4f}%")

all_ok = all(abs(fold_mapes[fn] - expected[fn]) < 0.05 for fn in fold_mapes)
log(f"\nFix verified: {'YES — all deltas < 0.05%' if all_ok else 'NO — deltas too large'}")

if not all_ok:
    log("STOPPING.")
    LOG.close()
    raise SystemExit(1)

# ── STEP 3: Full-data model + March 2025 prediction ──────────────────────────
log("\n=== STEP 3: FULL-DATA MODEL + MARCH 2025 ===")
log("Fitting on all 26 periods...")
model_full = lgb.LGBMRegressor(**PARAMS)
model_full.fit(df[ALL_F], df['rto'].values, categorical_feature=BASE_CAT)
log("Model trained.")

# Build prediction rows: base = period 26 (Feb 2025), target mesyac = 3 (Mar)
pred_rows_27 = build_pred_rows(df, prev_period=26, target_mesyac=3)
stores_27    = pred_rows_27['new_id'].values
assert len(stores_27) == 18657
log(f"Prediction rows: {len(pred_rows_27)}, unique: {pred_rows_27['new_id'].nunique()}")

preds_27 = model_full.predict(pred_rows_27[ALL_F])

# ── Sanity checks ─────────────────────────────────────────────────────────────
log("\n=== SANITY CHECKS ===")
log(f"Rows:      {len(preds_27)}")
log(f"NaN:       {np.isnan(preds_27).sum()}")
log(f"<=0:       {(preds_27 <= 0).sum()}")

feb25_rto = df[df['period']==26].sort_values('new_id')['rto'].values
log(f"\n{'':25} {'pred_mar2025':>14} {'actual_feb2025':>15}")
for lbl, fn in [('min', np.min),('p25', lambda v: np.percentile(v,25)),
                ('median', np.median),('mean', np.mean),
                ('p75', lambda v: np.percentile(v,75)),('max', np.max)]:
    log(f"{lbl:<25} {fn(preds_27):>14.2f} {fn(feb25_rto):>15.2f}")

# ── Spot-check stores 0-4 ─────────────────────────────────────────────────────
log("\n=== SPOT-CHECK new_id 0..4: old vs new ===")
old_sub   = pd.read_csv('test.csv').sort_values('new_id').set_index('new_id')['rto']
feb25_s   = df[df['period']==26].sort_values('new_id').set_index('new_id')['rto']
new_s     = pd.Series(preds_27, index=stores_27)

log(f"{'new_id':>7} {'old_pred':>15} {'new_pred':>15} {'feb25':>14} {'old/feb':>8} {'new/feb':>8}")
for sid in [0,1,2,3,4]:
    op = old_sub.loc[sid]; np_ = new_s.loc[sid]; fb = feb25_s.loc[sid]
    log(f"{sid:>7} {op:>15,.0f} {np_:>15,.0f} {fb:>14,.0f} {op/fb:>8.3f} {np_/fb:>8.3f}")

# ── 5 median + 5 tail stores ──────────────────────────────────────────────────
log("\n=== OLD vs NEW: 5 median + 5 tail stores ===")
feb25_df = df[df['period']==26][['new_id','rto']].sort_values('rto').reset_index(drop=True)
median_val    = feb25_df['rto'].median()
median_stores = feb25_df.iloc[(feb25_df['rto'] - median_val).abs().argsort()[:5]]['new_id'].values
tail_stores   = np.concatenate([feb25_df['new_id'].values[:2], feb25_df['new_id'].values[-3:]])

log(f"\n{'Group':<8} {'new_id':>7} {'feb25':>13} {'old_pred':>13} {'new_pred':>13} "
    f"{'Δold%':>8} {'Δnew%':>8} {'|diff_pred|%':>14}")
for grp, ids in [('median', median_stores), ('tail', tail_stores)]:
    for sid in sorted(ids):
        fb  = feb25_s.loc[sid]
        op  = old_sub.loc[sid]
        np_ = new_s.loc[sid]
        d_old = (op - fb) / fb * 100
        d_new = (np_ - fb) / fb * 100
        diff  = abs(np_ - op) / op * 100
        log(f"{grp:<8} {sid:>7} {fb:>13,.0f} {op:>13,.0f} {np_:>13,.0f} "
            f"{d_old:>+7.1f}% {d_new:>+7.1f}% {diff:>13.1f}%")

# ── Save ──────────────────────────────────────────────────────────────────────
submission = pd.DataFrame({'new_id': stores_27, 'rto': preds_27})
submission.to_csv('test.csv', index=False)
log(f"\nSaved test.csv: {len(submission)} rows, columns: {list(submission.columns)}")
log("DONE")
LOG.close()
