import pandas as pd, numpy as np, lightgbm as lgb, sys
sys.stdout = open('_cvdiag_log.txt', 'w', encoding='utf-8', buffering=1)

df = pd.read_csv('train.csv', encoding='utf-8')
df['period'] = (df['Год'] - 2023) * 12 + df['Месяц']
RENAME = {
    'Год':'god','Месяц':'mesyac','Среднее количество промо товаров в чеке':'promo',
    'Среднее количество товаров в чеке':'cheque_items','Среднее количество отмен':'cancellations',
    'Рабочие часы в день':'hours','Дата открытия, категориальный':'open_date_cat',
    'Торговая площадь, категориальный':'area_cat','Населенный пункт':'city','Регион':'region',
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

g = df.groupby('new_id')
df['lag_1']=g['rto'].shift(1); df['lag_2']=g['rto'].shift(2)
df['lag_3']=g['rto'].shift(3); df['lag_6']=g['rto'].shift(6)
df['rolling_mean_3']=g['lag_1'].transform(lambda x: x.rolling(3).mean())
df['rolling_mean_6']=g['lag_1'].transform(lambda x: x.rolling(6).mean())
df['promo_lag_1']=g['promo'].shift(1); df['cheque_items_lag_1']=g['cheque_items'].shift(1)
df['cancellations_lag_1']=g['cancellations'].shift(1); df['hours_lag_1']=g['hours'].shift(1)
for c in ['mesyac','new_id','open_date_cat','area_cat','region']:
    df[c] = df[c].astype('category')

BASE_LAG=['lag_1','lag_2','lag_3','lag_6','rolling_mean_3','rolling_mean_6',
          'promo_lag_1','cheque_items_lag_1','cancellations_lag_1','hours_lag_1']
BASE_CAT=['mesyac','new_id','open_date_cat','area_cat','region']
BASE_NUM=['population','households','traffic_foot','traffic_car','marketplaces_100m',
          'medical_300m','schools_300m','stops_300m','grocery_500m','pyat_500m',
          'cashiers','alcohol_flag']
ALL_F = BASE_LAG + BASE_CAT + BASE_NUM

PARAMS = dict(objective='regression',num_leaves=63,learning_rate=0.05,n_estimators=2000,
              min_child_samples=50,feature_fraction=0.8,bagging_fraction=0.8,
              bagging_freq=5,verbose=-1,random_state=42)

def mape(yt, yp):
    return float(np.mean(np.abs((np.array(yt)-np.array(yp))/np.array(yt)))*100)

# ══════════════════════════════════════════════════════════════════════════════
# ВЕРСИЯ 3: Month-over-month Feb→Mar ratios
# ══════════════════════════════════════════════════════════════════════════════
print('=== ВЕРСИЯ 3: FEB->MAR MoM RATIOS ===')

# All available Feb→Mar transitions (period pairs where месяц=2 and month=3, same year, same store)
feb_mar_pairs = []
for yr in [2023, 2024]:
    p_feb = (yr - 2023)*12 + 2
    p_mar = (yr - 2023)*12 + 3
    feb_rto = df[df['period']==p_feb].set_index('new_id')['rto']
    mar_rto = df[df['period']==p_mar].set_index('new_id')['rto']
    common = feb_rto.index.intersection(mar_rto.index)
    ratio = mar_rto.loc[common] / feb_rto.loc[common]
    feb_mar_pairs.append((f'{yr}: p{p_feb}->p{p_mar}', ratio))

print(f'{"Transition":<25} {"n":>6} {"min":>8} {"p25":>8} {"median":>8} {"mean":>8} {"p75":>8} {"max":>8}')
for label, ratio in feb_mar_pairs:
    r = ratio.values
    print(f'{label:<25} {len(r):>6} {np.min(r):>8.4f} {np.percentile(r,25):>8.4f} '
          f'{np.median(r):>8.4f} {np.mean(r):>8.4f} {np.percentile(r,75):>8.4f} {np.max(r):>8.4f}')

# Also: our submission ratio (pred_mar25 / feb_25)
sub = pd.read_csv('test.csv').sort_values('new_id').reset_index(drop=True)
feb25 = df[df['period']==26].sort_values('new_id').reset_index(drop=True)
assert (sub['new_id'].values == feb25['new_id'].values).all()
pred_ratio = sub['rto'].values / feb25['rto'].values
print(f'\nOur submission pred_mar2025/feb_2025:')
print(f'  n={len(pred_ratio)} median={np.median(pred_ratio):.4f} mean={np.mean(pred_ratio):.4f} '
      f'p25={np.percentile(pred_ratio,25):.4f} p75={np.percentile(pred_ratio,75):.4f}')

# ══════════════════════════════════════════════════════════════════════════════
# SEASONAL PROFILE: median and sum RTO per period
# ══════════════════════════════════════════════════════════════════════════════
print('\n=== SEASONAL PROFILE: RTO BY PERIOD ===')
profile = df.groupby(['period','god','mesyac'])['rto'].agg(
    median='median', mean='mean', total='sum', n='count'
).reset_index().sort_values('period')

print(f'{"period":>8} {"год":>5} {"мес":>4} {"median":>14} {"mean":>14} {"sum":>18} {"n":>7}')
for _, row in profile.iterrows():
    print(f'{int(row.period):>8} {int(row.god):>5} {int(row.mesyac):>4} '
          f'{row["median"]:>14.2f} {row["mean"]:>14.2f} '
          f'{row["total"]:>18.2f} {int(row.n):>7}')

# Year-over-year: compare same month 2024 vs 2023
print('\n=== YoY SAME-MONTH COMPARISON (2024 vs 2023) ===')
print(f'{"month":>6} {"med_2023":>12} {"med_2024":>12} {"yoy_ratio":>10}')
for m in range(1, 13):
    p23 = m
    p24 = 12 + m
    if p24 > 26: break
    med23 = df[df['period']==p23]['rto'].median()
    med24 = df[df['period']==p24]['rto'].median()
    print(f'{m:>6} {med23:>12.2f} {med24:>12.2f} {med24/med23:>10.4f}')

# 2025 vs 2024
print('\n=== 2025 vs 2024 SAME-MONTH COMPARISON ===')
print(f'{"month":>6} {"med_2024":>12} {"med_2025":>12} {"yoy_ratio":>10}')
for m in range(1, 3):
    p24 = 12 + m
    p25 = 24 + m
    med24 = df[df['period']==p24]['rto'].median()
    med25 = df[df['period']==p25]['rto'].median()
    print(f'{m:>6} {med24:>12.2f} {med25:>12.2f} {med25/med24:>10.4f}')

# ══════════════════════════════════════════════════════════════════════════════
# ВЕРСИЯ 1: LB SUBSAMPLING SIMULATION ON FOLD C
# ══════════════════════════════════════════════════════════════════════════════
print('\n=== ВЕРСИЯ 1: LB SUBSAMPLING SIMULATION (FOLD C) ===')

tr = df[df['period']<=25].copy()
model_c = lgb.LGBMRegressor(**PARAMS)
model_c.fit(tr[ALL_F], tr['rto'].values, categorical_feature=BASE_CAT)

target_c = df[df['period']==26].sort_values('new_id')
y_c = target_c['rto'].values
preds_c = model_c.predict(target_c[ALL_F])
ape_c = np.abs(preds_c - y_c) / y_c  # per-store APE

print(f'Full fold C MAPE: {mape(y_c, preds_c):.4f}%')
print()

rng = np.random.RandomState(42)
n_total = len(y_c)

print(f'{"fraction":>10} {"n_stores":>10} {"mean_MAPE":>12} {"std_MAPE":>10} {"min_MAPE":>10} '
      f'{"p5":>8} {"p25":>8} {"p75":>8} {"p95":>8} {"max_MAPE":>10}')
for frac in [0.05, 0.10, 0.20, 0.50, 1.00]:
    n_sub = max(1, int(n_total * frac))
    sub_mapes = []
    n_iter = 1 if frac == 1.00 else 50
    for _ in range(n_iter):
        idx = rng.choice(n_total, n_sub, replace=False)
        sub_mapes.append(np.mean(ape_c[idx]) * 100)
    sub_mapes = np.array(sub_mapes)
    print(f'{frac:>10.0%} {n_sub:>10} {sub_mapes.mean():>12.4f} {sub_mapes.std():>10.4f} '
          f'{sub_mapes.min():>10.4f} {np.percentile(sub_mapes,5):>8.4f} '
          f'{np.percentile(sub_mapes,25):>8.4f} {np.percentile(sub_mapes,75):>8.4f} '
          f'{np.percentile(sub_mapes,95):>8.4f} {sub_mapes.max():>10.4f}')

# ══════════════════════════════════════════════════════════════════════════════
# ВЕРСИЯ 2: PERSIST FOR 68 IN MARCH 2025
# ══════════════════════════════════════════════════════════════════════════════
print('\n=== ВЕРСИЯ 2: PERSIST VS MODEL FOR 68 OUTLIERS (MARCH 2025) ===')

# 68 outliers: feb25 ratio < 0.65 * mean_hist_p1-25
rto_feb25 = df[df['period']==26].set_index('new_id')['rto']
mean_25   = df[df['period']<=25].groupby('new_id')['rto'].mean()
ratio_feb = rto_feb25 / mean_25
outlier68 = ratio_feb[ratio_feb < 0.65].index.tolist()

sub_model = sub.set_index('new_id')['rto']   # current test.csv (model pred)

# Persist: lag_1 for march 2025 = feb25 RTO
persist_pred = rto_feb25

model_sum  = sub_model.loc[outlier68].sum()
persist_sum= persist_pred.loc[outlier68].sum()
model_mean_68  = sub_model.loc[outlier68].mean()
persist_mean_68= persist_pred.loc[outlier68].mean()

model_total_mean   = sub_model.mean()
persist_total_mean = sub_model.copy()
persist_total_mean.loc[outlier68] = persist_pred.loc[outlier68]
persist_total_mean = persist_total_mean.mean()

print(f'68 outlier stores:')
print(f'  Model pred mean:   {model_mean_68:>14,.2f}')
print(f'  Persist pred mean: {persist_mean_68:>14,.2f}')
print(f'  Delta (persist-model): {persist_mean_68-model_mean_68:>14,.2f}  '
      f'({(persist_mean_68/model_mean_68-1)*100:+.2f}%)')
print(f'\nAll 18657 stores — effect of swapping 68 to persist:')
print(f'  Model pred mean:          {model_total_mean:>14,.2f}')
print(f'  After swap to persist 68: {persist_total_mean:>14,.2f}')
print(f'  Delta mean RTO:           {persist_total_mean-model_total_mean:>14,.2f}  '
      f'({(persist_total_mean/model_total_mean-1)*100:+.4f}%)')

# Per-store detail for 68
print(f'\n{"new_id":>7} {"feb25_rto":>13} {"model_pred":>13} {"persist_pred":>13} '
      f'{"model/feb":>10} {"persist/feb":>12}')
for sid in sorted(outlier68):
    fb  = rto_feb25.loc[sid]
    mp  = sub_model.loc[sid]
    pp  = persist_pred.loc[sid]
    print(f'{sid:>7} {fb:>13,.0f} {mp:>13,.0f} {pp:>13,.0f} '
          f'{mp/fb:>10.3f} {pp/fb:>12.3f}')

print('\nDONE')
sys.stdout.close()
