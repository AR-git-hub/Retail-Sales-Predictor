import pandas as pd, numpy as np, lightgbm as lgb, sys
sys.stdout = open('_rev2.txt', 'w', encoding='utf-8')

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

def mape_group(actual, preds, ids):
    a = actual.loc[ids].values
    p = preds.loc[ids].values
    return float(np.mean(np.abs((a - p) / a)) * 100)

# ── PART 3: FOLD C — MODEL vs PERSISTENCE ─────────────────────────────────────
print('=== PART 3: FOLD C — MODEL vs PERSISTENCE FOR CRASHED STORES ===')

# Identify crash in period 25 (Jan 2025) vs mean of periods 1..24
jan25      = df[df['period']==25].set_index('new_id')['rto']
mean_hist  = df[df['period']<=24].groupby('new_id')['rto'].mean()
ratio_jan  = jan25 / mean_hist

crashed_stores = ratio_jan[ratio_jan < 0.65].index.tolist()
normal_stores  = ratio_jan[ratio_jan >= 0.65].index.tolist()

print(f'Stores with crashed Jan-2025 (ratio<0.65): {len(crashed_stores)}')
print(f'Stores with normal Jan-2025:               {len(normal_stores)}')

# Train fold C model (periods 1..25)
tr = df[df['period'] <= 25].copy()
model = lgb.LGBMRegressor(**PARAMS)
model.fit(tr[ALL_F], tr['rto'].values, categorical_feature=BASE_CAT)

# Targets: period 26 (Feb 2025)
target   = df[df['period'] == 26].sort_values('new_id')
y_actual = target.set_index('new_id')['rto']

preds_model = pd.Series(
    model.predict(target[ALL_F]),
    index=target['new_id'].values
)
lag1_vals = target.set_index('new_id')['lag_1']  # = Jan 2025 RTO

# ── Overall ───────────────────────────────────────────────────────────────────
print(f'\nAll 18657 stores:')
print(f'  Model MAPE:       {mape_group(y_actual, preds_model, y_actual.index):.4f}%')
print(f'  Persistence MAPE: {mape_group(y_actual, lag1_vals,   y_actual.index):.4f}%')

# ── Crashed stores ────────────────────────────────────────────────────────────
if crashed_stores:
    m_m = mape_group(y_actual, preds_model, crashed_stores)
    m_p = mape_group(y_actual, lag1_vals,   crashed_stores)
    print(f'\nCrashed-Jan stores (n={len(crashed_stores)}):')
    print(f'  Model MAPE:       {m_m:.4f}%')
    print(f'  Persistence MAPE: {m_p:.4f}%')

    # Actual Feb outcome for crashed-Jan stores
    feb25_ratio = y_actual.loc[crashed_stores] / mean_hist.loc[crashed_stores]
    reverted  = (feb25_ratio > 0.80).sum()
    persisted = (feb25_ratio < 0.65).sum()
    mid_band  = ((feb25_ratio >= 0.65) & (feb25_ratio <= 0.80)).sum()
    print(f'\n  Actual Feb-2025 outcome:')
    print(f'    Reverted  (Feb>0.80*hist): {reverted}  ({100*reverted/len(crashed_stores):.1f}%)')
    print(f'    Middle    (0.65-0.80):     {mid_band}   ({100*mid_band/len(crashed_stores):.1f}%)')
    print(f'    Persisted (Feb<0.65*hist): {persisted}  ({100*persisted/len(crashed_stores):.1f}%)')

    # Sub-group: actually persisted
    actual_pers = [s for s in crashed_stores if (y_actual.loc[s]/mean_hist.loc[s]) < 0.65]
    actual_rev  = [s for s in crashed_stores if (y_actual.loc[s]/mean_hist.loc[s]) > 0.80]
    if actual_pers:
        print(f'\n  Among actually-persisted (n={len(actual_pers)}):')
        print(f'    Model MAPE:       {mape_group(y_actual, preds_model, actual_pers):.4f}%')
        print(f'    Persistence MAPE: {mape_group(y_actual, lag1_vals,   actual_pers):.4f}%')
    if actual_rev:
        print(f'\n  Among actually-reverted (n={len(actual_rev)}):')
        print(f'    Model MAPE:       {mape_group(y_actual, preds_model, actual_rev):.4f}%')
        print(f'    Persistence MAPE: {mape_group(y_actual, lag1_vals,   actual_rev):.4f}%')

# ── Normal stores ─────────────────────────────────────────────────────────────
print(f'\nNormal-Jan stores (n={len(normal_stores)}):')
print(f'  Model MAPE:       {mape_group(y_actual, preds_model, normal_stores):.4f}%')
print(f'  Persistence MAPE: {mape_group(y_actual, lag1_vals,   normal_stores):.4f}%')

# ── Severe crash (<0.50) ──────────────────────────────────────────────────────
severe = ratio_jan[ratio_jan < 0.50].index.tolist()
if severe:
    print(f'\nSeverely-crashed Jan stores ratio<0.50 (n={len(severe)}):')
    print(f'  Model MAPE:       {mape_group(y_actual, preds_model, severe):.4f}%')
    print(f'  Persistence MAPE: {mape_group(y_actual, lag1_vals,   severe):.4f}%')

sys.stdout.flush()
sys.stdout.close()
