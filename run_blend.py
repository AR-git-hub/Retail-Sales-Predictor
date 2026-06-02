import pandas as pd, numpy as np, lightgbm as lgb, sys
sys.stdout = open('_blend_log.txt', 'w', encoding='utf-8', buffering=1)
import sys as _sys; _sys.stderr = sys.stdout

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

def mape(y_true, y_pred):
    return float(np.mean(np.abs((np.array(y_true) - np.array(y_pred)) / np.array(y_true))) * 100)

def mape_ids(actual_s, preds_s, ids):
    return mape(actual_s.loc[ids].values, preds_s.loc[ids].values)

# ── Fold definitions ──────────────────────────────────────────────────────────
# (fold_name, train_max, target_period, prev_period_for_crash_detection)
# crash detected in the LAST training month (prev_period = train_max)
folds = [
    ('S', 14, 15, 14),   # crash in period 14 (Feb-2024)
    ('B', 24, 25, 24),   # crash in period 24 (Dec-2024)
    ('C', 25, 26, 25),   # crash in period 25 (Jan-2025)
]

results = {}

print('=== PARTS 1-3: BLEND ANALYSIS ON FOLDS S, B, C ===\n')

for fn, tm, tp, crash_period in folds:
    print(f'--- FOLD {fn} (train<=p{tm}, target=p{tp}, crash_in=p{crash_period}) ---')

    # Identify crashed stores: RTO(crash_period) < 0.65 * mean(periods < crash_period)
    rto_crash = df[df['period']==crash_period].set_index('new_id')['rto']
    mean_hist  = df[df['period'] < crash_period].groupby('new_id')['rto'].mean()
    ratio_last = rto_crash / mean_hist
    crashed    = ratio_last[ratio_last < 0.65].index.tolist()
    normal     = ratio_last[ratio_last >= 0.65].index.tolist()
    print(f'  Crashed stores (ratio<0.65): {len(crashed)}')
    print(f'  Normal stores:               {len(normal)}')

    # Train model
    tr = df[df['period'] <= tm].copy()
    model = lgb.LGBMRegressor(**PARAMS)
    model.fit(tr[ALL_F], tr['rto'].values, categorical_feature=BASE_CAT)
    print(f'  Model trained.')

    # Target
    target   = df[df['period'] == tp].sort_values('new_id')
    y_actual = target.set_index('new_id')['rto']
    preds_m  = pd.Series(model.predict(target[ALL_F]), index=target['new_id'].values)
    lag1_tgt = target.set_index('new_id')['lag_1']  # = RTO of crash_period

    preds_p  = lag1_tgt                              # persistence = lag_1
    preds_bl = (preds_m + preds_p) / 2              # blend

    all_ids = y_actual.index.tolist()

    # Part 1: Strategies on crashed group + subgroups
    if crashed:
        m_m  = mape_ids(y_actual, preds_m,  crashed)
        m_p  = mape_ids(y_actual, preds_p,  crashed)
        m_bl = mape_ids(y_actual, preds_bl, crashed)
        print(f'\n  Crashed group (n={len(crashed)}):')
        print(f'    model:   {m_m:.4f}%')
        print(f'    persist: {m_p:.4f}%')
        print(f'    blend:   {m_bl:.4f}%')

        # Subgroups by actual outcome
        feb_ratio = y_actual.loc[crashed] / mean_hist.loc[crashed]
        act_rev  = [s for s in crashed if feb_ratio.loc[s] > 0.80]
        act_pers = [s for s in crashed if feb_ratio.loc[s] < 0.65]
        act_mid  = [s for s in crashed if 0.65 <= feb_ratio.loc[s] <= 0.80]
        print(f'  Actual outcome: reverted={len(act_rev)}, middle={len(act_mid)}, persisted={len(act_pers)}')
        for subname, sub_ids in [('  reverted', act_rev), ('  persisted', act_pers), ('  middle', act_mid)]:
            if sub_ids:
                print(f'    {subname} (n={len(sub_ids)}): '
                      f'model={mape_ids(y_actual,preds_m,sub_ids):.4f}% '
                      f'persist={mape_ids(y_actual,preds_p,sub_ids):.4f}% '
                      f'blend={mape_ids(y_actual,preds_bl,sub_ids):.4f}%')

    # Part 2/3: Overall MAPE — pure model vs blend-for-crashed
    m_overall_model = mape(y_actual.values, preds_m.loc[all_ids].values)

    # Mixed: blend for crashed, model for normal
    preds_mixed = preds_m.copy()
    if crashed:
        preds_mixed.loc[crashed] = preds_bl.loc[crashed]
    m_overall_mixed = mape(y_actual.values, preds_mixed.loc[all_ids].values)

    print(f'\n  Overall MAPE (all 18657):')
    print(f'    pure model:           {m_overall_model:.4f}%')
    print(f'    blend-for-crashed:    {m_overall_mixed:.4f}%')
    print(f'    delta (mixed-model):  {m_overall_mixed - m_overall_model:+.4f}%')

    results[fn] = {
        'model_overall': m_overall_model,
        'mixed_overall': m_overall_mixed,
        'delta': m_overall_mixed - m_overall_model,
        'crashed': crashed,
    }
    print()

# ── Part 4: Decision + apply to March 2025 if blend doesn't hurt ─────────────
print('=== PART 4: DECISION ===')
deltas = {fn: results[fn]['delta'] for fn in ['S','B','C']}
print(f"Fold S delta: {deltas['S']:+.4f}%")
print(f"Fold B delta: {deltas['B']:+.4f}%")
print(f"Fold C delta: {deltas['C']:+.4f}%")

apply_blend = all(d <= 0 for d in deltas.values())
print(f"Criterion (blend <= model on all 3 folds): {apply_blend}")

if apply_blend:
    print('\n=== APPLYING BLEND TO 68 OUTLIER STORES IN MARCH 2025 ===')

    # Load current submission (pure model for March 2025)
    sub = pd.read_csv('test.csv').sort_values('new_id').reset_index(drop=True)
    sub = sub.set_index('new_id')

    # Identify 68 outlier stores (Feb 2025 crash: ratio_feb < 0.65 × mean_hist_p1-25)
    rto_feb = df[df['period']==26].set_index('new_id')['rto']
    mean_25 = df[df['period']<=25].groupby('new_id')['rto'].mean()
    ratio_feb = rto_feb / mean_25
    outlier68 = ratio_feb[ratio_feb < 0.65].index.tolist()
    print(f'Outlier stores (feb25 ratio<0.65): {len(outlier68)}')

    # lag_1 for March 2025 = Feb 2025 RTO
    lag1_mar = df[df['period']==26].set_index('new_id')['rto']

    # Apply blend: (model_pred + lag_1) / 2
    sub_new = sub.copy()
    old_preds = sub.copy()  # save original
    for sid in outlier68:
        sub_new.loc[sid, 'rto'] = (sub.loc[sid, 'rto'] + lag1_mar.loc[sid]) / 2

    # Sanity checks
    print(f'\nSanity checks:')
    print(f'  Rows:   {len(sub_new)}')
    print(f'  NaN:    {sub_new["rto"].isna().sum()}')
    print(f'  <=0:    {(sub_new["rto"] <= 0).sum()}')

    # Show old vs new for the 68
    print(f'\nOld (model) vs New (blend) for 68 outlier stores:')
    print(f'  new_id  feb25_actual    old_pred      new_pred   old/feb  new/feb')
    changed = sub_new.loc[outlier68, 'rto'] - sub.loc[outlier68, 'rto']
    for sid in sorted(outlier68):
        fb  = rto_feb.loc[sid]
        op  = sub.loc[sid, 'rto']
        np_ = sub_new.loc[sid, 'rto']
        print(f'  {sid:>6}  {fb:>13,.0f}  {op:>12,.0f}  {np_:>12,.0f}  {op/fb:>7.3f}  {np_/fb:>7.3f}')

    # Distribution comparison
    print(f'\nDistribution new submission:')
    vals = sub_new['rto'].values
    feb_vals = rto_feb.values
    for lbl, fn2 in [('min',np.min),('p25',lambda v:np.percentile(v,25)),
                    ('median',np.median),('mean',np.mean),
                    ('p75',lambda v:np.percentile(v,75)),('max',np.max)]:
        print(f'  {lbl:<8} pred={fn2(vals):>14.2f}  feb25={fn2(feb_vals):>14.2f}')

    # Save
    sub_new.reset_index().to_csv('test.csv', index=False)
    print(f'\nSaved test.csv: {len(sub_new)} rows')
else:
    print('Criterion NOT met — keeping pure model submission unchanged.')

print('\nDONE')
sys.stdout.close()
