import pandas as pd, numpy as np, lightgbm as lgb, sys
sys.stdout = open('_weight_log.txt', 'w', encoding='utf-8', buffering=1)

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

BASELINE = {'S': 4.2065, 'B': 4.7573, 'C': 5.8475}

def mape(yt, yp):
    return float(np.mean(np.abs((np.array(yt)-np.array(yp))/np.array(yt)))*100)

def build_pred_rows(df_all, prev_period, target_mesyac):
    base = df_all[df_all['period']==prev_period].copy().sort_values('new_id').reset_index(drop=True)
    stores = base['new_id'].values; tp = prev_period + 1
    def rto_at(per): return df_all[df_all['period']==per].set_index('new_id')['rto'].reindex(stores).values
    def op_at(per,col): return df_all[df_all['period']==per].set_index('new_id')[col].reindex(stores).values
    lag1=rto_at(tp-1); lag2=rto_at(tp-2); lag3=rto_at(tp-3); lag6=rto_at(tp-6)
    rm3=np.mean(np.column_stack([lag1,lag2,lag3]),axis=1)
    rm6=np.nanmean(np.column_stack([rto_at(tp-i) for i in range(1,7)]),axis=1)
    base['lag_1']=lag1; base['lag_2']=lag2; base['lag_3']=lag3; base['lag_6']=lag6
    base['rolling_mean_3']=rm3; base['rolling_mean_6']=rm6
    base['promo_lag_1']=op_at(tp-1,'promo'); base['cheque_items_lag_1']=op_at(tp-1,'cheque_items')
    base['cancellations_lag_1']=op_at(tp-1,'cancellations'); base['hours_lag_1']=op_at(tp-1,'hours')
    cats = df_all['mesyac'].cat.categories
    base['mesyac'] = pd.Categorical(np.full(len(base), target_mesyac, dtype=cats.dtype), categories=cats)
    return base

folds = [('S', 14, 15, 3, 14), ('B', 24, 25, 1, 24), ('C', 25, 26, 2, 25)]

# Weighting schemes
def get_weights(tr, scheme):
    p = tr['period'].values
    if scheme == 'equal':
        return np.ones(len(tr))
    elif scheme == 'linear':
        return p.astype(float)
    elif scheme == 'exp_soft':
        return 1.05 ** p
    elif scheme == 'last12':
        max_p = p.max()
        return (p >= max_p - 11).astype(float)
    else:
        raise ValueError(scheme)

schemes = ['equal', 'linear', 'exp_soft', 'last12']

# ── Run all schemes on all folds ─────────────────────────────────────────────
results = {s: {} for s in schemes}

print(f'{"Scheme":<12} {"Fold":>5} {"MAPE":>10} {"vs_baseline":>12}')
print('-' * 45)

for scheme in schemes:
    for fn, tm, tp, mes, prev_p in folds:
        tr = df[df['period'] <= tm].copy()
        w  = get_weights(tr, scheme)

        if scheme == 'last12':
            # Filter to last 12 periods only
            max_p = tr['period'].max()
            tr = tr[tr['period'] >= max_p - 11].copy()
            w  = np.ones(len(tr))

        model = lgb.LGBMRegressor(**PARAMS)
        model.fit(tr[ALL_F], tr['rto'].values,
                  sample_weight=w if scheme != 'last12' else None,
                  categorical_feature=BASE_CAT)

        pred_rows = build_pred_rows(df, prev_p, mes)
        target_df = df[df['period'] == tp].sort_values('new_id')
        preds = model.predict(pred_rows[ALL_F])
        y     = target_df['rto'].values
        m     = mape(y, preds)
        results[scheme][fn] = m
        delta = m - BASELINE[fn]
        print(f'{scheme:<12} {fn:>5} {m:>10.4f}% {delta:>+11.4f}%')
    vals = [results[scheme][fn] for fn in ['S','B','C']]
    print(f'{scheme:<12} {"MEAN":>5} {np.mean(vals):>10.4f}% {"":>12}')
    print(f'{scheme:<12} {"STD":>5} {np.std(vals):>10.4f}% {"":>12}')
    print()

# ── Summary table ─────────────────────────────────────────────────────────────
print('\n=== SUMMARY TABLE ===')
print(f'{"Scheme":<12} {"S":>10} {"B":>10} {"C":>10} {"Mean":>10} {"Std":>10}')
for scheme in schemes:
    vals = [results[scheme][fn] for fn in ['S','B','C']]
    print(f'{scheme:<12} {vals[0]:>10.4f} {vals[1]:>10.4f} {vals[2]:>10.4f} '
          f'{np.mean(vals):>10.4f} {np.std(vals):>10.4f}')
print(f'{"BASELINE":<12} {BASELINE["S"]:>10.4f} {BASELINE["B"]:>10.4f} {BASELINE["C"]:>10.4f} '
      f'{np.mean(list(BASELINE.values())):>10.4f}')

# ── Criterion check ───────────────────────────────────────────────────────────
print('\n=== CRITERION CHECK ===')
print('Criterion: improves fold C AND does not worsen fold S by more than 0.1%')
passing = []
for scheme in ['linear', 'exp_soft', 'last12']:
    c_ok = results[scheme]['C'] < BASELINE['C']
    s_ok = results[scheme]['S'] <= BASELINE['S'] + 0.1
    status = 'PASS' if (c_ok and s_ok) else 'FAIL'
    print(f'{scheme:<12}: C={results[scheme]["C"]:.4f}% (base {BASELINE["C"]:.4f}%, {"improved" if c_ok else "NOT improved"})  '
          f'S={results[scheme]["S"]:.4f}% (base {BASELINE["S"]:.4f}%, {"OK" if s_ok else "TOO WORSE"})  --> {status}')
    if c_ok and s_ok:
        passing.append(scheme)

print(f'\nPassing schemes: {passing if passing else "NONE"}')

# ── Apply best passing scheme to full data and regenerate submission ──────────
if passing:
    # Pick scheme with lowest fold C MAPE among passing
    best = min(passing, key=lambda s: results[s]['C'])
    print(f'\nBest passing scheme: {best}  (C MAPE={results[best]["C"]:.4f}%)')

    print('\n=== GENERATING FIXED SUBMISSION WITH BEST SCHEME ===')
    tr_full = df.copy()
    w_full = get_weights(tr_full, best)
    if best == 'last12':
        max_p = tr_full['period'].max()
        tr_full = tr_full[tr_full['period'] >= max_p - 11].copy()
        w_full = None

    model_full = lgb.LGBMRegressor(**PARAMS)
    model_full.fit(tr_full[ALL_F], tr_full['rto'].values,
                   sample_weight=w_full if best != 'last12' else None,
                   categorical_feature=BASE_CAT)

    pred_rows_27 = build_pred_rows(df, 26, 3)
    stores_27    = pred_rows_27['new_id'].values
    preds_27     = model_full.predict(pred_rows_27[ALL_F])

    # Sanity checks
    print(f'Rows: {len(preds_27)}')
    print(f'NaN:  {np.isnan(preds_27).sum()}')
    print(f'<=0:  {(preds_27 <= 0).sum()}')

    feb25 = df[df['period']==26].sort_values('new_id')['rto'].values
    old_sub = pd.read_csv('test.csv').sort_values('new_id')['rto'].values
    new_ratio = preds_27 / feb25
    old_ratio = old_sub / feb25

    print(f'\nDistribution comparison:')
    print(f'{"":25} {"new_pred":>14} {"old_pred":>14} {"feb25":>14}')
    for lbl, fn2 in [('min',np.min),('p25',lambda v:np.percentile(v,25)),
                    ('median',np.median),('mean',np.mean),
                    ('p75',lambda v:np.percentile(v,75)),('max',np.max)]:
        print(f'{lbl:<25} {fn2(preds_27):>14.2f} {fn2(old_sub):>14.2f} {fn2(feb25):>14.2f}')

    print(f'\nMedian pred/feb25: new={np.median(new_ratio):.4f}  old={np.median(old_ratio):.4f}')
    print(f'Mean   pred/feb25: new={np.mean(new_ratio):.4f}  old={np.mean(old_ratio):.4f}')

    # Save
    sub = pd.DataFrame({'new_id': stores_27, 'rto': preds_27})
    sub.to_csv('test.csv', index=False)
    print(f'\nSaved test.csv: {len(sub)} rows')
else:
    print('\nNo scheme passes criterion — test.csv unchanged.')

print('\nDONE')
sys.stdout.close()
