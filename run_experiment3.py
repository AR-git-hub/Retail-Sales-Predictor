import pandas as pd
import numpy as np
import lightgbm as lgb
import json

LOG = open('_exp3_log.txt', 'w', encoding='utf-8', buffering=1)

def log(msg):
    print(msg, flush=True)
    LOG.write(msg + '\n')
    LOG.flush()

def save(obj, path='_experiment3_results.json'):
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

# ── Base features ─────────────────────────────────────────────────────────────
log("Building base features...")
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

# Extra lags needed for configs 1-4
df['lag_12'] = g['rto'].shift(12)
df['lag_13'] = g['rto'].shift(13)

# YoY ratios (config 2, 4)
raw_ratio_yoy = df['lag_1'] / df['lag_13']
raw_ratio_mom = df['lag_1'] / df['lag_2']
# Replace inf/nan with NaN so dropna handles them
df['ratio_yoy'] = raw_ratio_yoy.replace([np.inf, -np.inf], np.nan)
df['ratio_mom'] = raw_ratio_mom.replace([np.inf, -np.inf], np.nan)

# Seasonal encoding (config 3, 4)
df['month_sin'] = np.sin(2 * np.pi * df['mesyac'] / 12)
df['month_cos'] = np.cos(2 * np.pi * df['mesyac'] / 12)

# Encode categoricals
cat_features_base = ['mesyac', 'new_id', 'open_date_cat', 'area_cat', 'region']
for c in cat_features_base:
    df[c] = df[c].astype('category')

log("Features done.")

# ── Feature configs ───────────────────────────────────────────────────────────
BASE_LAG = ['lag_1','lag_2','lag_3','lag_6',
            'rolling_mean_3','rolling_mean_6',
            'promo_lag_1','cheque_items_lag_1','cancellations_lag_1','hours_lag_1']
BASE_CAT = ['mesyac','new_id','open_date_cat','area_cat','region']
BASE_NUM = ['population','households','traffic_foot','traffic_car',
            'marketplaces_100m','medical_300m','schools_300m','stops_300m',
            'grocery_500m','pyat_500m','cashiers','alcohol_flag']

CONFIGS = {
    0: {
        'name': 'Config0 (control)',
        'extra_lag': [],
        'extra_num': [],
        'dropna_cols': BASE_LAG,
    },
    1: {
        'name': 'Config1 (+lag_12)',
        'extra_lag': ['lag_12'],
        'extra_num': [],
        'dropna_cols': BASE_LAG + ['lag_12'],
    },
    2: {
        'name': 'Config2 (+lag_12+ratios)',
        'extra_lag': ['lag_12'],
        'extra_num': ['ratio_yoy', 'ratio_mom'],
        'dropna_cols': BASE_LAG + ['lag_12', 'ratio_yoy', 'ratio_mom'],
    },
    3: {
        'name': 'Config3 (+sin/cos)',
        'extra_lag': [],
        'extra_num': ['month_sin', 'month_cos'],
        'dropna_cols': BASE_LAG,
    },
    4: {
        'name': 'Config4 (all)',
        'extra_lag': ['lag_12'],
        'extra_num': ['ratio_yoy', 'ratio_mom', 'month_sin', 'month_cos'],
        'dropna_cols': BASE_LAG + ['lag_12', 'ratio_yoy', 'ratio_mom'],
    },
}

# ── Folds & params ────────────────────────────────────────────────────────────
folds = [('A', 23, 24), ('B', 24, 25), ('C', 25, 26)]

BASE_PARAMS = dict(
    objective='regression',
    num_leaves=63, learning_rate=0.05, n_estimators=2000,
    min_child_samples=50, feature_fraction=0.8,
    bagging_fraction=0.8, bagging_freq=5,
    verbose=-1, random_state=42,
)

def mape(y_true, y_pred):
    return float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)

# ── Run ───────────────────────────────────────────────────────────────────────
results = {}
train_rows_config0 = None  # for row-loss comparison

for cfg_id, cfg in CONFIGS.items():
    log(f"\n{'='*60}")
    log(f"=== {cfg['name']} ===")

    all_features = BASE_LAG + cfg['extra_lag'] + BASE_CAT + BASE_NUM + cfg['extra_num']
    dropna_cols  = cfg['dropna_cols']

    mapes = {}
    train_rows_per_fold = {}

    for fn, tm, tp in folds:
        tr = df[df['period'] <= tm].dropna(subset=dropna_cols).copy()
        te = df[df['period'] == tp].copy()

        n_tr = len(tr)
        train_rows_per_fold[fn] = n_tr

        log(f"  Fold {fn}: train_rows={n_tr:,}  fitting...")

        model = lgb.LGBMRegressor(**BASE_PARAMS)
        model.fit(tr[all_features], tr['rto'].values,
                  categorical_feature=BASE_CAT)
        preds = model.predict(te[all_features])
        m = mape(te['rto'].values, preds)
        mapes[fn] = m
        log(f"  Fold {fn}: MAPE={m:.4f}%")

    # Row-loss vs config 0
    if cfg_id == 0:
        train_rows_config0 = train_rows_per_fold.copy()
        row_loss_str = "baseline"
    else:
        losses = {fn: train_rows_config0[fn] - train_rows_per_fold[fn] for fn in ['A','B','C']}
        row_loss_str = str(losses)

    vals = [mapes['A'], mapes['B'], mapes['C']]
    log(f"  Mean={np.mean(vals):.4f}%  Std={np.std(vals):.4f}%  row_loss_vs_cfg0={row_loss_str}")

    results[str(cfg_id)] = {
        'name': cfg['name'],
        'mapes': mapes,
        'mean': round(float(np.mean(vals)), 4),
        'std':  round(float(np.std(vals)),  4),
        'train_rows': train_rows_per_fold,
        'row_loss_vs_cfg0': row_loss_str,
    }
    save(results)

# ── Summary table ─────────────────────────────────────────────────────────────
log("\n\n=== SUMMARY TABLE ===")
log(f"{'Config':<30} {'FoldA':>8} {'FoldB':>8} {'FoldC':>8} {'Mean':>8} {'Std':>8} {'TrainA':>9} {'TrainB':>9} {'TrainC':>9}")
for cfg_id in range(5):
    r = results[str(cfg_id)]
    m = r['mapes']
    tr = r['train_rows']
    log(f"{r['name']:<30} {m['A']:>8.4f} {m['B']:>8.4f} {m['C']:>8.4f} "
        f"{r['mean']:>8.4f} {r['std']:>8.4f} "
        f"{tr['A']:>9,} {tr['B']:>9,} {tr['C']:>9,}")

log("\nRow loss vs Config0:")
for cfg_id in range(1, 5):
    log(f"  {results[str(cfg_id)]['name']}: {results[str(cfg_id)]['row_loss_vs_cfg0']}")

LOG.close()
log("DONE")
