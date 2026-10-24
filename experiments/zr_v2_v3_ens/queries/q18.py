import time, json
import lightgbm as lgb
t0 = time.time()
ALLF = json.load(open('/home/aiuser/work/agent/all_feats_v2.json'))
K2 = len(ALLF)
# train-only (<= 2023) linear + GBDT, same recipe as the final fit, exported for an honest out-of-sample comparison
W_tr2 = pooled_ridge(X74, y, slot_i, tr)
json.dump({k: [float(v) for v in W_tr2[:, i]] for i, k in enumerate(ALLF)}, open('/home/aiuser/work/agent/final_linear_v2tr.json', 'w'))
params = dict(objective='regression', learning_rate=0.1, num_leaves=15, min_data_in_leaf=5000, feature_fraction=0.7, bagging_fraction=0.5,
              bagging_freq=1, lambda_l2=20.0, num_threads=8, verbose=-1, seed=7, deterministic=True, force_row_wise=True)
bst2 = lgb.train(params, lgb.Dataset(X74[tr], y[tr], free_raw_data=False), num_boost_round=120)
trees2 = [flatten(t['tree_structure']) for t in bst2.dump_model()['tree_info']]
json.dump(trees2, open('/home/aiuser/work/agent/final_trees_v2tr.json', 'w'))
smp = np.random.default_rng(2).choice(np.nonzero(va)[0], 200000, replace=False)
a = bst2.predict(X74[smp].astype(np.float64)); b = np_predict(X74[smp].astype(np.float64), trees2)
print('train-only export: numpy vs lightgbm max|diff|', float(np.abs(a - b).max()), 'trees', len(trees2), 'sec', round(time.time() - t0, 1))
