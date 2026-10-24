import json
names = pd.read_csv('/tmp/panel/pool_v2.csv').iloc[:, 0].tolist()
trd = np.where(P.days.year <= 2023)[0]
W_tr = np.nanmean(BETA[trd], axis=0)
W_all = np.nanmean(BETA, axis=0)
print('K', len(names), 'W shape', W_tr.shape)
json.dump(names, open('/home/aiuser/work/agent/final_feats_v1.json', 'w'))
json.dump({k: [float(x) for x in W_tr[:, i]] for i, k in enumerate(names)}, open('/home/aiuser/work/agent/final_w_tr_v1.json', 'w'))
json.dump({k: [float(x) for x in W_all[:, i]] for i, k in enumerate(names)}, open('/home/aiuser/work/agent/final_w_all_v1.json', 'w'))
sc = np.abs(W_tr).mean(0)
print(pd.Series(sc, index=names).sort_values(ascending=False).round(4).head(12).to_string())
