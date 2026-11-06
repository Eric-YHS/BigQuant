import re, sys
rows = []
for l in open(sys.argv[1]):
    m = dict(re.findall(r"(IC|IR|SR|TO|MDD)=([0-9.]+)", l))
    if len(m) < 5:
        continue
    n = l.split()[1]
    m = {k: float(v) for k, v in m.items()}
    m['p2'] = .664 * m['IR'] - .183 * m['TO'] - .336 * m['MDD']
    rows.append((n, m))
rows.sort(key=lambda x: -x[1]['p2'])
for n, m in rows[:int(sys.argv[2]) if len(sys.argv) > 2 else 20]:
    print('%-24s IC=%.4f IR=%.3f SR=%.1f TO=%.4f MDD=%.4f p2=%.4f' % (n, m['IC'], m['IR'], m['SR'], m['TO'], m['MDD'], m['p2']))
