import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd, wgrid
s1, vol = wgrid.load(sys.argv[1])
pool = s1.groupby('date').size()
for t in (0.35, 0.37, 0.39):
    c = wgrid.trim(s1, t).groupby('date').size()
    print(t, 'min', c.min(), 'sections<180', int((c < 180).sum()), 'of', len(c), 'base<300', int((pool < 300).sum()), 'base min', pool.min())
