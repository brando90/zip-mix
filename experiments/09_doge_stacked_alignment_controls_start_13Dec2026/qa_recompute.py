
# Independent recompute of Exp09 headline numbers from raw per-cell metrics.json (no shared code with analyze.py)
import json, glob, os, math, random, sys
base = sys.argv[1]
cells = {}
for f in glob.glob(os.path.join(base, 'shard*', '*_seed*', 'metrics.json')):
    m = json.load(open(f))
    assert m['status'] == 'complete'
    cells[(m['arm'], m['seed'])] = (m['metrics']['fresh_target']['nll'], m['metrics']['fresh_broad']['nll'])
print('cells', len(cells))
def comb(n, k): return math.comb(n, k)
def sign_p(neg, pos):
    n = neg + pos; k = min(neg, pos)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
def contrast(a, b, j):
    seeds = sorted(s for (x, s) in cells if x == a)
    d = [cells[(a, s)][j] - cells[(b, s)][j] for s in seeds]
    neg = sum(x < 0 for x in d); pos = sum(x > 0 for x in d)
    return len(d), sum(d) / len(d), neg, pos, sign_p(neg, pos)
out = {}
for a, b, j, name in [('doge_tilt4x','doge',0,'P1'),('doge_tilt4x','doge_tilt4x_shuffled',0,'P2'),('within_domain_conditional','within_tfidf_tilt4x',0,'P3'),
                      ('doge_tilt4x','doge',1,'guard'),('within_domain_conditional','within_meanzip_tilt4x',0,'max_vs_mean'),
                      ('within_domain_conditional','token_proportional',0,'wdc_vs_tok'),('zipmix_domain_bin','doge',0,'db_vs_doge_t'),
                      ('zipmix_domain_bin','doge',1,'db_vs_doge_b'),('zipmix_domain_bin','domain_matched_zipmix',0,'db_vs_dm_t')]:
    n, mean, neg, pos, p = contrast(a, b, j)
    out[name] = dict(n=n, mean=round(mean, 5), neg=neg, pos=pos, sign_p=p)
    print(name, out[name])
json.dump(out, open(os.path.join(base, 'qa_recompute.json'), 'w'), indent=2)
