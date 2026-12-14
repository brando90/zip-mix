# Independent recompute of Exp11 headline numbers from raw per-cell metrics.json (no shared code with analyze.py)
import json, glob, os, math, random, sys
HERE = os.path.dirname(os.path.abspath(__file__))
base = os.path.join(HERE, 'results', 'measured')
ref = json.load(open(os.path.join(base, 'analysis.json')))
def sign_p(neg, pos):
    n = neg + pos; k = min(neg, pos)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
C = [('G1','doge_tilt4x','doge',0),('G2','doge_tilt4x','doge_tilt4x_shuffled',0),('G3','doge_tilt4x','doge_tfidf_tilt4x',0),
     ('broad','doge_tilt4x','doge',1),('wdc_vs_tok','within_domain_conditional','token_proportional',0),
     ('zip_vs_tfidf_pop','within_domain_conditional','within_tfidf_tilt4x',0),('tfidf_doge_vs_doge','doge_tfidf_tilt4x','doge',0),
     ('tfidf_doge_vs_doge_broad','doge_tfidf_tilt4x','doge',1),('db_vs_doge_t','zipmix_domain_bin','doge',0),
     ('db_vs_doge_b','zipmix_domain_bin','doge',1),('db_vs_dm_t','zipmix_domain_bin','domain_matched_zipmix',0)]
out = {}; maxdiff = 0.0
for t in ('legal_patent', 'code_qa'):
    cells = {}
    for f in glob.glob(os.path.join(base, t, 'shard*', '*_seed*', 'metrics.json')):
        m = json.load(open(f)); assert m['status'] == 'complete'
        cells[(m['arm'], m['seed'])] = (m['metrics']['fresh_target']['nll'], m['metrics']['fresh_broad']['nll'])
    assert len(cells) == 108, (t, len(cells))
    out[t] = {}; ps = []
    for name, a, b, j in C:
        seeds = sorted(s for (x, s) in cells if x == a)
        d = [cells[(a, s)][j] - cells[(b, s)][j] for s in seeds]
        neg = sum(x < 0 for x in d); pos = sum(x > 0 for x in d)
        rng = random.Random(1234); n = len(d)
        bs = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(20000))
        mean = sum(d) / n
        out[t][name] = dict(n=n, mean=round(mean, 5), ci95=[round(bs[499], 5), round(bs[19499], 5)], neg=neg, pos=pos, sign_p=sign_p(neg, pos))
        maxdiff = max(maxdiff, abs(mean - ref[t][name]['mean']), abs(sign_p(neg, pos) - ref[t][name]['sign_p']))
        print(t, name, out[t][name])
fam = sorted([(out[t][g]['sign_p'], t, g) for t in out for g in ('G1', 'G2', 'G3')])
run = 0.0
for i, (p, t, g) in enumerate(fam):
    run = max(run, min(1.0, (6 - i) * p)); out[t][g]['holm_sign_p'] = run
    maxdiff = max(maxdiff, abs(run - ref[t][g]['holm_sign_p']))
out['max_abs_diff_vs_analysis_json_mean_signp_holm'] = maxdiff
print('max_abs_diff', maxdiff)
json.dump(out, open(os.path.join(base, 'qa_recompute.json'), 'w'), indent=2)
