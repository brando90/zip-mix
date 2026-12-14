
import pandas as pd, numpy as np, json
d=pd.read_csv('results/tests.csv'); d=d[d.aggregation=='zipfit_mean']
g=d.groupby('corpus').agg(top_min=('gap_topical','min'),top_max=('gap_topical','max'),web_min=('gap_nt_web','min'),web_max=('gap_nt_web','max'),fic_min=('gap_nt_fiction','min'),fic_max=('gap_nt_fiction','max'),exw_min=('gap_excess_nt_web','min'),exw_med=('gap_excess_nt_web','median'),exw_max=('gap_excess_nt_web','max'),ratio_med=('ratio_nt_web','median'),sp_web=('spearman_nt_web_cr','median'),sp_top=('spearman_topical_cr','median'),sp_exw=('spearman_excess_nt_web_cr','median'))
pd.set_option('display.width',250); print(g.round(5))
print(d.groupby(['corpus','family']).ratio_nt_web.median().round(3))
print('excess web pass count per corpus x suite (seeds):'); d['pw']=(d.gap_excess_nt_web>0)&(d.p_excess_nt_web<0.05); print(d.pivot_table(index='corpus',columns='suite',values='pw',aggfunc='sum'))
print('nt_web gap p<0.05 draws', int(((d.gap_nt_web>0)&(d.p_nt_web<0.05)).groupby([d.corpus,d.seed]).first().sum()), 'of 9')
# independent recompute: raw CSVs, hard-coded P7 edges, plain pandas
E=[0.50,0.60,0.67,0.73,0.80,0.90]; out=[]
for c in ['fineweb_edu','dclm','pile']:
  for s in [42,123,456]:
    pub=pd.read_csv('../02_alignment_prior_analysis/phase3_4_length_controlled/results/scores_%s_seed%d.csv'%(c,s)); nt=pd.read_csv('results/nt_scores_%s_seed%d.csv'%(c,s))
    assert (pub.window_sha256==nt.window_sha256).all()
    b=np.digitize(nt.cr_lz4_win.values,E); mid=np.isin(b,[3,4]); hi=np.isin(b,[5,6])
    for suite in ['l1_mmlu','l2_code']:
      top=pub['s_mean_'+suite].values; web=nt['s_mean_nt_web'].values
      ref=d[(d.corpus==c)&(d.seed==s)&(d.suite==suite)].iloc[0]
      mine=(top[mid].mean()-top[hi].mean(), web[mid].mean()-web[hi].mean(), (top-web)[mid].mean()-(top-web)[hi].mean())
      out.append(max(abs(mine[0]-ref.gap_topical),abs(mine[1]-ref.gap_nt_web),abs(mine[2]-ref.gap_excess_nt_web)))
print('independent recompute max abs diff over 18 draw-suite checks:', max(out))
# also verify topical gaps match the published length-controlled report ranges (FineWeb L1 MMLU +0.00549..+0.00583)
print('fineweb l1_mmlu topical gaps', d[(d.corpus=='fineweb_edu')&(d.suite=='l1_mmlu')].gap_topical.round(5).tolist())
json.dump({'max_abs_diff':float(max(out)),'checks':len(out)},open('results/qa_recompute.json','w'))
