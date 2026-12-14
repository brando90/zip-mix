cells complete: 72
C1_holds=True C2_holds=True C3=N1_holds_30m OVERALL=claims_survive_capacity

| Id | Contrast | Split | n | Mean | 95% CI | neg/pos | sign p | Holm p |
|---|---|---|---|---|---|---|---|---|
| C1 | within_domain_conditional - token_proportional | fresh_target | 12 | -0.03665 | [-0.04188, -0.03067] | 12/0 | 0.000488 | 0.00146 |
| C2 | doge_tilt4x - doge | fresh_target | 12 | -0.00876 | [-0.01502, -0.00318] | 9/3 | 0.146 | 0.146 |
| C3 | doge_tilt4x - doge_tfidf_tilt4x | fresh_target | 12 | +0.01687 | [+0.01286, +0.02154] | 0/12 | 0.000488 | 0.00146 |
| sec | within_domain_conditional - token_proportional | fresh_broad | 12 | -0.00197 | [-0.00723, +0.00404] | 7/5 | 0.774 | |
| sec | doge_tilt4x - doge | fresh_broad | 12 | +0.01181 | [+0.00759, +0.01584] | 1/11 | 0.00635 | |
| sec | doge_tilt4x - doge_tfidf_tilt4x | fresh_broad | 12 | +0.01230 | [+0.00717, +0.01674] | 2/10 | 0.0386 | |
| sec | within_domain_conditional - within_tfidf_tilt4x | fresh_target | 12 | +0.01763 | [+0.01108, +0.02454] | 0/12 | 0.000488 | |
| sec | within_domain_conditional - within_tfidf_tilt4x | fresh_broad | 12 | +0.01029 | [+0.00416, +0.01568] | 2/10 | 0.0386 | |
| sec | doge_tfidf_tilt4x - doge | fresh_target | 12 | -0.02563 | [-0.03291, -0.01853] | 12/0 | 0.000488 | |
| sec | doge_tfidf_tilt4x - doge | fresh_broad | 12 | -0.00049 | [-0.00597, +0.00564] | 8/4 | 0.388 | |
| sec | doge - token_proportional | fresh_target | 12 | -0.37429 | [-0.38306, -0.36592] | 12/0 | 0.000488 | |
| sec | doge - token_proportional | fresh_broad | 12 | -0.04952 | [-0.05653, -0.04320] | 12/0 | 0.000488 | |
