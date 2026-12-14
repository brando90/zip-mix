cells complete: 48
C1_holds=True C2_holds=True C3=N1_holds_30m OVERALL=claims_survive_capacity

| Id | Contrast | Split | n | Mean | 95% CI | neg/pos | sign p | Holm p |
|---|---|---|---|---|---|---|---|---|
| C1 | within_domain_conditional - token_proportional | fresh_target | 8 | -0.03455 | [-0.04223, -0.02578] | 8/0 | 0.00781 | 0.0234 |
| C2 | doge_tilt4x - doge | fresh_target | 8 | -0.03964 | [-0.04820, -0.03062] | 8/0 | 0.00781 | 0.0234 |
| C3 | doge_tilt4x - doge_tfidf_tilt4x | fresh_target | 8 | +0.00573 | [-0.00343, +0.01535] | 3/5 | 0.727 | 0.727 |
| sec | within_domain_conditional - token_proportional | fresh_broad | 8 | -0.00135 | [-0.00444, +0.00187] | 5/3 | 0.727 | |
| sec | doge_tilt4x - doge | fresh_broad | 8 | -0.00525 | [-0.00978, -0.00037] | 6/2 | 0.289 | |
| sec | doge_tilt4x - doge_tfidf_tilt4x | fresh_broad | 8 | +0.01227 | [+0.00785, +0.01680] | 0/8 | 0.00781 | |
| sec | within_domain_conditional - within_tfidf_tilt4x | fresh_target | 8 | +0.01235 | [+0.00419, +0.02186] | 0/8 | 0.00781 | |
| sec | within_domain_conditional - within_tfidf_tilt4x | fresh_broad | 8 | +0.00678 | [+0.00326, +0.01040] | 1/7 | 0.0703 | |
| sec | doge_tfidf_tilt4x - doge | fresh_target | 8 | -0.04537 | [-0.05539, -0.03497] | 8/0 | 0.00781 | |
| sec | doge_tfidf_tilt4x - doge | fresh_broad | 8 | -0.01751 | [-0.01936, -0.01554] | 8/0 | 0.00781 | |
| sec | doge - token_proportional | fresh_target | 8 | -0.10608 | [-0.11593, -0.09546] | 8/0 | 0.00781 | |
| sec | doge - token_proportional | fresh_broad | 8 | -0.04832 | [-0.05663, -0.03952] | 8/0 | 0.00781 | |
