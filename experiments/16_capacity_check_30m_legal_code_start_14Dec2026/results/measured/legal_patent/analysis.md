cells complete: 48
C1_holds=True C2_holds=True C3=N1_holds_30m OVERALL=claims_survive_capacity

| Id | Contrast | Split | n | Mean | 95% CI | neg/pos | sign p | Holm p |
|---|---|---|---|---|---|---|---|---|
| C1 | within_domain_conditional - token_proportional | fresh_target | 8 | -0.04591 | [-0.05525, -0.03782] | 8/0 | 0.00781 | 0.0234 |
| C2 | doge_tilt4x - doge | fresh_target | 8 | -0.02328 | [-0.03518, -0.01249] | 8/0 | 0.00781 | 0.0234 |
| C3 | doge_tilt4x - doge_tfidf_tilt4x | fresh_target | 8 | +0.03430 | [+0.02488, +0.04450] | 0/8 | 0.00781 | 0.0234 |
| sec | within_domain_conditional - token_proportional | fresh_broad | 8 | +0.00301 | [-0.00127, +0.00751] | 2/6 | 0.289 | |
| sec | doge_tilt4x - doge | fresh_broad | 8 | +0.00619 | [+0.00138, +0.01095] | 2/6 | 0.289 | |
| sec | doge_tilt4x - doge_tfidf_tilt4x | fresh_broad | 8 | +0.01203 | [+0.00523, +0.01925] | 1/7 | 0.0703 | |
| sec | within_domain_conditional - within_tfidf_tilt4x | fresh_target | 8 | +0.02916 | [+0.02277, +0.03459] | 0/8 | 0.00781 | |
| sec | within_domain_conditional - within_tfidf_tilt4x | fresh_broad | 8 | +0.00037 | [-0.00703, +0.00782] | 4/4 | 1 | |
| sec | doge_tfidf_tilt4x - doge | fresh_target | 8 | -0.05758 | [-0.06459, -0.05022] | 8/0 | 0.00781 | |
| sec | doge_tfidf_tilt4x - doge | fresh_broad | 8 | -0.00584 | [-0.01039, -0.00058] | 6/2 | 0.289 | |
| sec | doge - token_proportional | fresh_target | 8 | -0.38082 | [-0.39049, -0.37150] | 8/0 | 0.00781 | |
| sec | doge - token_proportional | fresh_broad | 8 | -0.04523 | [-0.05083, -0.03901] | 8/0 | 0.00781 | |
