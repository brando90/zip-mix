# Pre-Registration: Experiment 21 — Stratified, Collision-Free 124.0M Non-Repeating Scale-Up (`12-26-2026`)

**Status:** Pre-registered before any Sherlock data streaming, scoring, or GPU training run.

## 1. Scientific Motivation & Confounds Resolved
Experiment 19 (`124.0M` GPT-2, `200.0M` non-repeating tokens/run, 3 seeds, PubMed) left four concrete confounds identified by independent adversarial `agy` QA (`gemini-4-neon-xhigh` and `claude-opus-5-5-high`):
1. **Global Efraimidis–Spirakis (ES) saturation (`65.1%` pool draw):** Drawing `390,592 / 600,000` chunks globally shifted realized target domain mass from DoGE's `30.05%` to `~24.69%` (flat DoGE) and `~24.28%` (tilted) and compressed the nominal `4×` tilt to `~1.6×`.
2. **DSIR hash collisions at GPT-2 vocabulary scale:** Hashing `50,257` unigrams + bigrams into a shared `10,000`-bucket array caused `>5×` unigram collisions before bigrams.
3. **Aggregation mismatch:** Exp. 19 paired `chunk_gzip_max` against `chunk_tfidf_centroid` without a matched `chunk_tfidf_max` arm.
4. **Underpowered seed count & single target:** With $n = 3$ seeds on PubMed only, paired Student-$t_2$ intervals crossed zero on `S1`, `S2`, and `S3`.

## 2. Frozen Design (`50` Runs Total)
- **Shared decontaminated pool:** `1,500,000` unique packed 512-token GPT-2 chunks (`150,000`/domain × 10 Pile domains = `768.0M` distinct tokens) from `monology/pile-uncopyrighted`, decontaminated (exact hash + 13-gram overlap) against BOTH targets' dev (`64` blocks each) and eval (`1,024` target / `2,048` broad blocks each) sets.
- **Targets (`2`):**
  - `pubmed`: `PubMed Abstracts` + `PubMed Central`
  - `legal_patent`: `FreeLaw` + `USPTO Backgrounds`
- **Strictly fresh seeds (`5` per target):** `210, 211, 212, 213, 214` (`df = 4`, $t_{0.975,4} = 2.776$).
- **Model & budget:** `124.0M`-parameter GPT-2 (`123,963,648` params, `seq_len=512`, `d_model=768`, `n_layers=12`, `n_heads=12`, `d_ff=3072`, `bf16` autocast, `torch.compile`, AdamW `lr=6e-4`, cosine decay to 10%, `batch_size=64`), trained on **`200.0M` non-repeating tokens/run** (`390,592` chunks = `26.0%` of pool, `6,103` steps). Same-seed `44.9M`-parameter DoGE proxy (`800` steps) per `(target, seed)`.
- **Per-domain stratified ES without replacement:** For each domain $d$, draw exactly $n_d$ chunks (`sum_d n_d = 390,592`) proportional to DoGE domain weights $w_d$ (capped at `150,000` if any weight ever exceeded `38.4%`). Hard assertions verify `repetition_rate == 0.0` AND identical `domain_counts_trained` across all 5 arms of a seed (`max_diff == 0`).
- **Arms (`5` per seed × `5` seeds × `2` targets = `50` runs):**
  1. `doge` (flat uniform within each domain, exact DoGE domain counts)
  2. `doge_chunk_gzip_max_tilt4x` (`4×` within-domain rank tilt by `1 - NCD_gzip` max over 64 dev blocks)
  3. `doge_chunk_tfidf_max_tilt4x` (`4×` within-domain rank tilt by matched BPE TF-IDF max over 64 dev blocks)
  4. `doge_chunk_tfidf_centroid_tilt4x` (`4×` within-domain rank tilt by BPE TF-IDF centroid cosine)
  5. `doge_chunk_dsir_tilt4x` (`4×` within-domain rank tilt by collision-free hashed 1+2-gram DSIR: exact `50,257` unigrams + separate `131,072` bigram buckets)

## 3. Primary Contrasts & Pre-Registered Decision Rule
Every contrast is $A - B$ in held-out target NLL (nats/token; negative favors $A$), reporting BOTH two-way (seed × block) 95% CIs AND paired Student-$t_4$ 95% CIs:
- `U1`: `doge_chunk_gzip_max_tilt4x - doge_chunk_tfidf_max_tilt4x` (matched max-to-max)
- `U2`: `doge_chunk_gzip_max_tilt4x - doge_chunk_tfidf_centroid_tilt4x`
- `U3`: `doge_chunk_gzip_max_tilt4x - doge_chunk_dsir_tilt4x` (collision-free DSIR)
- `U4`: `doge_chunk_gzip_max_tilt4x - doge`
- `U5`: `doge_chunk_tfidf_max_tilt4x - doge`
- `U6`: `doge_chunk_dsir_tilt4x - doge`

**Decision rule (settled before launch):**
- If `chunk_gzip_max` beats the best lexical scorer (`tfidf_max`, `tfidf_centroid`, or collision-free `dsir`) with **both** the two-way 95% CI and paired Student-$t_4$ 95% CI excluding zero on **2/2 targets**, compression alignment has a genuine non-repeating 512-token advantage.
- Otherwise, lexical scorers match or outperform gzip alignment at `~200–350×` lower CPU scoring cost, settling the compression-vs-lexical question cleanly.
