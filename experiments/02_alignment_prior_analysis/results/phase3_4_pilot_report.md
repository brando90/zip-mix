# Experiment 02 Phase 3 and Phase 4 pilot: does the alignment prior concentrate in B4–B5?

As of 11-29-2026 (America/Los_Angeles). UTC date of the run is in the timing log below.

**Bottom line.** On this pilot, ZIP-FIT mean similarity does not clear the pre-registered bar. Either the mid band does not beat its document share, or it does not beat B6–B7 on mean similarity, on too many corpus-by-reference settings for the hypothesis to hold.

Reading the sign, not only the p-value. On all 27 ZIP-FIT draws, mid-band mean similarity minus high-band mean similarity is negative (-0.0459 to -0.0306 similarity units). Every bootstrap interval for that gap lies below zero. The permutation test is one-sided for a positive gap. When the estimate is negative, the p-value sits near 1. That is the opposite of the hypothesis, not an inconclusive test. FineWeb-EDU excess weight is -0.0555 to -0.0451. DCLM excess weight is -0.1072 to -0.0815. Both are below the document share. The Pile excess weight is positive, 0.0191 to 0.0319, and part A passes there, because low-CR buckets score even lower and the sum shifts toward B4–B5. Part B still fails on the Pile: B6–B7 has the higher mean. Spearman correlation of byte length with ZIP-FIT MMLU similarity is -0.995 to -0.977. Short documents score higher. The three references are all short questions, and their document orderings move together (see the cross-reference table).

This is a compression-scoring pilot. It does not train a model, and it does not measure held-out loss or benchmark accuracy. The three text sets are alignment references V, the strings the normalized compression distance is computed against. They are not a model test split.

## Question and decision rule

Question Q2, as a hypothesis: after accounting for how many documents sit in each bucket and for document length, ZIP-FIT alignment similarity concentrates in the mid compression-ratio band B4–B5 rather than in the high band B6–B7.

Compression ratio (CR) is compressed bytes divided by raw UTF-8 bytes. Buckets use the proposal P7 edges: B4 is [0.67, 0.73), B5 is [0.73, 0.80), B6 is [0.80, 0.90), B7 is [0.90, infinity). Normalized compression distance (NCD) uses gzip level 9. Similarity is 1 minus NCD. Zip-Mix similarity is the maximum over the 200 reference strings. ZIP-FIT similarity is the mean over the same 200 strings. Sum-score alpha is the bucket sum of similarity, plus smoothing 0.001, divided by the total. Excess weight is alpha minus the document share. Mean similarity is the unweighted mean of document similarities inside the band.

A corpus and reference pass only if at least 2 of the 3 corpus seeds pass each part:

- **A.** Mid-band excess weight is positive, one-sided permutation p < 0.05. The null keeps the buckets fixed and shuffles similarities. The null share is the observed document share, not 1/7.
- **B.** Mid-band mean similarity minus high-band mean similarity is positive, same permutation test, p < 0.05. Positive means B4+B5 is higher.
- **C.** Inside byte-length quartiles, that same mid-minus-high gap stays positive in at least 3 quartiles that each have at least 30 documents in both bands.

ZIP-FIT call: **not_supported** (0 of 9 corpus-by-reference settings pass A, B, and C; 0 pass A and B). Zip-Mix call: **not_supported** (0 of 9 pass A, B, and C; 0 pass A and B).

## What was scored

Locked draw: 5,000 documents per corpus per seed, seeds 42, 123, and 456, after dropping documents under 512 bytes. Hugging Face streaming shuffle, buffer 10,000, then the first 5,000 documents that pass the length filter. Corpora: FineWeb-EDU `HuggingFaceFW/fineweb-edu` sample-10BT, DCLM `mlfoundations/dclm-baseline-1.0`, Pile `monology/pile-uncopyrighted`. Alignment references, one shared draw at reference seed 42, 200 strings each: MMLU validation (`cais/mmlu`, `all`, stratified by subject; question and choices; answer excluded), GSM8K train (`openai/gsm8k`, `main`; question only; solution excluded), ARC-Challenge validation (`allenai/ai2_arc`; question and choices; answer key excluded).

Document counts and mid-band document share on each draw:

| corpus | seed | documents | n in B4+B5 | document share B4+B5 | n in B6+B7 | document share B6+B7 |
| --- | --- | --- | --- | --- | --- | --- |
| dclm | 42 | 5000 | 2781 | 0.556 | 1334 | 0.267 |
| dclm | 123 | 5000 | 2820 | 0.564 | 1192 | 0.238 |
| dclm | 456 | 5000 | 2792 | 0.558 | 1328 | 0.266 |
| fineweb_edu | 42 | 5000 | 2913 | 0.583 | 953 | 0.191 |
| fineweb_edu | 123 | 5000 | 2866 | 0.573 | 1007 | 0.201 |
| fineweb_edu | 456 | 5000 | 2849 | 0.570 | 992 | 0.198 |
| pile | 42 | 5000 | 2240 | 0.448 | 950 | 0.190 |
| pile | 123 | 5000 | 2210 | 0.442 | 992 | 0.198 |
| pile | 456 | 5000 | 2215 | 0.443 | 942 | 0.188 |

B4+B5 already holds about half the documents. A sum-score alpha near that share is what a flat similarity produces. The excess column is the quantity that can show concentration beyond the document share.

## ZIP-FIT mean similarity

Each row is one corpus, one alignment reference, and one corpus seed. Excess weight is mid-band alpha minus mid-band document share. The bracket is a percentile 95 percent interval from 1,000 document resamples inside that seed. The p-value is a one-sided permutation test with 10,000 shuffles, seeds 42 (permutation) and 43 (bootstrap), not a p-value across corpus seeds. Mean gap is mean similarity in B4+B5 minus mean similarity in B6+B7, in similarity units of 1 minus NCD. Higher similarity means the document compresses more with the reference.

| corpus | reference | seed | excess weight [boot 95%] | mid minus high [boot 95%] | mean B4+B5 | mean B6+B7 | partial r | partial p | length split | A | B | C |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dclm | ARC-Challenge validation | 42 | -0.1042 [-0.1143, -0.0950] p-val=1.0000 | -0.0447 [-0.0466, -0.0427] p-val=1.0000 | 0.0362 | 0.0809 | 0.701 | <1e-300 | fail | N | N | N |
| dclm | ARC-Challenge validation | 123 | -0.0904 [-0.0995, -0.0806] p-val=1.0000 | -0.0459 [-0.0478, -0.0439] p-val=1.0000 | 0.0372 | 0.0830 | 0.709 | <1e-300 | not_estimable | N | N | N |
| dclm | ARC-Challenge validation | 456 | -0.1061 [-0.1152, -0.0971] p-val=1.0000 | -0.0444 [-0.0464, -0.0426] p-val=1.0000 | 0.0359 | 0.0803 | 0.699 | <1e-300 | not_estimable | N | N | N |
| dclm | GSM8K train questions | 42 | -0.1047 [-0.1147, -0.0952] p-val=1.0000 | -0.0439 [-0.0458, -0.0420] p-val=1.0000 | 0.0354 | 0.0793 | 0.706 | <1e-300 | fail | N | N | N |
| dclm | GSM8K train questions | 123 | -0.0906 [-0.0995, -0.0808] p-val=1.0000 | -0.0448 [-0.0467, -0.0430] p-val=1.0000 | 0.0361 | 0.0810 | 0.714 | <1e-300 | not_estimable | N | N | N |
| dclm | GSM8K train questions | 456 | -0.1072 [-0.1163, -0.0984] p-val=1.0000 | -0.0439 [-0.0458, -0.0421] p-val=1.0000 | 0.0351 | 0.0789 | 0.707 | <1e-300 | not_estimable | N | N | N |
| dclm | MMLU validation | 42 | -0.0948 [-0.1043, -0.0860] p-val=1.0000 | -0.0439 [-0.0456, -0.0421] p-val=1.0000 | 0.0388 | 0.0826 | 0.707 | <1e-300 | fail | N | N | N |
| dclm | MMLU validation | 123 | -0.0815 [-0.0899, -0.0724] p-val=1.0000 | -0.0450 [-0.0468, -0.0432] p-val=1.0000 | 0.0397 | 0.0847 | 0.715 | <1e-300 | not_estimable | N | N | N |
| dclm | MMLU validation | 456 | -0.0968 [-0.1054, -0.0883] p-val=1.0000 | -0.0437 [-0.0456, -0.0419] p-val=1.0000 | 0.0385 | 0.0821 | 0.705 | <1e-300 | not_estimable | N | N | N |
| fineweb_edu | ARC-Challenge validation | 42 | -0.0518 [-0.0616, -0.0430] p-val=1.0000 | -0.0447 [-0.0467, -0.0428] p-val=1.0000 | 0.0415 | 0.0862 | 0.703 | <1e-300 | not_estimable | N | N | N |
| fineweb_edu | ARC-Challenge validation | 123 | -0.0533 [-0.0622, -0.0442] p-val=1.0000 | -0.0432 [-0.0449, -0.0414] p-val=1.0000 | 0.0416 | 0.0847 | 0.693 | <1e-300 | not_estimable | N | N | N |
| fineweb_edu | ARC-Challenge validation | 456 | -0.0534 [-0.0622, -0.0445] p-val=1.0000 | -0.0448 [-0.0467, -0.0429] p-val=1.0000 | 0.0417 | 0.0865 | 0.665 | <1e-300 | not_estimable | N | N | N |
| fineweb_edu | GSM8K train questions | 42 | -0.0538 [-0.0638, -0.0448] p-val=1.0000 | -0.0438 [-0.0458, -0.0421] p-val=1.0000 | 0.0396 | 0.0835 | 0.708 | <1e-300 | not_estimable | N | N | N |
| fineweb_edu | GSM8K train questions | 123 | -0.0552 [-0.0642, -0.0460] p-val=1.0000 | -0.0424 [-0.0440, -0.0407] p-val=1.0000 | 0.0397 | 0.0821 | 0.700 | <1e-300 | not_estimable | N | N | N |
| fineweb_edu | GSM8K train questions | 456 | -0.0555 [-0.0644, -0.0466] p-val=1.0000 | -0.0439 [-0.0458, -0.0422] p-val=1.0000 | 0.0398 | 0.0838 | 0.669 | <1e-300 | not_estimable | N | N | N |
| fineweb_edu | MMLU validation | 42 | -0.0451 [-0.0545, -0.0366] p-val=1.0000 | -0.0439 [-0.0458, -0.0422] p-val=1.0000 | 0.0442 | 0.0882 | 0.709 | <1e-300 | not_estimable | N | N | N |
| fineweb_edu | MMLU validation | 123 | -0.0465 [-0.0550, -0.0379] p-val=1.0000 | -0.0425 [-0.0441, -0.0409] p-val=1.0000 | 0.0443 | 0.0868 | 0.700 | <1e-300 | not_estimable | N | N | N |
| fineweb_edu | MMLU validation | 456 | -0.0465 [-0.0548, -0.0380] p-val=1.0000 | -0.0440 [-0.0458, -0.0422] p-val=1.0000 | 0.0445 | 0.0884 | 0.672 | <1e-300 | not_estimable | N | N | N |
| pile | ARC-Challenge validation | 42 | 0.0258 [0.0171, 0.0349] p-val=1.0e-04 | -0.0329 [-0.0352, -0.0306] p-val=1.0000 | 0.0622 | 0.0951 | 0.558 | <1e-300 | fail | Y | N | N |
| pile | ARC-Challenge validation | 123 | 0.0217 [0.0128, 0.0305] p-val=1.0e-04 | -0.0320 [-0.0343, -0.0298] p-val=1.0000 | 0.0619 | 0.0939 | 0.479 | 2.4e-285 | fail | Y | N | N |
| pile | ARC-Challenge validation | 456 | 0.0241 [0.0158, 0.0328] p-val=1.0e-04 | -0.0326 [-0.0349, -0.0302] p-val=1.0000 | 0.0619 | 0.0944 | 0.425 | 1.4e-218 | fail | Y | N | N |
| pile | GSM8K train questions | 42 | 0.0240 [0.0154, 0.0329] p-val=1.0e-04 | -0.0319 [-0.0342, -0.0296] p-val=1.0000 | 0.0606 | 0.0925 | 0.548 | <1e-300 | fail | Y | N | N |
| pile | GSM8K train questions | 123 | 0.0191 [0.0103, 0.0278] p-val=1.0e-04 | -0.0312 [-0.0335, -0.0291] p-val=1.0000 | 0.0601 | 0.0914 | 0.467 | 3.4e-269 | fail | Y | N | N |
| pile | GSM8K train questions | 456 | 0.0221 [0.0138, 0.0306] p-val=1.0e-04 | -0.0318 [-0.0341, -0.0295] p-val=1.0000 | 0.0603 | 0.0921 | 0.414 | 4.6e-206 | fail | Y | N | N |
| pile | MMLU validation | 42 | 0.0319 [0.0237, 0.0405] p-val=1.0e-04 | -0.0312 [-0.0334, -0.0290] p-val=1.0000 | 0.0648 | 0.0960 | 0.583 | <1e-300 | fail | Y | N | N |
| pile | MMLU validation | 123 | 0.0274 [0.0191, 0.0360] p-val=1.0e-04 | -0.0306 [-0.0327, -0.0285] p-val=1.0000 | 0.0644 | 0.0950 | 0.506 | <1e-300 | fail | Y | N | N |
| pile | MMLU validation | 456 | 0.0305 [0.0226, 0.0386] p-val=1.0e-04 | -0.0308 [-0.0330, -0.0286] p-val=1.0000 | 0.0645 | 0.0953 | 0.453 | 5.0e-252 | fail | Y | N | N |

Partial r is the Pearson partial correlation of ZIP-FIT similarity with LZ4 CR, controlling for byte length. It stays positive, about 0.4 to 0.7, so a straight-line length control does not remove the rise of similarity with CR. The rank partial correlation in the later table is negative. The two controls disagree, and neither is the pass/fail rule. The length split column is the quartile sign check. A positive partial correlation is a rise toward high CR, not a peak in B4–B5.

Byte-length quartiles, ZIP-FIT, MMLU validation, seed 42. Mean gap is mid-band mean minus high-band mean inside that quartile. The other references track MMLU (Spearman above 0.996). A quartile is eligible for the decision only when both bands have at least 30 documents. The longest quartile has almost no B6–B7 documents, because high CR on this draw is mostly short text.

| corpus | length quartile | n | n in B4+B5 | n in B6+B7 | mid minus high | eligible |
| --- | --- | --- | --- | --- | --- | --- |
| dclm | Q1 | 1250 | 267 | 974 | -0.01081 | yes |
| dclm | Q2 | 1250 | 893 | 320 | -0.00029 | yes |
| dclm | Q3 | 1250 | 1051 | 40 | -0.00006 | yes |
| dclm | Q4 | 1250 | 570 | 0 | NA | no |
| fineweb_edu | Q1 | 1249 | 424 | 807 | -0.01246 | yes |
| fineweb_edu | Q2 | 1251 | 1022 | 141 | -0.00099 | yes |
| fineweb_edu | Q3 | 1250 | 1022 | 5 | 0.00266 | no |
| fineweb_edu | Q4 | 1250 | 445 | 0 | NA | no |
| pile | Q1 | 1250 | 480 | 668 | -0.00494 | yes |
| pile | Q2 | 1250 | 828 | 194 | 0.00301 | yes |
| pile | Q3 | 1250 | 651 | 85 | 0.00141 | yes |
| pile | Q4 | 1250 | 281 | 3 | -0.00077 | no |

### Majority across seeds

| corpus | reference | seeds present | A | B | C | excess range across seeds | mid-minus-high range |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fineweb_edu | MMLU validation | 3 | fail | fail | fail | -0.0465 to -0.0451 | -0.04398 to -0.04247 |
| fineweb_edu | GSM8K train questions | 3 | fail | fail | fail | -0.0555 to -0.0538 | -0.04394 to -0.04235 |
| fineweb_edu | ARC-Challenge validation | 3 | fail | fail | fail | -0.0534 to -0.0518 | -0.04479 to -0.04317 |
| dclm | MMLU validation | 3 | fail | fail | fail | -0.0968 to -0.0815 | -0.04500 to -0.04366 |
| dclm | GSM8K train questions | 3 | fail | fail | fail | -0.1072 to -0.0906 | -0.04485 to -0.04386 |
| dclm | ARC-Challenge validation | 3 | fail | fail | fail | -0.1061 to -0.0904 | -0.04587 to -0.04437 |
| pile | MMLU validation | 3 | pass | fail | fail | 0.0274 to 0.0319 | -0.03121 to -0.03056 |
| pile | GSM8K train questions | 3 | pass | fail | fail | 0.0191 to 0.0240 | -0.03192 to -0.03125 |
| pile | ARC-Challenge validation | 3 | pass | fail | fail | 0.0217 to 0.0258 | -0.03289 to -0.03202 |

## Zip-Mix maximum similarity

Same documents, same references, maximum instead of mean. Not combined with the ZIP-FIT rows.

| corpus | reference | seed | excess weight [boot 95%] | mid minus high [boot 95%] | mean B4+B5 | mean B6+B7 | length split |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dclm | ARC-Challenge validation | 42 | -0.0915 [-0.1011, -0.0825] p-val=1.0000 | -0.0539 [-0.0562, -0.0514] p-val=1.0000 | 0.0494 | 0.1032 | fail |
| dclm | ARC-Challenge validation | 123 | -0.0785 [-0.0873, -0.0692] p-val=1.0000 | -0.0553 [-0.0576, -0.0529] p-val=1.0000 | 0.0507 | 0.1060 | not_estimable |
| dclm | ARC-Challenge validation | 456 | -0.0933 [-0.1020, -0.0845] p-val=1.0000 | -0.0534 [-0.0559, -0.0512] p-val=1.0000 | 0.0490 | 0.1024 | not_estimable |
| dclm | GSM8K train questions | 42 | -0.0946 [-0.1044, -0.0858] p-val=1.0000 | -0.0521 [-0.0543, -0.0500] p-val=1.0000 | 0.0463 | 0.0983 | fail |
| dclm | GSM8K train questions | 123 | -0.0817 [-0.0904, -0.0723] p-val=1.0000 | -0.0535 [-0.0557, -0.0512] p-val=1.0000 | 0.0472 | 0.1007 | not_estimable |
| dclm | GSM8K train questions | 456 | -0.0969 [-0.1055, -0.0883] p-val=1.0000 | -0.0522 [-0.0546, -0.0500] p-val=1.0000 | 0.0460 | 0.0981 | not_estimable |
| dclm | MMLU validation | 42 | -0.0618 [-0.0699, -0.0544] p-val=1.0000 | -0.0518 [-0.0540, -0.0497] p-val=1.0000 | 0.0651 | 0.1169 | fail |
| dclm | MMLU validation | 123 | -0.0513 [-0.0586, -0.0435] p-val=1.0000 | -0.0532 [-0.0554, -0.0509] p-val=1.0000 | 0.0666 | 0.1199 | not_estimable |
| dclm | MMLU validation | 456 | -0.0630 [-0.0702, -0.0557] p-val=1.0000 | -0.0513 [-0.0536, -0.0491] p-val=1.0000 | 0.0650 | 0.1162 | not_estimable |
| fineweb_edu | ARC-Challenge validation | 42 | -0.0423 [-0.0516, -0.0341] p-val=1.0000 | -0.0543 [-0.0566, -0.0519] p-val=1.0000 | 0.0572 | 0.1115 | not_estimable |
| fineweb_edu | ARC-Challenge validation | 123 | -0.0443 [-0.0529, -0.0359] p-val=1.0000 | -0.0526 [-0.0548, -0.0505] p-val=1.0000 | 0.0572 | 0.1098 | not_estimable |
| fineweb_edu | ARC-Challenge validation | 456 | -0.0444 [-0.0529, -0.0360] p-val=1.0000 | -0.0545 [-0.0570, -0.0522] p-val=1.0000 | 0.0574 | 0.1120 | not_estimable |
| fineweb_edu | GSM8K train questions | 42 | -0.0476 [-0.0572, -0.0389] p-val=1.0000 | -0.0527 [-0.0550, -0.0505] p-val=1.0000 | 0.0519 | 0.1045 | not_estimable |
| fineweb_edu | GSM8K train questions | 123 | -0.0485 [-0.0571, -0.0398] p-val=1.0000 | -0.0507 [-0.0527, -0.0486] p-val=1.0000 | 0.0520 | 0.1027 | not_estimable |
| fineweb_edu | GSM8K train questions | 456 | -0.0494 [-0.0581, -0.0408] p-val=1.0000 | -0.0529 [-0.0552, -0.0507] p-val=1.0000 | 0.0521 | 0.1050 | not_estimable |
| fineweb_edu | MMLU validation | 42 | -0.0218 [-0.0294, -0.0145] p-val=1.0000 | -0.0515 [-0.0537, -0.0493] p-val=1.0000 | 0.0744 | 0.1259 | not_estimable |
| fineweb_edu | MMLU validation | 123 | -0.0238 [-0.0308, -0.0167] p-val=1.0000 | -0.0498 [-0.0519, -0.0478] p-val=1.0000 | 0.0744 | 0.1242 | not_estimable |
| fineweb_edu | MMLU validation | 456 | -0.0233 [-0.0301, -0.0163] p-val=1.0000 | -0.0516 [-0.0538, -0.0495] p-val=1.0000 | 0.0749 | 0.1264 | not_estimable |
| pile | ARC-Challenge validation | 42 | 0.0294 [0.0212, 0.0380] p-val=1.0e-04 | -0.0390 [-0.0420, -0.0362] p-val=1.0000 | 0.0819 | 0.1210 | fail |
| pile | ARC-Challenge validation | 123 | 0.0250 [0.0164, 0.0335] p-val=1.0e-04 | -0.0386 [-0.0413, -0.0359] p-val=1.0000 | 0.0815 | 0.1201 | fail |
| pile | ARC-Challenge validation | 456 | 0.0282 [0.0204, 0.0362] p-val=1.0e-04 | -0.0386 [-0.0414, -0.0355] p-val=1.0000 | 0.0815 | 0.1201 | fail |
| pile | GSM8K train questions | 42 | 0.0267 [0.0183, 0.0352] p-val=1.0e-04 | -0.0377 [-0.0405, -0.0349] p-val=1.0000 | 0.0770 | 0.1146 | fail |
| pile | GSM8K train questions | 123 | 0.0218 [0.0132, 0.0303] p-val=1.0e-04 | -0.0371 [-0.0397, -0.0345] p-val=1.0000 | 0.0765 | 0.1136 | fail |
| pile | GSM8K train questions | 456 | 0.0253 [0.0172, 0.0333] p-val=1.0e-04 | -0.0374 [-0.0402, -0.0346] p-val=1.0000 | 0.0766 | 0.1140 | fail |
| pile | MMLU validation | 42 | 0.0388 [0.0313, 0.0463] p-val=1.0e-04 | -0.0365 [-0.0393, -0.0339] p-val=1.0000 | 0.0966 | 0.1331 | fail |
| pile | MMLU validation | 123 | 0.0350 [0.0277, 0.0426] p-val=1.0e-04 | -0.0360 [-0.0385, -0.0334] p-val=1.0000 | 0.0964 | 0.1324 | fail |
| pile | MMLU validation | 456 | 0.0386 [0.0317, 0.0459] p-val=1.0e-04 | -0.0356 [-0.0383, -0.0328] p-val=1.0000 | 0.0965 | 0.1321 | fail |

## Length, compressor agreement, and reference shift

Spearman correlation of LZ4 CR with gzip CR, and of byte length with ZIP-FIT MMLU similarity, on each draw. One row per corpus and seed (the compressor correlation does not depend on the reference).

| corpus | seed | Spearman LZ4 CR vs gzip CR | Spearman length vs LZ4 CR | Spearman length vs ZIP-FIT MMLU | Spearman ZIP-FIT MMLU vs LZ4 CR | rank partial, CR given length | fraction of pairwise similarities below 0 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dclm | 42 | 0.983 p-val=<1e-300 | -0.837 | -0.995 | 0.795 | -0.669 | 0.0001 |
| dclm | 123 | 0.983 p-val=<1e-300 | -0.832 | -0.994 | 0.787 | -0.663 | 0.0000 |
| dclm | 456 | 0.985 p-val=<1e-300 | -0.843 | -0.994 | 0.799 | -0.684 | 0.0000 |
| fineweb_edu | 42 | 0.984 p-val=<1e-300 | -0.820 | -0.993 | 0.769 | -0.697 | 0.0000 |
| fineweb_edu | 123 | 0.984 p-val=<1e-300 | -0.823 | -0.994 | 0.774 | -0.695 | 0.0000 |
| fineweb_edu | 456 | 0.984 p-val=<1e-300 | -0.827 | -0.994 | 0.778 | -0.698 | 0.0000 |
| pile | 42 | 0.975 p-val=<1e-300 | -0.692 | -0.980 | 0.630 | -0.335 | 0.0067 |
| pile | 123 | 0.975 p-val=<1e-300 | -0.686 | -0.980 | 0.619 | -0.365 | 0.0069 |
| pile | 456 | 0.976 p-val=<1e-300 | -0.684 | -0.977 | 0.610 | -0.379 | 0.0063 |

Spearman correlation of per-document similarities across alignment references, same documents. A correlation near 1 means changing V does not reorder the documents.

| aggregation | corpus | seed | pair | Spearman |
| --- | --- | --- | --- | --- |
| ZIP-FIT mean similarity | dclm | 42 | GSM8K train questions vs ARC-Challenge validation | 0.999 p-val=<1e-300 |
| ZIP-FIT mean similarity | dclm | 42 | MMLU validation vs ARC-Challenge validation | 1.000 p-val=<1e-300 |
| ZIP-FIT mean similarity | dclm | 42 | MMLU validation vs GSM8K train questions | 0.998 p-val=<1e-300 |
| ZIP-FIT mean similarity | dclm | 123 | GSM8K train questions vs ARC-Challenge validation | 0.998 p-val=<1e-300 |
| ZIP-FIT mean similarity | dclm | 123 | MMLU validation vs ARC-Challenge validation | 1.000 p-val=<1e-300 |
| ZIP-FIT mean similarity | dclm | 123 | MMLU validation vs GSM8K train questions | 0.998 p-val=<1e-300 |
| ZIP-FIT mean similarity | dclm | 456 | GSM8K train questions vs ARC-Challenge validation | 0.998 p-val=<1e-300 |
| ZIP-FIT mean similarity | dclm | 456 | MMLU validation vs ARC-Challenge validation | 1.000 p-val=<1e-300 |
| ZIP-FIT mean similarity | dclm | 456 | MMLU validation vs GSM8K train questions | 0.998 p-val=<1e-300 |
| ZIP-FIT mean similarity | fineweb_edu | 42 | GSM8K train questions vs ARC-Challenge validation | 0.998 p-val=<1e-300 |
| ZIP-FIT mean similarity | fineweb_edu | 42 | MMLU validation vs ARC-Challenge validation | 0.999 p-val=<1e-300 |
| ZIP-FIT mean similarity | fineweb_edu | 42 | MMLU validation vs GSM8K train questions | 0.998 p-val=<1e-300 |
| ZIP-FIT mean similarity | fineweb_edu | 123 | GSM8K train questions vs ARC-Challenge validation | 0.998 p-val=<1e-300 |
| ZIP-FIT mean similarity | fineweb_edu | 123 | MMLU validation vs ARC-Challenge validation | 0.999 p-val=<1e-300 |
| ZIP-FIT mean similarity | fineweb_edu | 123 | MMLU validation vs GSM8K train questions | 0.998 p-val=<1e-300 |
| ZIP-FIT mean similarity | fineweb_edu | 456 | GSM8K train questions vs ARC-Challenge validation | 0.998 p-val=<1e-300 |
| ZIP-FIT mean similarity | fineweb_edu | 456 | MMLU validation vs ARC-Challenge validation | 0.999 p-val=<1e-300 |
| ZIP-FIT mean similarity | fineweb_edu | 456 | MMLU validation vs GSM8K train questions | 0.998 p-val=<1e-300 |
| ZIP-FIT mean similarity | pile | 42 | GSM8K train questions vs ARC-Challenge validation | 0.998 p-val=<1e-300 |
| ZIP-FIT mean similarity | pile | 42 | MMLU validation vs ARC-Challenge validation | 0.999 p-val=<1e-300 |
| ZIP-FIT mean similarity | pile | 42 | MMLU validation vs GSM8K train questions | 0.996 p-val=<1e-300 |
| ZIP-FIT mean similarity | pile | 123 | GSM8K train questions vs ARC-Challenge validation | 0.998 p-val=<1e-300 |
| ZIP-FIT mean similarity | pile | 123 | MMLU validation vs ARC-Challenge validation | 0.999 p-val=<1e-300 |
| ZIP-FIT mean similarity | pile | 123 | MMLU validation vs GSM8K train questions | 0.997 p-val=<1e-300 |
| ZIP-FIT mean similarity | pile | 456 | GSM8K train questions vs ARC-Challenge validation | 0.998 p-val=<1e-300 |
| ZIP-FIT mean similarity | pile | 456 | MMLU validation vs ARC-Challenge validation | 0.999 p-val=<1e-300 |
| ZIP-FIT mean similarity | pile | 456 | MMLU validation vs GSM8K train questions | 0.996 p-val=<1e-300 |
| Zip-Mix maximum similarity | dclm | 42 | GSM8K train questions vs ARC-Challenge validation | 0.994 p-val=<1e-300 |
| Zip-Mix maximum similarity | dclm | 42 | MMLU validation vs ARC-Challenge validation | 0.990 p-val=<1e-300 |
| Zip-Mix maximum similarity | dclm | 42 | MMLU validation vs GSM8K train questions | 0.987 p-val=<1e-300 |
| Zip-Mix maximum similarity | dclm | 123 | GSM8K train questions vs ARC-Challenge validation | 0.994 p-val=<1e-300 |
| Zip-Mix maximum similarity | dclm | 123 | MMLU validation vs ARC-Challenge validation | 0.990 p-val=<1e-300 |
| Zip-Mix maximum similarity | dclm | 123 | MMLU validation vs GSM8K train questions | 0.987 p-val=<1e-300 |
| Zip-Mix maximum similarity | dclm | 456 | GSM8K train questions vs ARC-Challenge validation | 0.994 p-val=<1e-300 |
| Zip-Mix maximum similarity | dclm | 456 | MMLU validation vs ARC-Challenge validation | 0.989 p-val=<1e-300 |
| Zip-Mix maximum similarity | dclm | 456 | MMLU validation vs GSM8K train questions | 0.986 p-val=<1e-300 |
| Zip-Mix maximum similarity | fineweb_edu | 42 | GSM8K train questions vs ARC-Challenge validation | 0.992 p-val=<1e-300 |
| Zip-Mix maximum similarity | fineweb_edu | 42 | MMLU validation vs ARC-Challenge validation | 0.986 p-val=<1e-300 |
| Zip-Mix maximum similarity | fineweb_edu | 42 | MMLU validation vs GSM8K train questions | 0.985 p-val=<1e-300 |
| Zip-Mix maximum similarity | fineweb_edu | 123 | GSM8K train questions vs ARC-Challenge validation | 0.992 p-val=<1e-300 |
| Zip-Mix maximum similarity | fineweb_edu | 123 | MMLU validation vs ARC-Challenge validation | 0.986 p-val=<1e-300 |
| Zip-Mix maximum similarity | fineweb_edu | 123 | MMLU validation vs GSM8K train questions | 0.985 p-val=<1e-300 |
| Zip-Mix maximum similarity | fineweb_edu | 456 | GSM8K train questions vs ARC-Challenge validation | 0.992 p-val=<1e-300 |
| Zip-Mix maximum similarity | fineweb_edu | 456 | MMLU validation vs ARC-Challenge validation | 0.986 p-val=<1e-300 |
| Zip-Mix maximum similarity | fineweb_edu | 456 | MMLU validation vs GSM8K train questions | 0.985 p-val=<1e-300 |
| Zip-Mix maximum similarity | pile | 42 | GSM8K train questions vs ARC-Challenge validation | 0.994 p-val=<1e-300 |
| Zip-Mix maximum similarity | pile | 42 | MMLU validation vs ARC-Challenge validation | 0.989 p-val=<1e-300 |
| Zip-Mix maximum similarity | pile | 42 | MMLU validation vs GSM8K train questions | 0.985 p-val=<1e-300 |
| Zip-Mix maximum similarity | pile | 123 | GSM8K train questions vs ARC-Challenge validation | 0.994 p-val=<1e-300 |
| Zip-Mix maximum similarity | pile | 123 | MMLU validation vs ARC-Challenge validation | 0.989 p-val=<1e-300 |
| Zip-Mix maximum similarity | pile | 123 | MMLU validation vs GSM8K train questions | 0.986 p-val=<1e-300 |
| Zip-Mix maximum similarity | pile | 456 | GSM8K train questions vs ARC-Challenge validation | 0.994 p-val=<1e-300 |
| Zip-Mix maximum similarity | pile | 456 | MMLU validation vs ARC-Challenge validation | 0.989 p-val=<1e-300 |
| Zip-Mix maximum similarity | pile | 456 | MMLU validation vs GSM8K train questions | 0.985 p-val=<1e-300 |

Prefix sensitivity. The 50-item and 100-item scores are prefixes of the same 200-item order. These rows are point estimates only. The permutation test above is for the 200-item reference.

| aggregation | corpus | reference | |V| | excess weight | mid minus high |
| --- | --- | --- | --- | --- | --- |
| ZIP-FIT mean similarity | dclm | ARC-Challenge validation | 50 | -0.1042 | -0.04448 |
| ZIP-FIT mean similarity | dclm | ARC-Challenge validation | 100 | -0.1041 | -0.04464 |
| ZIP-FIT mean similarity | dclm | ARC-Challenge validation | 200 | -0.1042 | -0.04465 |
| ZIP-FIT mean similarity | dclm | GSM8K train questions | 50 | -0.1041 | -0.04440 |
| ZIP-FIT mean similarity | dclm | GSM8K train questions | 100 | -0.1051 | -0.04373 |
| ZIP-FIT mean similarity | dclm | GSM8K train questions | 200 | -0.1047 | -0.04392 |
| ZIP-FIT mean similarity | dclm | MMLU validation | 50 | -0.0952 | -0.04395 |
| ZIP-FIT mean similarity | dclm | MMLU validation | 100 | -0.0915 | -0.04326 |
| ZIP-FIT mean similarity | dclm | MMLU validation | 200 | -0.0948 | -0.04385 |
| ZIP-FIT mean similarity | fineweb_edu | ARC-Challenge validation | 50 | -0.0518 | -0.04443 |
| ZIP-FIT mean similarity | fineweb_edu | ARC-Challenge validation | 100 | -0.0517 | -0.04466 |
| ZIP-FIT mean similarity | fineweb_edu | ARC-Challenge validation | 200 | -0.0518 | -0.04470 |
| ZIP-FIT mean similarity | fineweb_edu | GSM8K train questions | 50 | -0.0534 | -0.04430 |
| ZIP-FIT mean similarity | fineweb_edu | GSM8K train questions | 100 | -0.0542 | -0.04366 |
| ZIP-FIT mean similarity | fineweb_edu | GSM8K train questions | 200 | -0.0538 | -0.04384 |
| ZIP-FIT mean similarity | fineweb_edu | MMLU validation | 50 | -0.0454 | -0.04397 |
| ZIP-FIT mean similarity | fineweb_edu | MMLU validation | 100 | -0.0425 | -0.04334 |
| ZIP-FIT mean similarity | fineweb_edu | MMLU validation | 200 | -0.0451 | -0.04392 |
| ZIP-FIT mean similarity | pile | ARC-Challenge validation | 50 | 0.0259 | -0.03269 |
| ZIP-FIT mean similarity | pile | ARC-Challenge validation | 100 | 0.0259 | -0.03287 |
| ZIP-FIT mean similarity | pile | ARC-Challenge validation | 200 | 0.0258 | -0.03289 |
| ZIP-FIT mean similarity | pile | GSM8K train questions | 50 | 0.0242 | -0.03229 |
| ZIP-FIT mean similarity | pile | GSM8K train questions | 100 | 0.0236 | -0.03177 |
| ZIP-FIT mean similarity | pile | GSM8K train questions | 200 | 0.0240 | -0.03192 |
| ZIP-FIT mean similarity | pile | MMLU validation | 50 | 0.0316 | -0.03130 |
| ZIP-FIT mean similarity | pile | MMLU validation | 100 | 0.0338 | -0.03046 |
| ZIP-FIT mean similarity | pile | MMLU validation | 200 | 0.0319 | -0.03121 |
| Zip-Mix maximum similarity | dclm | ARC-Challenge validation | 50 | -0.0934 | -0.05170 |
| Zip-Mix maximum similarity | dclm | ARC-Challenge validation | 100 | -0.0909 | -0.05250 |
| Zip-Mix maximum similarity | dclm | ARC-Challenge validation | 200 | -0.0915 | -0.05386 |
| Zip-Mix maximum similarity | dclm | GSM8K train questions | 50 | -0.0993 | -0.05067 |
| Zip-Mix maximum similarity | dclm | GSM8K train questions | 100 | -0.0995 | -0.05088 |
| Zip-Mix maximum similarity | dclm | GSM8K train questions | 200 | -0.0946 | -0.05208 |
| Zip-Mix maximum similarity | dclm | MMLU validation | 50 | -0.0678 | -0.05097 |
| Zip-Mix maximum similarity | dclm | MMLU validation | 100 | -0.0590 | -0.05000 |
| Zip-Mix maximum similarity | dclm | MMLU validation | 200 | -0.0618 | -0.05181 |
| Zip-Mix maximum similarity | fineweb_edu | ARC-Challenge validation | 50 | -0.0432 | -0.05197 |
| Zip-Mix maximum similarity | fineweb_edu | ARC-Challenge validation | 100 | -0.0418 | -0.05293 |
| Zip-Mix maximum similarity | fineweb_edu | ARC-Challenge validation | 200 | -0.0423 | -0.05426 |
| Zip-Mix maximum similarity | fineweb_edu | GSM8K train questions | 50 | -0.0504 | -0.05076 |
| Zip-Mix maximum similarity | fineweb_edu | GSM8K train questions | 100 | -0.0507 | -0.05100 |
| Zip-Mix maximum similarity | fineweb_edu | GSM8K train questions | 200 | -0.0476 | -0.05266 |
| Zip-Mix maximum similarity | fineweb_edu | MMLU validation | 50 | -0.0239 | -0.05039 |
| Zip-Mix maximum similarity | fineweb_edu | MMLU validation | 100 | -0.0194 | -0.04959 |
| Zip-Mix maximum similarity | fineweb_edu | MMLU validation | 200 | -0.0218 | -0.05149 |
| Zip-Mix maximum similarity | pile | ARC-Challenge validation | 50 | 0.0300 | -0.03712 |
| Zip-Mix maximum similarity | pile | ARC-Challenge validation | 100 | 0.0302 | -0.03798 |
| Zip-Mix maximum similarity | pile | ARC-Challenge validation | 200 | 0.0294 | -0.03904 |
| Zip-Mix maximum similarity | pile | GSM8K train questions | 50 | 0.0243 | -0.03662 |
| Zip-Mix maximum similarity | pile | GSM8K train questions | 100 | 0.0241 | -0.03681 |
| Zip-Mix maximum similarity | pile | GSM8K train questions | 200 | 0.0267 | -0.03766 |
| Zip-Mix maximum similarity | pile | MMLU validation | 50 | 0.0395 | -0.03543 |
| Zip-Mix maximum similarity | pile | MMLU validation | 100 | 0.0407 | -0.03466 |
| Zip-Mix maximum similarity | pile | MMLU validation | 200 | 0.0388 | -0.03651 |

## Documents at the ends of the ZIP-FIT MMLU score, seed 42

Short prefixes, so a reader can see what a high or low similarity document looks like. Not a sample for training.

| corpus | end | bucket | LZ4 CR | bytes | ZIP-FIT MMLU | ZIP-FIT GSM8K | ZIP-FIT ARC | prefix |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dclm | low | B2 | 0.523 | 181246 | 0.0009 | 0.0008 | 0.0008 | Next Article in Journal Use of Genetically Altered Stem Cells for the Treatment of Huntington’s Disease Next Article in  |
| dclm | low | B2 | 0.563 | 207072 | 0.0010 | 0.0008 | 0.0008 | tag:blogger.com,1999:blog-98322152018-11-23T17:54:59.697+08:00Carol P. AraulloStreetwise: Progressive views on Philippin |
| dclm | low | B3 | 0.611 | 165461 | 0.0012 | 0.0010 | 0.0010 | Back to previous post: Amazon & Macmillan Go to Making Light's front page. Forward to next post: Intelligence in, intell |
| dclm | low | B3 | 0.642 | 160329 | 0.0012 | 0.0010 | 0.0010 | Marketing Strategies Document Sample scope of work template 63 "Killer Marketing Strategies - By Dan S. Kennedy Presente |
| dclm | low | B2 | 0.598 | 128160 | 0.0015 | 0.0012 | 0.0013 | Part 5 out of 21 Adobe PDF icon Download this document as a .pdf File size: 2.5 MB that Palm was even acquainted with th |
| dclm | high | B5 | 0.793 | 569 | 0.1497 | 0.1557 | 0.1592 | Process of spray granulation dryer - Aug 14, 2020- The pressure spray granulation dryer is mainly composed of a feeding  |
| dclm | high | B6 | 0.814 | 528 | 0.1515 | 0.1583 | 0.1584 | International Law Lawyers In Acworth Georgia Acworth is a city in Cobb County, Georgia, United States. As of the 2000 ce |
| dclm | high | B6 | 0.839 | 545 | 0.1525 | 0.1560 | 0.1657 | Save water in your home The most efficient way to save water in the home is to limit the amount of water each time you f |
| dclm | high | B6 | 0.820 | 527 | 0.1534 | 0.1605 | 0.1644 | Nukamel Ruby - a top performer calf milk replacer launched Nukamel introduced after exhaustive research a high performin |
| dclm | high | B6 | 0.833 | 514 | 0.1570 | 0.1589 | 0.1673 | How to recover the password Eonza does not explicitly store your login password, so you cannot recover a forgotten passw |
| fineweb_edu | low | B2 | 0.515 | 372029 | 0.0006 | 0.0005 | 0.0005 | THE FATEFUL DECADE THE FATEFUL decade, 1931-1941, began and ended with acts of violence by Japan. It was marked by the r |
| fineweb_edu | low | B2 | 0.555 | 215920 | 0.0009 | 0.0008 | 0.0007 | Greek government-debt crisis /Greek debt crisis/ Greek government debt crisis articles The Greek government-debt crisis  |
| fineweb_edu | low | B2 | 0.565 | 99377 | 0.0017 | 0.0015 | 0.0015 | 3% of Australia's population (2011) /Population distribution by state/territory/ /Several hundred Indigenous Australian  |
| fineweb_edu | low | B3 | 0.636 | 111233 | 0.0017 | 0.0014 | 0.0014 | THE NEED FOR CULTURAL REVOLUTION Prof. Jose Ma. Sison Speech delivered at the U.P. Baguio College, Baguio City, on Septe |
| fineweb_edu | low | B3 | 0.640 | 95469 | 0.0020 | 0.0016 | 0.0017 | Old and New London: Volume 2. Originally published by Cassell, Petter & Galpin, London, 1878. This free content was digi |
| fineweb_edu | high | B6 | 0.866 | 536 | 0.1476 | 0.1423 | 0.1569 | During a lung biopsy, a small amount of lung tissue is removed so that it can be examined and tested in order to diagnos |
| fineweb_edu | high | B5 | 0.772 | 579 | 0.1478 | 0.1502 | 0.1598 | To deprive of a privilege, right, or power. To disenfranchise is defined as to take away someone's right to vote or to d |
| fineweb_edu | high | B5 | 0.796 | 599 | 0.1496 | 0.1459 | 0.1548 | Animal & Veterinary Helping Animal Producers Understand Medicated Feed Labels (Video) Medicated animal feeds are importa |
| fineweb_edu | high | B6 | 0.887 | 549 | 0.1504 | 0.1502 | 0.1594 | Deltas often form when rivers reach the sea. The river can carry sand and mud when it is flowing fast. As the water ente |
| fineweb_edu | high | B6 | 0.816 | 512 | 0.1595 | 0.1679 | 0.1705 | Are Buzz Aldrin’s footprints still on the moon? We consider the moon to have no atmosphere. There may be very small trac |
| pile | low | B1 | 0.037 | 67392 | -0.0390 | -0.0196 | -0.0276 | 2002/07/26/big/img_1010.jpg 2002/07/21/big/img_793.jpg 2002/07/22/big/img_720.jpg 2002/07/31/big/img_337.jpg 2002/07/27/ |
| pile | low | B2 | 0.529 | 8194 | -0.0209 | -0.0089 | -0.0153 | 75000*sqrt(17) Simplify ((-2*(sqrt(99) + 2*sqrt(99)) + (sqrt(99)*-2*5 - sqrt(99) - sqrt(99)))*-4)/(1*1*sqrt(1089) + sqrt |
| pile | low | B1 | 0.375 | 8194 | -0.0177 | -0.0035 | -0.0107 | 11? 3, 659, 7243 What are the prime factors of 676612? 2, 47, 59, 61 What are the prime factors of 420012? 2, 3, 3889 Wh |
| pile | low | B1 | 0.299 | 8194 | -0.0169 | 0.0020 | -0.0068 | is 1606573 to the power of 1/10, to the nearest integer? 4 What is 18294123 to the power of 1/7, to the nearest integer? |
| pile | low | B1 | 0.375 | 8194 | -0.0149 | 0.0031 | -0.0075 | PM? 10:07 PM What is 42 minutes after 11:20 PM? 12:02 AM What is 677 minutes after 1:37 AM? 12:54 PM How many minutes ar |
| pile | high | B1 | 0.381 | 948 | 0.1635 | 0.1706 | 0.1790 | An opera/classical/ROCK tune. Darkness but with shades of Gothic. It starts with opera voice effects, piano and French h |
| pile | high | B1 | 0.399 | 644 | 0.1658 | 0.1950 | 0.1885 | Extension { #name : #SpTreeTablePresenter } { #category : #'*Spec2-Transmission' } SpTreeTablePresenter >> defaultInputP |
| pile | high | B4 | 0.703 | 519 | 0.1756 | 0.1814 | 0.1901 | Pakistan in the ABU Radio Song Festival Pakistan have participated in the ABU Radio Song Festival twice. The Pakistani b |
| pile | high | B1 | 0.384 | 831 | 0.1773 | 0.1994 | 0.1982 | An ear for art Associated Press, file Famous Dutch painter Vincent van Gogh cut off his left ear in 1888, apparently in  |
| pile | high | B3 | 0.600 | 525 | 0.1782 | 0.1955 | 0.1943 | Cross-country skiing at the 1964 Winter Olympics – Men's 15 kilometre The Men's 15 kilometre cross-country skiing event  |

## Sum-score alpha next to the document share

Seed 42, ZIP-FIT mean, all three references. Alpha and the document share are both fractions of the draw. Excess is alpha minus the document share.

| corpus | reference | bucket | CR interval | n | document share | alpha | excess | mean similarity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dclm | ARC-Challenge validation | B1 | [0, 0.50) | 2 | 0.000 | 0.000 | 0.0001 | 0.0536 |
| dclm | ARC-Challenge validation | B2 | [0.50, 0.60) | 153 | 0.031 | 0.008 | -0.0227 | 0.0115 |
| dclm | ARC-Challenge validation | B3 | [0.60, 0.67) | 730 | 0.146 | 0.056 | -0.0904 | 0.0170 |
| dclm | ARC-Challenge validation | B4 | [0.67, 0.73) | 1223 | 0.245 | 0.151 | -0.0936 | 0.0275 |
| dclm | ARC-Challenge validation | B5 | [0.73, 0.80) | 1558 | 0.312 | 0.301 | -0.0105 | 0.0431 |
| dclm | ARC-Challenge validation | B6 | [0.80, 0.90) | 1087 | 0.217 | 0.359 | 0.1418 | 0.0737 |
| dclm | ARC-Challenge validation | B7 | [0.90, inf) | 247 | 0.049 | 0.125 | 0.0754 | 0.1126 |
| dclm | GSM8K train questions | B1 | [0, 0.50) | 2 | 0.000 | 0.001 | 0.0001 | 0.0577 |
| dclm | GSM8K train questions | B2 | [0.50, 0.60) | 153 | 0.031 | 0.008 | -0.0227 | 0.0112 |
| dclm | GSM8K train questions | B3 | [0.60, 0.67) | 730 | 0.146 | 0.055 | -0.0910 | 0.0164 |
| dclm | GSM8K train questions | B4 | [0.67, 0.73) | 1223 | 0.245 | 0.150 | -0.0945 | 0.0268 |
| dclm | GSM8K train questions | B5 | [0.73, 0.80) | 1558 | 0.312 | 0.301 | -0.0101 | 0.0422 |
| dclm | GSM8K train questions | B6 | [0.80, 0.90) | 1087 | 0.217 | 0.360 | 0.1429 | 0.0723 |
| dclm | GSM8K train questions | B7 | [0.90, inf) | 247 | 0.049 | 0.125 | 0.0754 | 0.1102 |
| dclm | MMLU validation | B1 | [0, 0.50) | 2 | 0.000 | 0.000 | 0.0000 | 0.0510 |
| dclm | MMLU validation | B2 | [0.50, 0.60) | 153 | 0.031 | 0.008 | -0.0224 | 0.0126 |
| dclm | MMLU validation | B3 | [0.60, 0.67) | 730 | 0.146 | 0.058 | -0.0879 | 0.0186 |
| dclm | MMLU validation | B4 | [0.67, 0.73) | 1223 | 0.245 | 0.156 | -0.0888 | 0.0298 |
| dclm | MMLU validation | B5 | [0.73, 0.80) | 1558 | 0.312 | 0.306 | -0.0060 | 0.0458 |
| dclm | MMLU validation | B6 | [0.80, 0.90) | 1087 | 0.217 | 0.354 | 0.1362 | 0.0760 |
| dclm | MMLU validation | B7 | [0.90, inf) | 247 | 0.049 | 0.118 | 0.0687 | 0.1117 |
| fineweb_edu | ARC-Challenge validation | B1 | [0, 0.50) | 4 | 0.001 | 0.000 | -0.0005 | 0.0175 |
| fineweb_edu | ARC-Challenge validation | B2 | [0.50, 0.60) | 233 | 0.047 | 0.016 | -0.0305 | 0.0157 |
| fineweb_edu | ARC-Challenge validation | B3 | [0.60, 0.67) | 897 | 0.179 | 0.092 | -0.0873 | 0.0234 |
| fineweb_edu | ARC-Challenge validation | B4 | [0.67, 0.73) | 1499 | 0.300 | 0.223 | -0.0763 | 0.0340 |
| fineweb_edu | ARC-Challenge validation | B5 | [0.73, 0.80) | 1414 | 0.283 | 0.307 | 0.0245 | 0.0495 |
| fineweb_edu | ARC-Challenge validation | B6 | [0.80, 0.90) | 829 | 0.166 | 0.299 | 0.1329 | 0.0821 |
| fineweb_edu | ARC-Challenge validation | B7 | [0.90, inf) | 124 | 0.025 | 0.062 | 0.0372 | 0.1138 |
| fineweb_edu | GSM8K train questions | B1 | [0, 0.50) | 4 | 0.001 | 0.000 | -0.0005 | 0.0159 |
| fineweb_edu | GSM8K train questions | B2 | [0.50, 0.60) | 233 | 0.047 | 0.016 | -0.0308 | 0.0148 |
| fineweb_edu | GSM8K train questions | B3 | [0.60, 0.67) | 897 | 0.179 | 0.091 | -0.0886 | 0.0221 |
| fineweb_edu | GSM8K train questions | B4 | [0.67, 0.73) | 1499 | 0.300 | 0.221 | -0.0785 | 0.0322 |
| fineweb_edu | GSM8K train questions | B5 | [0.73, 0.80) | 1414 | 0.283 | 0.307 | 0.0247 | 0.0475 |
| fineweb_edu | GSM8K train questions | B6 | [0.80, 0.90) | 829 | 0.166 | 0.301 | 0.1357 | 0.0794 |
| fineweb_edu | GSM8K train questions | B7 | [0.90, inf) | 124 | 0.025 | 0.063 | 0.0381 | 0.1107 |
| fineweb_edu | MMLU validation | B1 | [0, 0.50) | 4 | 0.001 | 0.000 | -0.0005 | 0.0192 |
| fineweb_edu | MMLU validation | B2 | [0.50, 0.60) | 233 | 0.047 | 0.017 | -0.0300 | 0.0171 |
| fineweb_edu | MMLU validation | B3 | [0.60, 0.67) | 897 | 0.179 | 0.095 | -0.0843 | 0.0254 |
| fineweb_edu | MMLU validation | B4 | [0.67, 0.73) | 1499 | 0.300 | 0.228 | -0.0716 | 0.0365 |
| fineweb_edu | MMLU validation | B5 | [0.73, 0.80) | 1414 | 0.283 | 0.309 | 0.0266 | 0.0525 |
| fineweb_edu | MMLU validation | B6 | [0.80, 0.90) | 829 | 0.166 | 0.292 | 0.1261 | 0.0844 |
| fineweb_edu | MMLU validation | B7 | [0.90, inf) | 124 | 0.025 | 0.059 | 0.0338 | 0.1133 |
| pile | ARC-Challenge validation | B1 | [0, 0.50) | 438 | 0.088 | 0.038 | -0.0493 | 0.0257 |
| pile | ARC-Challenge validation | B2 | [0.50, 0.60) | 604 | 0.121 | 0.066 | -0.0543 | 0.0324 |
| pile | ARC-Challenge validation | B3 | [0.60, 0.67) | 768 | 0.154 | 0.114 | -0.0393 | 0.0438 |
| pile | ARC-Challenge validation | B4 | [0.67, 0.73) | 1067 | 0.213 | 0.197 | -0.0169 | 0.0542 |
| pile | ARC-Challenge validation | B5 | [0.73, 0.80) | 1173 | 0.235 | 0.277 | 0.0427 | 0.0695 |
| pile | ARC-Challenge validation | B6 | [0.80, 0.90) | 802 | 0.160 | 0.250 | 0.0892 | 0.0915 |
| pile | ARC-Challenge validation | B7 | [0.90, inf) | 148 | 0.030 | 0.058 | 0.0280 | 0.1145 |
| pile | GSM8K train questions | B1 | [0, 0.50) | 438 | 0.088 | 0.040 | -0.0474 | 0.0264 |
| pile | GSM8K train questions | B2 | [0.50, 0.60) | 604 | 0.121 | 0.067 | -0.0534 | 0.0321 |
| pile | GSM8K train questions | B3 | [0.60, 0.67) | 768 | 0.154 | 0.115 | -0.0389 | 0.0430 |
| pile | GSM8K train questions | B4 | [0.67, 0.73) | 1067 | 0.213 | 0.196 | -0.0171 | 0.0529 |
| pile | GSM8K train questions | B5 | [0.73, 0.80) | 1173 | 0.235 | 0.276 | 0.0411 | 0.0676 |
| pile | GSM8K train questions | B6 | [0.80, 0.90) | 802 | 0.160 | 0.248 | 0.0874 | 0.0889 |
| pile | GSM8K train questions | B7 | [0.90, inf) | 148 | 0.030 | 0.058 | 0.0282 | 0.1123 |
| pile | MMLU validation | B1 | [0, 0.50) | 438 | 0.088 | 0.036 | -0.0512 | 0.0251 |
| pile | MMLU validation | B2 | [0.50, 0.60) | 604 | 0.121 | 0.066 | -0.0545 | 0.0332 |
| pile | MMLU validation | B3 | [0.60, 0.67) | 768 | 0.154 | 0.116 | -0.0378 | 0.0456 |
| pile | MMLU validation | B4 | [0.67, 0.73) | 1067 | 0.213 | 0.201 | -0.0127 | 0.0569 |
| pile | MMLU validation | B5 | [0.73, 0.80) | 1173 | 0.235 | 0.279 | 0.0446 | 0.0720 |
| pile | MMLU validation | B6 | [0.80, 0.90) | 802 | 0.160 | 0.246 | 0.0856 | 0.0927 |
| pile | MMLU validation | B7 | [0.90, inf) | 148 | 0.030 | 0.056 | 0.0260 | 0.1136 |

## What this pilot does not show

- It does not show that a model trained on the prior has lower held-out loss or higher accuracy.
- It is not the 50,000-document score or the 500,000-document CR census in the experiment README. The denominator is 5,000 documents times 3 seeds times 3 corpora, where those files exist.
- B1 is a thin bucket on FineWeb-EDU and DCLM. Mean similarity there is noisy. The decision uses B4+B5 against B6+B7, where the counts are larger.
- The bootstrap interval resamples documents inside one stream prefix. The seed range is the separate check on the stream shuffle.
- MiniF2F, MATH, HumanEval, and MBPP were not scored. The third reference is ARC-Challenge, which was public without a token.
- Equal final-training tokens are not involved. No training ran. Scoring wall time is in the timing section.

## Timing and regenerate

The first scoring attempt wrote the three FineWeb-EDU files and then failed on DCLM and the Pile with `Compression type zstd not supported` (the filesystem library had no zstd codec). That attempt is `results/ncd_pilot_run_summary_attempt1.json`. Installing the `zstandard` package and rerunning the same command kept the FineWeb-EDU files and completed DCLM and the Pile. The document count, seeds, and alignment references did not change. The datasets are public. The first failure was a missing codec.

Scoring command: `experiments/02_alignment_prior_analysis/scripts/02_compute_ncd.py --corpora fineweb_edu,dclm,pile --seeds 42,123,456 --n 5000 --val-n 200 --reference-seed 42 --workers 4`

Scoring wall time: 828.8 seconds.

Positive control, run before the corpus scores were accepted: a document that repeats the first MMLU reference string has Zip-Mix max similarity 0.911 and ZIP-FIT mean similarity 0.306. An equal-length random byte string has max similarity 0.037. The copy beats the noise, and the max exceeds the mean.

Package versions recorded by the scorer: python 3.12.3, numpy 2.5.5, pandas 3.1.1, scipy 1.18.1, datasets 5.2.0, lz4 4.4.5, pyarrow 24.0.0.

| corpus | seed | kept | wall seconds | score seconds | streamed | dropped under 512 bytes |
| --- | --- | --- | --- | --- | --- | --- |
| dclm | 123 | 5000 | 139.7 | 129.0 | 5291 | 291 |
| dclm | 42 | 5000 | 150.0 | 137.1 | 5295 | 295 |
| dclm | 456 | 5000 | 137.9 | 126.1 | 5335 | 335 |
| fineweb_edu | 123 | 5000 | 103.4 | 91.3 | 5076 | 76 |
| fineweb_edu | 42 | 5000 | 117.5 | 103.2 | 5058 | 58 |
| fineweb_edu | 456 | 5000 | 101.2 | 86.7 | 5064 | 64 |
| pile | 123 | 5000 | 133.9 | 129.3 | 5650 | 650 |
| pile | 42 | 5000 | 135.8 | 131.4 | 5648 | 648 |
| pile | 456 | 5000 | 130.4 | 126.8 | 5625 | 625 |

Regenerate the tables, figures, and this file from the score CSVs:

```bash
python experiments/02_alignment_prior_analysis/scripts/03_compute_priors.py
python experiments/02_alignment_prior_analysis/scripts/04_analysis.py
```

Figures: `results/figures/phase3_zipfit_mean_by_bucket.png`, `phase3_zipmix_max_by_bucket.png`, `phase3_zipfit_excess_mmlu.png`, `phase3_length_quartile_gap_seed42.png`.

**TLDR-end:** [zip-mix: exp02 phase3-4 pilot] On this pilot, ZIP-FIT mean similarity does not clear the pre-registered bar. Either the mid band does not beat its document share, or it does not beat B6–B7 on mean similarity, on too many corpus-by-reference settings for the hypothesis to hold.
