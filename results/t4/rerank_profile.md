# T4 idea 2: would a shared tier-2 rerank pay? (profile)

**Provisional times** (Mac laptop, one thread; machine state: AC power, Low Power Mode off, caffeinated; git 83e452e-dirty). The counts are deterministic. `uv run scripts/t4_report.py rerank-profile` = `roundbench --rerank-profile` on the real index (`data/index/msmarco_n2200_s1.2_b6`, 6-bit residual tier 2, 196 bytes per record), nprobe 220, k′ 2000, k 50; the first 105 rounds of each tasks file cut into the groups a worker is handed; mean over groups of the median of 5 repeats.

- **records asked for twice** = distinct tier-2 records of a group that more than one of its queries has among its k′ candidates, as a share of the group's distinct records. **requests saved** = 1 − distinct records ÷ (group size × k′): the fetches a shared rerank would not repeat.
- **rerank share** = the per-query rerank stages of the batched round (interleaved scan) ÷ the round.
- **per-query rerank, cold / hot** = `Searcher::rerank` on each query's candidates, right after a scan of the group (cold), and again at once with every record in cache (hot). cold − hot is all the memory wait there is to save.
- **shared prototype** = sort the (id, query) pairs of the group (the union build), prefetch and read each distinct record once, score it with the NEON tier-2 scorer for every query that asked. Its hits are checked against the round's, bit for bit, before timing.
- **round saved** = (per-query cold − shared) ÷ round: as built, and if the union build were free. Negative = slower.

| rounds | w | group of | records asked for twice | requests saved | round ms | rerank share | per-query rerank ms: cold / hot | shared prototype ms: union + score | round saved: as built / union free |
|---|---:|---:|---:|---:|---:|---:|---|---|---|
| trecrag, real | 4 | 4 | 16.0% | 17.3% | 4.35 | 4.8% | 0.206 / 0.194 | 0.055 + 0.207 | -1.29% / -0.03% |
| trecrag, real | 8 | 4 | 17.1% | 18.2% | 4.32 | 4.7% | 0.205 / 0.195 | 0.055 + 0.207 | -1.32% / -0.05% |
| trecrag, real | 8 | 8 | 23.9% | 29.9% | 8.25 | 4.8% | 0.410 / 0.391 | 0.116 + 0.419 | -1.50% / -0.10% |
| trecrag, shuffled | 4 | 4 | 0.6% | 0.6% | 4.59 | 4.6% | 0.211 / 0.195 | 0.055 + 0.207 | -1.11% / +0.09% |
| trecrag, shuffled | 8 | 4 | 0.5% | 0.5% | 4.58 | 4.6% | 0.211 / 0.196 | 0.055 + 0.207 | -1.11% / +0.09% |
| trecrag, shuffled | 8 | 8 | 1.3% | 1.3% | 8.75 | 4.6% | 0.425 / 0.393 | 0.115 + 0.420 | -1.26% / +0.06% |
| bcp, real | 4 | 4 | 9.0% | 9.0% | 4.20 | 4.8% | 0.210 / 0.198 | 0.055 + 0.209 | -1.28% / +0.02% |
| bcp, real | 8 | 4 | 9.9% | 9.7% | 4.19 | 4.8% | 0.210 / 0.198 | 0.055 + 0.209 | -1.28% / +0.03% |
| bcp, real | 8 | 8 | 21.3% | 22.0% | 7.98 | 4.8% | 0.417 / 0.396 | 0.115 + 0.421 | -1.49% / -0.05% |
| bcp, shuffled | 4 | 4 | 0.6% | 0.6% | 4.41 | 4.8% | 0.215 / 0.199 | 0.055 + 0.211 | -1.16% / +0.09% |
| bcp, shuffled | 8 | 4 | 0.5% | 0.5% | 4.41 | 4.7% | 0.216 / 0.199 | 0.055 + 0.211 | -1.14% / +0.11% |
| bcp, shuffled | 8 | 8 | 1.3% | 1.3% | 8.41 | 4.7% | 0.430 / 0.400 | 0.115 + 0.423 | -1.29% / +0.08% |
| trecrag, real (**tier-2 prefetch off**) | 8 | 8 | 23.9% | 29.9% | 9.15 | 13.9% | 0.855 / 0.486 | 0.115 + 0.658 | +0.89% / +2.15% |

**Decision: not implemented.** The gate was a plausible round-time saving of at least 2%.

- The rerank is 4.6 to 4.8% of a batched round, and real groups repeat 9 to 30% of their tier-2 requests. Even if a repeated request cost nothing at all, the round would gain at most 1.4% (share × requests saved, the largest row).
- A repeated request does not cost nothing: the record must still be scored for each query that asked (the score depends on the query), and that is where the time is. With the tier-2 prefetch on, the rerank right after a scan takes at most 0.38% of a round longer than the same rerank with every record already in cache: the stage is bound by the scorer's arithmetic, not by the random reads. The reads are random, but the candidate list is known in advance, so the prefetch issues them eight candidates ahead and the wait overlaps the scoring. The last row shows what is hidden: with the prefetch off the same rerank takes 1.8× as long cold as hot, and is 13.9% of the round instead of 4.8%.
- The prototype is therefore not faster: -1.5 to -1.1% of the round as built (the sort of the group's (id, query) pairs costs more than the reads it saves), and -0.10 to +0.11% with the union for nothing.
- Cross-round groups (`--group-scope queue`) are bounded by the shuffled rows: unrelated queries ask for the same record about 1% of the time, so a second round adds nothing to share.

