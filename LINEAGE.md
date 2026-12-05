# Enyo net lineage

## Reading a name: enyo-A.P.I

A = architecture: the shape of the network. A new number for every
    architecture.json change.

    26  layer stacks (8 output stacks), width 1024, stack chosen by piece
        count; HalfKAv2_hm + full threat inputs. First own architecture.
    27  26 widened to 1280. Test only, rejected.
    28  26 with the stack chosen by game phase instead of piece count.
    29  28 widened to 1280.                         <- current main line
    30  28 with fc0 64 instead of 32. Test only, not promoted.
    31  28 widened to 1280 and fc0 64. Test only, not promoted.
    32  29 with 16 stacks by finer game phase (one per phase up to 10).
        Screen only (32.0.1), neutral.

P = promotion: how many times this architecture has produced a new main
    line net. The first net of a new architecture is P = 0.
I = iteration: the candidate number for that promotion, from 1. A rejected
    candidate uses up its number.

A candidate A.P.I is trained from the main line net A.(P-1). When it is
accepted it becomes main line A.P, and the next candidate is A.(P+1).1.

Example: 29.2.4 was the 4th candidate after main line 29.1, was accepted
and became 29.2. Its child 29.3.1 was accepted and became 29.3. Screens
also use iteration numbers (29.4.1, 29.4.2), so the next candidate is
enyo-29.4.3.

Names before 2026-11-29 carried an -rcN suffix and stay as committed.

## Now

Main line and reference net (~/assets/nets/reference.nn): enyo-29.3.1
(29.3), since 2026-12-05. Next candidate: enyo-29.4.3 (29.4.1-2 are screens).

## History

Bold rows are the main line: each became the reference net. "vs nn-1a298"
is at 25k nodes with the same Enyo engine on both sides, unless marked timed
(10+0.1).

| Name | Promotion | Role | What it is | Result |
|---|---|---|---|---|
| 26.0.0-rc1 | - | void | first Bullet layer-stacks run, loader bug | - |
| **26.0.0-rc2** | **26.0** | **main line** | scratch root: layer stacks, piece-count buckets, width 1024, 28B | -26.5 vs nn-1a298 (timed) |
| 26.0.0-rc3 | - | baseline | 4B, for the variant tests rc4-rc8 | - |
| 26.0.0-rc4 | - | variant | Enyo HalfKA king layout | rejected -2.9 |
| 26.0.0-rc5 | - | variant | phase buckets | +3.5 (kept, later dropped) |
| 26.0.0-rc6 | - | variant | fc0 width 64 | rejected -15.2 |
| 26.0.0-rc7 | - | variant | king layout + phase | cancelled |
| 26.0.0-rc8 | - | variant | width 1536, 4B | rejected -17.2 |
| **26.0.0-rc9** | **26.1** | **main line** | rc2 + 28B (stage 2), peak lr 2e-4 | +15.6 vs rc2; -15.3 vs nn-1a298 (timed) |
| 26.0.0-rc10 | - | baseline | phase buckets, 1024, 10B | - |
| 26.0.0-rc11 | - | variant | phase buckets, 1536, 10B | rejected -7.4 vs rc10 |
| 26.0.0-rc12 | - | variant | rc9 converted to phase buckets + 6B | rejected -9.5 vs rc9 |
| 26.0.0-rc13 | - | variant | piece-count, 1280, 10B | about even (-3.0) vs rc14 |
| 26.0.0-rc14 | - | baseline | piece-count, 1024, 10B | - |
| **26.0.0-rc15** | **26.2** | **main line** | rc9 + 28B (stage 3), full T60T70 data | +13.0 vs rc9; +2.5 +-10.1 vs nn-1a298 (timed) |
| 26.3.0-rc1 | - | candidate | rc15 + 28B (stage 4) | +1.4 +-4.3 vs rc15 (6000 games); not promoted |
| 27.0.0-rc1 | - | architecture test | rc9 widened to 1280 + 28B | rejected: -8.6 +-5.4 vs rc15 (equal history) |
| **28.0.0** | **28.0** | **main line** | architecture 28 = 26 with phase buckets; rc15 converted to phase buckets + 28B | +3.3 +-4.2 vs rc15 (6000 games, non-regression); -47.5 vs nn-1a298 |
| 28.1.0-rc1 | - | A/B arm A | 28.0 + 1B relabelled by Enyo itself (20k nodes) | rejected: -10.0 +-6.2 vs rc2 |
| 28.1.0-rc2 | - | A/B arm B | the same with the original Stockfish labels | control |
| **28.1.3** | **28.1** | **main line** | 28.0 + 28B (280 x 100M) on the Leela BT4 relabels of 8 of its 10 sources | +28.5 +-14.3 vs 28.0 (1498 games); -32.1 vs nn-1a298 |
| 28.2.1 | - | candidate | 28.1 + 28B on 21 BT4 files (adds the 12 test80-2023 relabels) | inconclusive: +2.8 +-9.4 vs 28.1 (1500 games); not promoted |
| 28.2.2 | - | candidate | as 28.2.1, 44B (440 x 100M) | inconclusive: +6.7 +-8.8 vs 28.1 (1500 games); -33.2 vs nn-1a298 (-1.1 +-8.9 vs 28.1); not promoted |
| **29.0.1** | **29.0** | **main line** | architecture 29 = width 1280: 28.1.3 widened (evaluates identically) + 28B on the 21 BT4 files (28.2.1 recipe) | -9.5 +-9.0 vs 28.1 timed (1500 games); +13.9 +-9.1 vs 28.1 at 25k nodes; -20.4 vs nn-1a298 |
| 30.0.1 | - | candidate | architecture 30 = fc0 64: 28.1.3 widened (evaluates identically) + 28B (28.2.1 recipe) | -7.6 +-8.9 vs 28.1 timed (1500 games, inconclusive); +4.9 +-9.1 vs 28.1 at 25k nodes; -29.4 +-6.5 vs nn-1a298 (28.1.3 -34.3); not promoted |
| 31.0.1 | - | candidate | architecture 31 = 1280 and fc0 64: 28.1.3 widened in both + 28B (28.2.1 recipe) | -6.3 +-8.7 vs 28.1 timed (1500 games); +17.9 +-9.0 vs 28.1 at 25k nodes; -19.2 vs nn-1a298: equal to 29.0.1 per node and slower; not promoted |
| 28.2.4 | - | candidate | 28.1 + 28B, the 28.2.1 recipe with peak lr 4e-4 instead of 2e-4 | -3.2 +-8.3 vs 28.1 timed (1500 games); +3.5 +-9.0 vs 28.1 at 25k nodes; not promoted |
| 29.1.1 | - | candidate | 29.0.1 + 28B with its own recipe (second stage on the same 21 BT4 files) | +4.6 +-8.9 vs 29.0 timed (1500 games); +3.8 +-8.8 vs 29.0 at 25k nodes (29.0.1 -27.2, 29.1.1 -23.4 vs nn-1a298, enyo_b8ec454); not promoted |
| **29.1.2** | **29.1** | **main line** | 29.0.1 + 28B, second stage on the 21 BT4 files with piece-count target 0.8 at 8 pieces (default 0.4) | +3.0 +-5.6 [0, 5] and +1.5 +-5.6 [-3, 1] vs 29.0 at 25k nodes (5000 games each; pooled about +2.3 +-4.0, LOS 87%): promoted as a continuation with no regression |
| 29.2.1 | - | screen | 29.1.2 + 4B, our loss (control for 29.2.2/29.2.3) | held-out 3-16 loss 50.13 (29.1.2 50.03): no change |
| 29.2.2 | - | screen | as 29.2.1 with SF19 loss constants (pow 2.434, in 285.27/295.65, out 289.13/379.99) | held-out 3-16 50.20: no gain; output scale becomes nn-1a298s |
| 29.2.3 | - | screen | as 29.2.2 plus asymmetry 0.2287 | held-out vs results better (3-16 235.59 vs 236.67), vs scores 17-32 worse (42.60 vs 41.72); +0.3 +-5.6 vs 29.2.1 at 25k nodes (5000 games): neutral, not adopted |
| **29.2.4** | **29.2** | **main line** | 29.1.2 + 112B (4x a stage) on all 42 BT4 relabel files (653 GB, was 21), recipe as 29.1.2 | +7.7 +-5.1 [-3, 1] vs 29.1 at 25k nodes (LLR 2.30/2.20, LOS 99.8%, 5898 games): promoted; -14.9 +-6.4 vs nn-1a298 (4000 games); held-out 3-16 loss 48.51 (29.1.2 50.03, nn-1a298 47.73) |
| **29.3.1** | **29.3** | **main line** | 29.2.4 + 28B second stage on the 42 BT4 relabel files, peak lr 1e-4 | +1.9 +-3.9 [-3, 1] vs 29.2 at 25k nodes (LLR 1.28/2.20, LOS 82.5%, 10000 games, cap): promoted; -10.0 +-6.2 vs nn-1a298 (UHO, 4000 games) |
| 28.2.5 | - | candidate | 28.1.3 + 112B on all 42 BT4 relabel files, width 1024, 29.2.4 recipe (pwa-hak) | -3.4 +-5.3 vs 28.1 at 25k nodes (4000 games, WOMP): more data gives 1024 nothing; +1.7 +-3.8 vs 29.3.1 timed 10+0.1 (5000 games): equal; not promoted, 1024 line ends |
| 29.4.1 | - | screen | 29.3.1 + 4B, peak lr 1e-4 (control for 32.0.1 and 29.4.2, pwa-hak) | held-out slightly worse than 29.3.1 (+0.16 +-0.05 x1e-4 vs scores): more of the same data gives nothing |
| 32.0.1 | - | screen | architecture 32 = 29 with 16 fine phase stacks (bucket scheme 2; phases 0-10 one stack each): 29.3.1 split (evaluates identically) + the same 4B (pwa-llm) | +0.1 +-4.7 vs 29.4.1 at 25k nodes (5000 games): neutral; held-out phase 3 better (-2.5), rest equal; not promoted |
| 29.4.2 | - | screen | as 29.4.1 with piece_count_target 1.0,1.0,1.0,1.0,0.75 (2-6 pieces 7% -> 14% of the mix, pwa-hak) | -1.2 +-4.7 vs 29.4.1 at 25k nodes (5000 games): neutral; held-out unchanged, also at phases 1 and 3; not adopted |

Notes:
- 2026-12-05: `enyo-29.2.5` was renamed `enyo-29.3.1` (file, net header name, run directory, build.json, benchmarks/stockfish-net.jsonl, sprt.db): the child of a promotion starts the next promotion. The weights are unchanged. Forge run ids and run logs keep the old name.
- `enyo-28.0.0` was named `enyo-28.0.0-rc1` until 2026-11-30 (file, header name, header architecture 26 -> 28 and sprt.db renamed; weights unchanged).
- Leela BT4 labels gave 28.1 its gain. More data (28.2.1) and a longer stage (28.2.2) gave none.
- Width 1280 lost to 1024 on the old labels (27.0.0-rc1). With BT4 labels it gains per node (29.0.1) but costs 12-15% nodes/s; fc0 64 adds nothing on top (31.0.1).
- Our nets trail nn-1a298 mostly at 3-16 pieces, in decided minor and rook endings (held-out loss on test80-2024-03). More endgame weight in training (29.1.2) moved accuracy to <=8 pieces at the expense of the rest: the second stage, not the weighting, made 29.1.2 better.
- Architectures 1-25 and the per-run log: `git show 4d9d993a:LINEAGE.md`.

## Reservations

