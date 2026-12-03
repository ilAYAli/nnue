# Agent Rules

Repository-wide standing conventions. These rules always apply. Specialized workflows belong in `SKILL.md`.

Answer questions directly and use read-only inspection as needed.

## Repository

- `defaults.json` — complete shared training configuration.
- `build.json` — active run; only values that differ from `defaults.json`.
- `architecture.json` — trainer/export/runtime contract.
- `LINEAGE.md` — canonical run-name and parent registry.

## Hosts & Forge

1. `pwa-llm` is the only Forge coordinator.
2. Long-running GPU training may run on `pwa-llm` or `pwa-5090`.
3. All servers you work on must have a tmux session names `nnue_cmd`
4. All commands must be executed in the `nnue_cmd` session.
5. Never create, rename, or interrupt tmux windows.
6. Never duplicate or interfere with active Forge jobs.

## Configuration

7. Never initialize, copy, blend, or otherwise use foreign NNUE weights. Read-only inspection of foreign weights and evaluations is allowed for architecture and diagnosis; record what was inspected. Stockfish-labeled data is permitted.
8. `build.json` must not restate defaults or define undeclared parameters.
8. The only tracked diff during training should be `build.json`.
   Exceptions to this rule are needed changes for the build/iteration to succeed (nnue, Bullet, ...)
or explicitly approved architecture changes specified in `architecture.json`
9. Every run uses exactly one of `continue_from` or `initialize_from`; only an explicitly approved lineage root may omit both.
10. `initialize_from` should only be used for a compatible architecture change that preserves the parent information
11. `architecture.json` changes to this file requires explicit approval.

## Run naming

12. Format: `enyo-{architecture}.{promotion}.{iteration}`, e.g. `enyo-28.1.3`.
  `architecture` increments on an `architecture.json` change, resetting `promotion` to 0 and `iteration` to 1.
  `promotion` increments on acceptance, resetting `iteration` to 1.
  `iteration` is the candidate number within a promotion; a rejected candidate uses up its number.
  Older nets keep their `{a}.{p}.0-rc{n}` names, where `rc{n}` is iteration n (`enyo-28.1.0-rc2` was 28.1.2).
13. Put descriptions in `hypothesis`, never in the run name.
14. Never invent a naming scheme; ask first if the reservation flow does not fit.
15. Reserve every run name and host in `LINEAGE.md` before launch.
16. Run names that have no historical value can be reused.


## Experiment contract
17. Read `IMPROVEMENT_PLAN.md` before selecting an experiment.
18. Change exactly one meaningful variable per iteration.
19. `build.json` must contain a concise hypothesis explaining **why**.
20. During training, no source file may be modified except `build.json`, unless the iteration is an architecture experiment or requires a build-critical fix (a change required for that iteration to build or run).
21. Commit unrelated changes individually; never bundle them into the same commit as the active iteration's tracked diff. A build-critical source change required for an iteration belongs in that iteration's commit with `build.json` (and `architecture.json` when applicable). A semantic trainer change is its own experiment and must not be combined with a corpus or hyperparameter change.
22. Training/testing should always be active; never stop unless user interaction is required.
23. All build.json changes should be valudated with SPRT
23a. Net gate (25k nodes, `./nnue train`; real gains are ~+3 Elo, which a
    5000-game [0, 5] gate cannot show; 5000 games at 25k nodes take about
    12 minutes on the fleet, so long gates are cheap):
    - Screen first: a candidate whose held-out loss at 3-16 pieces
      (test80-2024-03, never trained on) is not better than its parent's
      plays no games.
    - Continuations (same recipe, more data or training) are gated for
      no regression: `SPRT_ELO0=-3 SPRT_ELO1=1 GATE_KEEP_LOS=50
      GAMES=10000` (at the cap, an estimate >= 0 passes).
    - Recipe changes (one new variable): `SPRT_ELO0=0 SPRT_ELO1=3
      GAMES=20000` (about +-2.8 Elo at the cap). A positive but unproven
      change is not promoted; it rides along in the next continuation.
    - Every 3-4 promotions, play 20000 games at 25k nodes against the
      lineage anchor (enyo-29.0.1, about +-2.8 Elo) to catch neutral
      promotions adding up to a loss.
# Candidate vs its continue_from/parent net; early H0/H1 stopping enabled
```
HOOK_EVENTS=fail,done GAMES=10000 \
  ./tools/validate/sprt_net.py \
  --early-stop \
  --candidate ~/assets/nets/enyo-28.1.3.nn \
  --reference ~/assets/nets/enyo-28.0.0.nn
```
# If the former is inconclusive, validate the candidate against Stockfish; run the full length

```
HOOK_EVENTS=fail,done MIN_SLOPE=0.05 SKIP_SMOKE=1 GAMES=4000 \
  ./tools/validate/sprt_net.py \
  --candidate ~/assets/nets/enyo-28.1.3.nn \
  --reference ~/assets/nets/nn-1a298aa575a0.nnue
```


24. Integrity gates (export, distinct-net, engine-load, start-position, catastrophic static) must pass before promotion; residual improvement is report-only.
25. SPRT vs. Stockfish is only needed if SRPT vs. the previous champion is inconclusive
26. Generated runs, caches, datasets, and validation output must never remain as source changes.

## Events & launch

27. NNUE completion is event-driven: `done`/`fail` arrives automatically via `llmsh`; never poll or arm background waiters.
28. Never launch a duplicate while a run is in flight.
29. For a long-running command ensure that you poll for completion
31. Keep `AUTO_ADVANCE` disabled unless explicitly requested for a single-host run.
32. On rejection, pick one new hypothesis; on acceptance, advance the
    data slice.
33. After a promotion is selected, record it in `LINEAGE.md`, point `~/assets/nets/reference.nn` at the
    promoted net on every host (verify the sha256 first), and rebuild the reference engine
    (`~/code/chess/forge/scripts/deploy_enyo.sh <main> --reference`): it embeds `reference.nn` at build time.

## Validation

34. Report games, Elo, confidence interval, LLR, LOS, draw rate, failures, and test conditions.
35. Compare candidates only under identical engines, books, time controls, and worker conditions.
36. Reject invalid exports, duplicate nets, engine-load failures, and catastrophic static failures.
37. Do not select a parent until every parallel candidate from the same parent has completed, failed, or been voided.
38. Preserve reproducibility evidence; never delete the only recorded copy of a result.

## Git

39. Work directly on `main`; never create branches.
40. Never pull on `pwa-llm`; integrate by fetch + cherry-pick.
41. Avoid fixup commits; amend when practical.
42. Never add AI or bot co-author trailers.
43. Stage only requested files and verify commit identity.
44. Include SPRT Elo in the commit subject whenever a result exists.
45. Never modify other repositories unless explicitly given permission
46. Before a `pwa-5090` winner becomes a parent, transfer the entire `runs/{run}/` directory, verify the checkpoint SHA-256, and confirm `continue_from` resolves to the optimizer checkpoint rather than the exported-net fallback.
47. Never point `reference.nn` at an active, rejected, or foreign net.
