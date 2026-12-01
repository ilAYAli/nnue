# Addons

`./nnue` runs every executable `addons/*/hook` on each pipeline event, with
the event and phase as arguments and the details in `NNUE_*` variables
(`NNUE_RUN`, `NNUE_RUN_DIR`, `NNUE_CANDIDATE_NET`, `NNUE_REFERENCE_NET`,
`NNUE_ENGINE_STATIC_JSONL`, `NNUE_STOCKFISH_NET_LEDGER_EXTRA`,
`NNUE_EVENT_JSON`, `NNUE_TMUX_PANE`, ...). An addon is active while its hook
is executable (`chmod -x` turns it off). A failing addon is reported and the
pipeline continues. Without addons the pipeline runs on one machine as before.

- `forge`: takes this host out of Forge games while it trains, and puts it
  back when training ends or fails. Only a hold it set itself is released.
- `coordinator-sync`: when the pipeline runs on another host than the Forge
  coordinator, fetches the static-eval data before that gate, and before the
  SPRT copies the candidate net to the coordinator and fetches the
  coordinator's Stockfish-net ledger.

Both are no-ops when Forge or the coordinator is not reachable.
`NNUE_FORGE_COORDINATOR` (default `pwa-llm`) and `NNUE_FORGE_WORKER` (default
the short hostname) override the names.
