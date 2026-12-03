# Addons

`./nnue` runs every executable `addons/*/hook` on each pipeline event, with
the event and phase as arguments and the details in `NNUE_*` variables
(`NNUE_RUN`, `NNUE_RUN_DIR`, `NNUE_CANDIDATE_NET`, `NNUE_REFERENCE_NET`,
`NNUE_EVENT_JSON`, `NNUE_TMUX_PANE`). An addon is active while its hook
is executable (`chmod -x` turns it off). A failing addon is reported and the
pipeline continues. Without addons the pipeline runs on one machine as before.

- `forge`: takes this host out of Forge games while it trains, and puts it
  back when training ends or fails (`forge worker set self:0 / self:max --own`:
  Forge resolves the host and leaves holds with another reason alone).
- `event_hooks`: delivers the HOOK_EVENTS events (default done,fail) to the
  agent that runs the training. Launch with
  `NNUE_AGENT_PANE=[host:]session:window.pane` to paste them into that tmux
  pane; without it they go to the llmsh ntfy topic (NotifAI, llmsh:1.1 on
  pwa-llm) as before. Never name the training's own shell: pasted text runs
  there. `NNUE_AI_STDIN_ENABLE=0` turns it off.

- `prune`: when training and export pass, deletes every checkpoint of the run
  but the last (a rerun and `continue_from` need only that one, with `init/`).
  Failed runs are left alone; `NNUE_KEEP_CHECKPOINTS=1` keeps them all.

`forge` does nothing where the `forge` command is missing.
