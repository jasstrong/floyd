# Floyd

A small Python harness that hooks a large language model up to a
Z-machine interpreter and lets it play Infocom-era (and Inform-era)
text adventures, with cumulative-learnings consolidation across deaths.

Named after the cheerful demolitions-robot from *Planetfall*.

## What it does

Floyd is a loop. It reads game output from a Z-machine interpreter
running as a subprocess, sends it to an LLM as a user message, parses
a `CMD:` line out of the model's reply, and pipes that command back to
the interpreter. It also:

- Injects a *lore file* (a summary of the game's source material) into
  the system prompt so the model has the cultural/narrative context
  it needs.
- Detects death (and the various restart-prompt variants used by
  Infocom and Inform games) and runs a *consolidation* step: it asks
  the model to summarise what it learned from the just-finished life,
  then prepends that summary to the system prompt of the next life.
- Provides a `keypress` tool, exposed only when the game text looks
  like a press-any-key prompt, so the model can send raw keystrokes
  to interface moments (restart menus, hint systems, etc.) without
  trying to type "yes" or "continue".

## What you need

- Python 3.10+ and the `openai` package.
- A Z-machine interpreter. [`bocfel`](https://github.com/cspiegel/bocfel)
  is recommended (handles multi-window Inform games correctly); the
  classic `dfrotz` works for Infocom-era games but mangles overlay
  windows in Inform games like *Curses*.
- An OpenAI-compatible inference endpoint. Floyd has been exercised
  against [LocalAI](https://github.com/mudler/LocalAI),
  [llama-server](https://github.com/ggerganov/llama.cpp), and the
  actual OpenAI API; anything that speaks the OpenAI chat-completions
  protocol should work.
- A Z-machine story file (`.z5`/`.z8`/`.zblorb`). Bring your own —
  Infocom story files are typically copyrighted and not redistributed
  here. *Curses* (Graham Nelson, 1993) is freeware and a good starting
  point if you don't have anything to hand.

## Quick start

```bash
# Configure the model endpoint
export OPENAI_API_BASE=http://localhost:8080/v1
export OPENAI_API_KEY=sk-anything
export FLOYD_MODEL=your-model-name

# Run
python floyd.py path/to/game.z5
```

Floyd will tee its session to a timestamped log file under
`transcripts/` (created at runtime). Lore files live alongside
`floyd.py`; see `hhgttg-book-summary.txt` and `planetfall-overview.txt`
for two examples written for the games of the same name.

## A note on walkthroughs

For a game like *Hitchhiker's Guide to the Galaxy*, layer-3 puzzles
(those whose solutions are not derivable from the in-game text or
from the source novel) require external scaffolding. A walkthrough,
fed to the model as part of the lore, lets it bridge these.

For HHGTTG specifically the
[eristic.net walkthrough](http://www.eristic.net/games/infocom/hhg.html)
is excellent. Fetch it for your own use and supply it as a lore file;
do not redistribute it.

## License

MIT. See `LICENSE`.
