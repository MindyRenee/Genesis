# Official ARC resources for Genesis

This integration supports two different benchmark formats:

- **ARC-AGI-1** is a static grid-transformation benchmark. Tasks contain demonstration input/output grids and one or more test inputs. Answers must match the exact grid, including dimensions, colors, and cell positions.
- **ARC-AGI-3** is an interactive environment benchmark. Genesis receives observations, chooses actions, and uses feedback to learn the environment and make progress.

## Official upstream sources

- ARC-AGI-1 dataset and human testing interface: https://github.com/fchollet/ARC-AGI
- ARC-AGI-1/2 format guide: https://arcprize.org/guide/1
- ARC-AGI-3 toolkit and environment API: https://github.com/arcprize/ARC-AGI
- ARC-AGI-3 documentation: https://docs.arcprize.org/

The ARC-AGI-3 Python toolkit is installed as an optional dependency pinned in pyproject.toml. It is a game/environment API, not a reasoning model. Genesis' reasoning and action-selection logic remains separate.

For the current upstream compatibility review, adapter fixes, and regression-test status, see [the ARC upstream audit](UPSTREAM_AUDIT.md).

## Install

Run from the Genesis repository root:

    bash scripts/install_arc_resources.sh

The script clones the official ARC-AGI-1 repository to data/arc/ARC-AGI-1. On desktop Python it installs Genesis with the optional official ARC-AGI-3 toolkit; in Termux it installs the toolkit directly to avoid forcing all desktop-oriented base dependencies. The dataset is kept outside source control; do not commit downloaded benchmark data.

Set GENESIS_ARC1_DIR if the dataset clone should live elsewhere. Set ARC_API_KEY to a key from https://three.arcprize.org if you need additional ARC-AGI-3 games available to registered users. The toolkit can use an anonymous key when none is set, but available games may be limited.

## ARC-AGI-1 solving

ARC-AGI-1 is connected to Genesis' existing `SpatialReasoner`; this is not a separate model. From the repository root with the Python package installed:

    from parietal_lobe.arc_solver import solve_arc1_task
    from parietal_lobe.arc_sources import list_arc1_tasks

    task_path = list_arc1_tasks("training")[0]
    result = solve_arc1_task(task_path)
    print(result.solved, result.rule, result.predictions)

The solver converts the demonstration grids to Genesis `Grid` objects and searches the existing symbolic transformation space. It returns predictions only when the selected rule exactly reproduces every training pair. An unsolved task returns diagnostic information rather than claiming success. Search limits can be configured through `max_depth`, `beam_width`, `max_nodes`, and `time_budget`.

You can run the solver directly from the repository root, including in Termux:

    python scripts/arc1_solve.py
    python scripts/arc1_solve.py --split training --index 0
    python scripts/arc1_solve.py data/arc/ARC-AGI-1/data/training/007bbfb7.json
    python scripts/arc1_benchmark.py --split evaluation --time-budget 3

`arc1_solve.py` reports every guess (`--num-guesses`, default 2, matching the official two-attempt rule) and, when the task file includes test outputs, whether the first guess and any guess are correct. `arc1_benchmark.py` runs a whole split and reports pass@1, pass@2, unsolved tasks, and verified-but-wrong answers (rules that fit every demonstration but miss the test). Among rules that fit the demonstrations equally, the solver prefers the fewest transforms and then the smallest parameter description, counting every entry of a lookup table, so memorised colour maps and shape tables rank below compact rules.

The command prints JSON with the exact-verification status, rule, predictions, search cost, and failure diagnostics. Exit status is 0 for a verified solve, 1 for an unsolved task, and 2 for an input/setup error. The default search budget is deliberately bounded; an unsolved result does not prove a task is impossible.

## Python API

    from parietal_lobe.arc_sources import (
        list_arc1_tasks, load_arc1_task, arc1_problem_view,
    )
    from parietal_lobe.arc_solver import solve_arc1_task

    task_path = list_arc1_tasks("training")[0]
    task = load_arc1_task(task_path)
    problem = arc1_problem_view(task)  # test outputs omitted by default
    result = solve_arc1_task(task_path)

Live ARC-AGI-3 play is hers: the `arcade_*` tools and the volition
`play` urge drive `worlds/games/arcade.py`, which chooses every move
through her own `GameMemory` (TD values, novelty, carried level paths)
and reports consequences back through `it_acted`/`neuro_impulse`.
There is no external policy or episode runner — nothing chooses or
acts for her.

## Integrity and evaluation rules

- ARC-AGI-1 grids are validated as rectangular grids with integer colors 0..9 and maximum dimensions 30 × 30.
- Test outputs are omitted by default from arc1_problem_view so the agent-facing view does not reveal answers.
- Keep training and evaluation splits distinct. Develop on training tasks; reserve evaluation tasks for controlled measurements. Repeatedly tuning against evaluation scores makes them unsuitable as unbiased final measurements.
- Retain ARC-AGI-3 observations, actions, and recordings for reproducibility. Never expose API credentials in source files, recordings, logs, or commits.
- Her arcade sessions recover from `GAME_OVER` with `RESET`, stop a bout on `WIN` or the bout move budget, and journal every transition (`arcade_enter`/`move`/`bout`/`win`/`level`/`leave` events).

## ARC-AGI-3 play

She plays through `worlds/games/` — `arcade.py` (`Arcade`, her session
and move loop), `official.py` (`OfficialGames`/`GameSession` — the
`arc-agi` toolkit SDK behind plain `Board` objects), `memory.py`
(`GameMemory` — her per-game TD values and novelty), `latent.py`,
`sight.py`, `directions.py`. Play is voluntary: the `play` urge in
volition and the `play` intention kind gate on her own state, and the
eight `arcade_*` tools let her enter, look, and act whenever she
chooses. `GENESIS_ARC_MODE` picks the wire (`online`/`normal`/
`offline`); `OfficialGames.close()` closes the scorecard at shutdown.

What the integration relies on from the toolkit (`arc-agi`):

- **Board.** Observations are `arcengine.FrameDataRaw`; the board is
  the private `frame` field (64x64 layers, colours 0..15).
  `official.board_from_observation` extracts it into a plain `Board`.
- **States.** `NOT_PLAYED`, `NOT_FINISHED`, `WIN`, `GAME_OVER`. `WIN`
  means every level is cleared. After `GAME_OVER` the only valid
  action is `RESET`, which restarts the current level.
- **Actions.** `ACTION1`..`ACTION5` and `ACTION7` take no data.
  `ACTION6` is a click and requires `{"x": column, "y": row}` with
  integers 0..63; `GameSession.step` rejects it without coordinates.
- **Scoring.** Official ARC-AGI-3 scoring is per completed level,
  `(human_actions / agent_actions)^2` capped at 1.15, weighted toward
  later levels; every submitted action counts, `RESET` included.

`GameMemory.choose` is her whole policy: untried-here novelty
(`NOVELTY/√(1+tries)`), TD(0) state values, effect rate, carried
level-path bonus, and jitter — her own exploration, no external
chooser.

## Her brain during ARC-AGI-3 play

- **Outer world** — every board arrives via `OuterWorld.perceive`
  and every move leaves via `it_acted`, so boards and moves update
  her experiential latent space, workspace, and episodic memory like
  anything else she sees.
- **Chemistry** — moves fire `neuro_impulse` through the body's own
  channel: dopamine on reward prediction error, acetylcholine on a
  new board, cortisol/NE on game over, endorphin/serotonin on a win.
- **Sensorimotor** — each move's predicted latent vs. observed
  latent goes through the cerebellar comparator; strong misses fire
  her NE orienting impulse.
- **Volition** — the `play` urge wins arbitration on her own
  readiness gates; game mode (`_in_game`) suppresses competing
  urges for the span of play.
