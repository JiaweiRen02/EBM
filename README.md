# EBM

EBM is a memory method for continual learning. This repository builds on [Continual Learning Bench](https://github.com/pgasawa/continual-learning-bench) and includes the benchmark harness at the repository root.

[Quickstart](#quickstart) · [Tasks](src/tasks/) · [Systems](src/systems/) · [Table 1 results](results/table1/README.md) · [Original benchmark README](agent_docs/continual-learning-bench.md)

## Running the memory systems

| System | Database exploration | Exploitable Poker | Other benchmark tasks |
| --- | --- | --- | --- |
| `ebm` | Claims validated against SQL evidence | Opponent claims validated against completed hands | Unsupported |
| `icl` | Complete-question FIFO | Complete-hand FIFO | Upstream ICL |
| `ace` | Cross-question playbook | Cross-hand playbook | Upstream ACE |
| `mem0` | Cross-question memory store | Cross-hand memory store | Upstream Mem0 |
| `dc` | Cheatsheet updated after each question | Cheatsheet updated after each hand | Unsupported |
| `proposition-list` | Propose, immediately verify and edit propositions | Unsupported | Unsupported |

From the repository root, install the task dependencies, activate the environment and prepare the database. Add `--extra mem0` to the sync command when using Mem0. Set the credentials for your chosen model provider before running a benchmark.

```bash
uv sync --locked --extra poker
source .venv/bin/activate
clbench setup database_exploration
clbench list
clbench inspect system ebm --task database_exploration
clbench inspect system ebm --task exploitable_poker
clbench run database_exploration --schedule default --system ebm --system.model openai/gpt-5
clbench run exploitable_poker --schedule three_opponents_60 --system ebm --system.model openai/gpt-5
```

On DB and Poker, the public methods default to `--system.context-token-limit 120000`, `--system.max-tokens 40000` and `--system.reasoning-effort medium`. ICL enables ReAct with `--system.react true` (default `false`). The Table 1 ReAct runs used `litellm_chat` and retained 40 complete questions on DB or 30 complete hands on Poker. [ICL commands and history format](src/systems/icl/README.md)

Append `--dry-run` to inspect the resolved configuration. For DB, `default` runs 20 questions before migration and 20 after. The `no_drift` and `learning_reuse` schedules each run the original 30 questions in a different order on the same database. [DB schedule details](src/tasks/database_exploration/README.md#variants-and-schedules)

The Poker schedule `three_opponents_60` runs 20 hands each against Tom, Alex and Adam, using seeds 42, 43 and 45. It defaults to five fixed-order replicates. Stacks reset each hand and the system retains its memory across opponents. The original 120-hand `default` and short `quick_test` schedules are also available. Every system receives the final public opponent actions in the task's feedback text.

[EBMSystem](src/systems/ebm/system.py) runs a single proposer, validator and solver pipeline. The [database adapter](src/systems/ebm/database.py) can spend a query to verify a hypothesis and receives the task's schema-change notifications. The [Poker adapter](src/systems/ebm/poker.py) gathers evidence from completed hands and updates memory before the next hand's first decision. On DB, a drift notification marks supported claims and hypotheses `STALE` by default when the validator is enabled. Pass `--system.enable-stale false` to disable this transition. Both tasks default to a history window of 20 complete instances. Use `--system.temperature` to set the sampling temperature for all three roles on either task. The Poker validator defaults to checking only the cited evidence. Set `--system.validator-cited-evidence-only false` to include other observations of the same opponent. Each proposer receives citable evidence. The proposer and solver see factual trajectories, while the run artifacts retain proposals, evidence and validation decisions for inspection.

## Continual Learning Bench

<p align="center">
  <img src="assets/logo.png" alt="Continual Learning Bench" width="200"/>
</p>

[![Discord](https://img.shields.io/badge/Discord-join-5865F2?logo=discord&logoColor=white)](https://discord.gg/7bxjNdfbfH) [![Website](https://img.shields.io/badge/Website-continual--learning--bench.com-2ea44f?logo=googlechrome&logoColor=white)](https://continual-learning-bench.com/) [![Docs](https://img.shields.io/badge/Docs-continual--learning--bench.com%2Fdocs-blue?logo=readthedocs&logoColor=white)](https://continual-learning-bench.com/docs/) [![Paper](https://img.shields.io/badge/Paper-arXiv-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/pdf/2606.05661)

**Continual Learning Bench** measures how well AI agents learn from past environment interactions, the defining challenge for agents that operate over extended horizons and are expected to improve online.

## Quickstart

Continual Learning Bench requires Python 3.13 or later, [uv](https://github.com/astral-sh/uv), and a local Docker installation for tasks and systems that run containerized workspaces.

```bash
git clone https://github.com/renjw02/EBM.git && cd EBM
uv sync --all-extras && source .venv/bin/activate
pre-commit install
clbench setup --all
```

Add any model provider keys you need to a `.env` file in the project root, then verify the CLI and run a small benchmark:

```bash
clbench list
clbench run exploitable_poker --schedule quick_test --system icl
```

The [Quickstart Guide](https://continual-learning-bench.com/docs/quickstart/) walks through the same flow in more detail, including how to inspect tasks, systems, schedules, and run outputs.

## Further Documentation

- [Installation](https://continual-learning-bench.com/docs/installation/) — Full setup notes and prerequisites
- [Task Gallery](https://continual-learning-bench.com/tasks.html) — Browse all available tasks
- [Leaderboard](https://continual-learning-bench.com/leaderboard.html) — See how models compare
- [Viewers](https://continual-learning-bench.com/docs/viewers/) — Viewing and comparing results
- [Docs](https://continual-learning-bench.com/docs) — Concepts, metrics, contribution guides, and more

## Core Components

### Dataset of Tasks

Each task spans multiple episodes in a shared environment, so agents that remember feedback and adapt should outperform those that solve each instance from scratch. Tasks include:

- a set of constructed task instances with a learnable structure,
- an evaluation script and reward metric measuring improvement over episodes,
- schedules and variants for repeatable comparisons across systems.

Tasks live in `src/tasks/`. See the [Task Gallery](https://continual-learning-bench.com/tasks.html) for an overview that's easy to browse.

### Systems

Systems are the agents evaluated by the benchmark. Built-in baselines and model-backed systems live in `src/systems/`, and custom systems can be added to test new memory, retrieval, prompting, or tool-use strategies.

### Execution Harness

The harness connects systems to task environments, manages multi-episode rollouts, records traces, and writes viewer artifacts for analysis. After installing, explore available options with:

```bash
clbench run --help
clbench run-all --help
```

## Contributing to Continual Learning Bench

- [Roadmap](https://continual-learning-bench.com/docs/roadmap/) — See what we're working on and where you can help
- [Contributing a New Task](https://continual-learning-bench.com/docs/contributing-tasks/) — Add a benchmark environment
- [Contributing a New System](https://continual-learning-bench.com/docs/contributing-systems/) — Add an evaluated agent

Contributions are welcome, especially new tasks that stress-test long-horizon learning. Reach out on [Discord](https://discord.gg/7bxjNdfbfH) to discuss ideas before diving in.

## Citing Continual Learning Bench

Read the [paper on arXiv](https://arxiv.org/pdf/2606.05661). If you found Continual Learning Bench useful, please cite us as:

```bibtex
@misc{asawa2026continuallearningbenchevaluating,
      title={Continual Learning Bench: Evaluating Frontier AI Systems in Real-World Stateful Environments},
      author={Parth Asawa and Christopher M. Glaze and Gabriel Orlanski and Ramya Ramakrishnan and Benji Xu and Asim Biswal and Vincent Sunn Chen and Frederic Sala and Matei Zaharia and Joseph E. Gonzalez},
      year={2026},
      eprint={2606.05661},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2606.05661},
}
```
