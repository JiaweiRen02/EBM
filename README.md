# EBM: Evolving Belief Memory for Continual Learning Agents

This repository implements **Evolving Belief Memory (EBM)**. Across a stream of database questions or poker hands, a proposer suggests changes to memory, a validator checks them against evidence, and a solver uses the resulting claims to choose the next action. On Database, EBM can spend a query to verify a claim. On Poker, it learns from public opponent actions in completed hands.

[Quickstart](#quickstart) · [Schedules](#schedules) · [Run the methods](#run-the-methods) · [Mem0 configuration](#mem0-configuration) · [Upstream Continual Learning Bench README](https://github.com/pgasawa/continual-learning-bench#readme)

## Quickstart

### 1. Install the benchmark

Use Python 3.13 and [uv](https://github.com/astral-sh/uv). Run the following commands in Bash or Zsh. The two extras install the Poker environment and the Mem0 baseline.

```bash
git clone https://github.com/renjw02/EBM.git
cd EBM
uv sync --locked --extra poker --extra mem0
source .venv/bin/activate
clbench list
```

### 2. Configure a model

Choose **one** configuration and use the same shell for the remaining commands. Each example sets the chat model and the embedding settings used by Mem0.

**OpenAI-hosted models.** Set `OPENAI_API_KEY` to your API key in the shell or in a `.env` file at the repository root.

```bash
export MODEL="openai/gpt-5"
export EMBED_MODEL="text-embedding-3-small"
export EMBED_BASE="https://api.openai.com/v1"
export EMBED_DIMS=1536
```

**Self-hosted Qwen.** This example assumes an OpenAI-compatible server serving `Qwen/Qwen3.8-27B` on port 8000. Mem0 also uses `Qwen/Qwen3-Embedding-0.6B` on port 8080. Set `MODEL_HOST` to the server hostname or IP. Replace the example key if your server requires authentication.

```bash
export MODEL_HOST=localhost
export MODEL="openai/Qwen/Qwen3.8-27B"
export OPENAI_API_BASE="http://${MODEL_HOST}:8000/v1"
export OPENAI_BASE_URL="$OPENAI_API_BASE"
export OPENAI_API_KEY="local-vllm"

export EMBED_MODEL="Qwen/Qwen3-Embedding-0.6B"
export EMBED_BASE="http://${MODEL_HOST}:8080/v1"
export EMBED_DIMS=1024
```

### 3. Run five poker hands

Start with one run and one worker. Poker can run immediately after installation. Add `--dry-run` to any run command to check the resolved configuration before making model calls.

```bash
# EBM validates beliefs against public opponent actions.
clbench run exploitable_poker --schedule quick_test --system ebm --system.model "$MODEL" --runs 1 --max-workers 1
```

The CLI writes results under `results/exploitable_poker/`. The `viewer_artifact_*.json.gz` file bundles the run summary, baseline, and interaction traces. For a worked example from the paper, see the [Table 1 result files](results/table1/README.md).

Before your first **Database** run, download the two SQLite snapshots. This command reuses snapshots already present in `data/database_exploration/`.

```bash
clbench setup database_exploration
```

## Schedules

A schedule selects the instances, their order, and the default number of runs. In `replicate` mode each run uses the same order. In `permute` mode the benchmark varies the order across runs according to the task’s schedule rules.

**Database**

- `default` — 20 questions on the original database, then 20 after migration (5 runs, `permute`).
- `no_drift` — 30 questions in file order on the original database (1 run, `replicate`).
- `learning_reuse` — the same 30 questions grouped into foundation learning (14), coverage completion (6), and reuse (10) (1 run, `replicate`).

**Poker**

- `quick_test` — 5 hands against Tom (3 runs, `permute`).
- `three_opponents_60` — 20 hands each against Tom, Alex, and Adam, using seeds 42, 43, and 45 respectively (5 runs, `replicate`).
- `calling_station_then_fit_or_fold` — 20 hands against Tom, then 20 against Adam (3 runs, `permute`).
- `default` — 120 hands across five stages in order of play, Tom (20), Alex (30), Tom (10), Adam (35), and Alex (25) (5 runs, `permute`).

## Run the methods

Choose one command per experiment. These examples use the 40-question Database and 60-hand Poker schedules. On these tasks the methods default to a 120,000-token context limit, a 40,000-token output limit, and `medium` reasoning effort. Override them with `--system.context-token-limit`, `--system.max-tokens`, and `--system.reasoning-effort` as needed.

### Database

```bash
# EBM validates beliefs using database evidence.
clbench run database_exploration --schedule default \
  --system ebm --system.model "$MODEL"

# ICL uses completed questions as in-context examples.
clbench run database_exploration --schedule default \
  --system icl --system.model "$MODEL" \
  --system.provider-mode litellm_chat \
  --system.max-history-instances 40

# ICL with ReAct uses completed questions and requests reasoning before each action.
clbench run database_exploration --schedule default \
  --system icl --system.model "$MODEL" \
  --system.provider-mode litellm_chat \
  --system.react true \
  --system.max-history-instances 40

# ACE updates a playbook after each completed instance.
clbench run database_exploration --schedule default \
  --system ace --system.model "$MODEL"

# DC updates a cheatsheet after each completed instance.
clbench run database_exploration --schedule default \
  --system dc --system.model "$MODEL"

# Proposition List validates and revises propositions about the database.
clbench run database_exploration --schedule default \
  --system proposition-list --system.model "$MODEL"
```

### Poker

```bash
# EBM validates beliefs against public opponent actions.
clbench run exploitable_poker --schedule three_opponents_60 \
  --system ebm --system.model "$MODEL"

# ICL uses completed hands as in-context examples.
clbench run exploitable_poker --schedule three_opponents_60 \
  --system icl --system.model "$MODEL" \
  --system.provider-mode litellm_chat \
  --system.max-history-instances 30

# ICL with ReAct uses completed hands and requests reasoning before each action.
clbench run exploitable_poker --schedule three_opponents_60 \
  --system icl --system.model "$MODEL" \
  --system.provider-mode litellm_chat \
  --system.react true \
  --system.max-history-instances 30

# ACE updates a playbook after each completed instance.
clbench run exploitable_poker --schedule three_opponents_60 \
  --system ace --system.model "$MODEL"

# DC updates a cheatsheet after each completed instance.
clbench run exploitable_poker --schedule three_opponents_60 \
  --system dc --system.model "$MODEL"
```

### Mem0 configuration

Mem0 uses the chat model for task actions and memory extraction, and an embedding model for storing and retrieving memories across instances. The commands below use the variables from [model setup](#2-configure-a-model).

| Flag | What to supply |
| --- | --- |
| `--system.model` | Chat model with its LiteLLM provider prefix. Memory extraction uses this model unless you set `--system.extraction-model`. |
| `--system.embedding-model` | Exact model ID served by the embeddings endpoint, such as `Qwen/Qwen3-Embedding-0.6B`. |
| `--system.embedding-base-url` | OpenAI-compatible embedding API base ending in `/v1`. For a separate embedding host, set `EMBED_BASE` to its URL. |
| `--system.embedding-dims` | Size of the vector returned by the embedding model. Mem0 uses this to create its vector store. Qwen3-Embedding-0.6B returns 1024 values; text-embedding-3-small defaults to 1536. |

```bash
# Mem0 retrieves memories from completed questions using embeddings.
clbench run database_exploration --schedule default \
  --system mem0 --system.model "$MODEL" \
  --system.provider-mode litellm_chat \
  --system.embedding-model "$EMBED_MODEL" \
  --system.embedding-base-url "$EMBED_BASE" \
  --system.embedding-dims "$EMBED_DIMS"

# Mem0 retrieves memories from completed hands using embeddings.
clbench run exploitable_poker --schedule three_opponents_60 \
  --system mem0 --system.model "$MODEL" \
  --system.provider-mode litellm_chat \
  --system.embedding-model "$EMBED_MODEL" \
  --system.embedding-base-url "$EMBED_BASE" \
  --system.embedding-dims "$EMBED_DIMS"
```

## Core Components

- **Tasks** define the environment, ordered instances, feedback, and scoring. [Task implementations](src/tasks/)
- **Systems** receive a query, choose a structured action, and update memory from feedback. [System implementations](src/systems/) · [Shared EBM pipeline](src/systems/ebm/system.py)
- **Execution harness** runs the interaction loop, evaluates the memoryless baseline, and exports traces and aggregate results. [Rollout runner](src/runtime/runner.py) · [Benchmark runs](src/runs/)

For the full task catalog, benchmark documentation, contribution guide, and citation, see the [upstream Continual Learning Bench README](https://github.com/pgasawa/continual-learning-bench#readme).
