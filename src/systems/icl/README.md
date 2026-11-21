# In-context learning

On DB and Poker, ICL keeps the current instance and a FIFO history of completed questions or hands. Set `--system.max-history-instances` to control the history window. Both tasks support `--system.react true`; plain ICL is the default.

ReAct requests a visible `thinking` field before the action in one model call per decision. The next decision receives the full earlier response and the environment’s feedback text. For DB the environment consumes `action` and `content`. Poker uses its existing structured action, which already includes `thinking`.

The Table 1 ReAct runs used a 120,000-token context limit, a 40,000-token output limit and medium reasoning effort. To use the recorded model and history windows with your configured provider, run

```bash
clbench run database_exploration --schedule default --system icl --system.react true \
  --system.model openai/Qwen/Qwen3.8-27B --system.provider-mode litellm_chat --system.max-history-instances 40
clbench run exploitable_poker --schedule three_opponents_60 --system icl --system.react true \
  --system.model openai/Qwen/Qwen3.8-27B --system.provider-mode litellm_chat --system.max-history-instances 30
```

Other benchmark tasks use the upstream message-history implementation.
