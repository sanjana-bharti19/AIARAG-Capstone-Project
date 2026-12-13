# MP4 Tool-Using Agent

A standalone, fully offline ReAct-style agent. The mock LLM chooses a tool or final answer one step at a time; the agent loop executes tools, handles failures as observations, and feeds those observations back into the next decision.

## Run

```bash
cd week18_graded_mini_project_sanjana
python3 scripts/mp4_tool_agent.py
```

Run offline checks:

```bash
python3 scripts/mp4_tool_agent.py selftest
```

## Project structure

- `config/settings.py` — provided documents, facts, paths, and iteration limit
- `scripts/mp4_tool_agent.py` — tools, mock LLM, agent loop, metrics, CLI, and reflection
- `AI-RAG_MP4_Brief.md` — assignment brief
- `AI-RAG_MP4_Notebook_Starter.ipynb` — notebook version

## Custom task

The script includes an additional multi-tool task: “How many vacation days do 3 employees receive in total?” It uses `lookup` and `calculate` and demonstrates the loop deciding each step from prior observations.
