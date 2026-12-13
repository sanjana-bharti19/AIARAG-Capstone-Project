# MP4 · Tool-Using Agent — A Task Assistant That Acts
### Phase 3 mini-project · ~6–8 hours · graded generously (completion over correctness)

## The idea
You've built agents all through Phase 3. This mini-project distils the core into a small,
standalone portfolio piece: **an agent is a loop** — it *reasons*, *calls a tool*, *observes
the result*, and **decides the next step from what it just saw** — repeating until it can
answer. You'll build a single agent that plans and uses tools across multi-step tasks, shows
its **reasoning trace**, and **recovers gracefully when a tool fails**.

It runs **fully offline** — a provided mock plays the LLM and makes the *decisions*
step-by-step (a real dynamic decision, not a fixed script), so the project is deterministic
and easy to run and grade. Your job is the **tools** and the **agent loop**. An optional
stretch swaps the mock for a real LLM.

## What you build
Open **`AI-RAG_MP4_Notebook_Starter.ipynb`** and fill four `TODO`s:

1. **The four tools** — `calculate` (arithmetic; may raise on `10 / 0`), `search_docs`
   (keyword lookup), `lookup` (a fact table; **raises** on a missing key), and
   `convert_days_to_weeks`.
2. **The agent loop** *(the core)* — a ReAct loop: ask the mock for the next step; if it's a
   tool, **run it inside a `try/except`** (a failing tool becomes an `ERROR:` observation,
   not a crash), record it, and **feed the observation back** so the mock can decide the next
   step; stop on a final answer. Include a **`max_iter` guard**.
3. **A tool-success metric** — the task-completion rate (tasks completed / total), tool calls
   made, tool calls failed, and the **true tool-success rate** (successful calls / total calls).

Then **Restart & Run All** — five tasks should complete, the sequence *emerging* from the loop:
- *"…vacation days, and what percent of the year is that?"* (lookup → calculate)
- *"…total headcount across HR and IT?"* (lookup → lookup → calculate)
- *"How do I set up the VPN?"* (search_docs)
- *"How many weeks is my vacation allowance?"* (lookup → convert)
- *"What is 10 divided by 0?"* → the calculator **errors**, and your loop **recovers**.

## What to submit
1. Your **completed starter notebook**, run top to bottom (all cells green); the five tasks
   complete, and the divide-by-zero task is **caught and recovered** (not a crash).
2. **One task of your own** (uses ≥ 2 tools) — and, if you like, a **new tool** — shown working.
3. A **2–3 sentence reflection**: what does the loop do each step, and one way it could fail
   (and how your error handling helps).

*Stretch (optional):* go **live** — swap the mock for a real OpenAI call (function-calling).
The loop, tools, error handling, and metric don't change — only where the *decision* comes
from. (See the note at the end of the notebook.)

## How it's graded
Light and encouraging — see `AI-RAG_MP4_Rubric.md`. The goal is the **feel of building a
working agent that reasons step-by-step and doesn't fall over** — not a test.

*A reference solution (`AI-RAG_MP4_Notebook_Solution.ipynb`) is available to instructors.*
