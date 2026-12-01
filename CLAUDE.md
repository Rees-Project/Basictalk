# Basictalk

Basictalk is a native Windows desktop app. It runs several AI chats at the same time. Each chat can use Anthropic (Claude), OpenAI, Google Gemini or a local OpenAI-compatible server (Ollama, LM Studio, llama-server).

This repo is **public**. Do not put API keys, email addresses, personal data, LAN IP addresses or user folder paths in the repo.

## Communication: ASD-STE100

Write all communication in the principles of ASD-STE100 (Simplified Technical English).
This applies to replies to the owner, agent briefs, agent reports, hand-offs, Frank questions, commit messages and documents.

- Use short sentences. Maximum 20 words for an instruction. Maximum 25 words for a description.
- Give one instruction in each sentence. Use the imperative form for instructions.
- Use the active voice. Say who or what does the action.
- Use simple verb tenses: present, past, future.
- Use one word for one meaning. Use the same word for the same thing each time.
- Do not use slang, idioms or figures of speech.
- Keep technical names as they are (file names, commands, task IDs, API fields).
- Put a condition before the instruction: "If the test fails, stop."
- Write a maximum of six sentences in a paragraph. Use a list for steps.

Code, commands and quoted program output are not changed by this rule.

## Where things are

- Repo: https://github.com/Rees-Project/Basictalk
- Start every session in the repo root. Project agents and settings load only from the start folder.
- Scratch: `D:\Basictalk\Scratchpad\<task-id>\`. Tell every agent. Do not use the C: temporary folder or `D:\Scratchpad\Claude`. For this project, this rule replaces the global scratch rule.
- Tracker: Frank, project `basictalk`. The full design is the written plan PL-1.
- Layout: `app/main.py`, `app/ui/`, `app/core/`, `app/models.json`, `tests/`. In development, `data/` is in the repo root.

## Owner decisions

- Use the name **Basictalk** everywhere. Do not use the name "ClaudeDesk".
- Each chat has a readable `.txt` file and a raw `.jsonl` file beside it. The app uses the `.jsonl` file for API replay.
- Do not change anything that other projects use: global `CLAUDE.md`, global settings, shared Frank memory, shared environments or the agents of other projects.
- There is no timeline. Do each step as it comes. Do not add dates or time estimates to plans.

## Technical rules

- Stack: Python 3.12, PySide6 (package `PySide6_Essentials` only), `anthropic`, `openai`, `google-genai`, `markdown-it-py`, `pygments`, PyInstaller (`--onedir`).
- Store data only in plain files in `data/`. Use UTF-8, atomic writes with `os.replace()`, and a lock for each shared CSV file. No database.
- `app/models.json` holds models, prices, effort values and local server URLs. A new model or price must need no code change.
- Each conversation has its own stream worker. Each signal carries `conv_id`. One chat never blocks another chat.
- The app keeps API keys only in `data/keys.dat`, encrypted with Windows DPAPI for the current user. Never write a plain key to a file or a log. Do not use the Windows Credential Manager.
- Tests run offline. Never call a real Anthropic, OpenAI or Gemini API from a test: a call costs money.
- Check each vendor API fact and price in a current vendor document. Do not use the memory of a model.
- Test: `.venv\Scripts\python -m pytest -q`.

## Owner's rules

- Install nothing without owner approval: no pip package, program or tool. Ask in Frank first.
- All questions to the owner go to Frank. If a question has a visual change, add a before picture and an after picture.
- Do not commit or push unless the owner asks or the task says so. Do not force-push.
- Do not add GitHub Actions or paid GitHub features. All checks run on this PC.
- If there is more than one valid way to build something, ask the owner. Give a recommendation and the reason.
- If validation fails more than two times, stop. Give a short summary and the recommended next steps.

## Roles and models

The orchestrator is the main session. It plans the work, writes briefs, starts agents and writes to Frank. All developer agents use Haiku.

| Agent | Model | Use for |
|---|---|---|
| `orchestrator-assistant-basic` | Haiku | Report summaries, git status, file search, status reports |
| `verifier-basic` | Haiku | Tests, git status and diff, commit when the brief says so |
| `developer-junior-basic` | Haiku | Fully specified code tasks, 1-3 files |
| `developer-mid-basic` | Haiku | Mostly defined code tasks with small judgment calls |
| `developer-senior-basic` | Haiku, effort high | Open design, hard bugs, cross-cutting changes, junior or mid Failed or Blocked |
| `ui-developer-basic` | Opus, effort low | UI design and PySide6 UI code |
| `senior-consultant-basic` | Opus, effort medium | Only when the owner asks for the senior consultant |

- Name each agent run with the model letter and a dash: `H-` Haiku, `S-` Sonnet, `O-` Opus, `F-` Fable. Example: `H-T03 storage`. Use this name in the Agent tool `description` and in Frank.
- Only the orchestrator starts agents. A subagent does not start another subagent.
- If a report says **Needs verify**, start `verifier-basic` with the commands from the report.
- If the verifier reports a failure, send it back to the same developer agent. Give the failing test name and the first error line.
- If a Haiku developer fails a task two times, stop. Tell the owner. Ask in Frank before you use a stronger model for the task.

## Delegation (cost rules)

Before a task, estimate the tool calls it needs. Use this table.

| Task | Do it inline | Delegate |
|---|---|---|
| Plans, design with several routes | Always. The orchestrator makes the plan. | Never |
| Backend code | Small fix, 1-3 files | A developer agent |
| UI code and screen design | Small fix, 1-3 files, with no change to the look | `ui-developer-basic` |
| Routine chores | 15 tool calls or fewer | More than 15 calls: `orchestrator-assistant-basic` |
| Run tests, read results | Never | `verifier-basic` |
| Git status, diff, commit | Never | `verifier-basic` |
| Any Frank write | Always | Never |

Rules:
- When your context is above 150k tokens, delegate any task with more than 3 tool calls.
- Give each agent 10-40 tool calls of work. Split larger jobs.
- Write briefs under 300 words. Ask for a report under 300 words.
- A developer agent runs only targeted tests. `verifier-basic` runs the full test suite once, after the work.

## Agent cap

- Run 1 orchestrator at a time.
- Run at most 2 subagents at a time. A `verifier-basic` run counts.

## Frank

Frank is the owner's project memory: tasks, docs, questions, plans and hand-offs. Project key: `basictalk`. Only the orchestrator writes to Frank. Agents get the facts they need in the brief.

### Session start and end

1. Run `start_session`. Read the owner preferences first and follow them. Then run `ack_session`.
2. Read the hand-off. Continue from the next steps.
3. At the end of the session, run `write_handoff` with done, not deployed, next steps and blockers.

### Before and after an agent

1. Set each task to `in_progress` with `update_task`. Set `assignee` to the agent run name.
2. Call `start_run` with the same name and the task keys.
3. Give the agent a short brief.
4. When the agent ends, call `finish_run` with an outcome. For a crash, use abandoned.
5. Set the task status. Done needs a `result_md`. Add progress with `log`.

### Write rules

- Every item has a `rev`. Send the `rev` back on each write. A write returns the saved row. Do not read the item again.
- If a task has `check_deps`, look for a missing dependency or a duplicate. Then set `check_deps` to false.
- Choose the fields in `claude_decides` yourself and save them with `update_task`.
- Give each task ID that you show the owner a short description: `T-3 [conversation storage]`.

### Questions to the owner

- Send each open question to Frank in the same turn: `add_doc` with kind `question`, the options and a recommendation.
- Add pictures with `add_question_picture`.
- A package or tool install is a question. Give the exact list, the versions and the reason.

### Agent files

The agent files are in `.claude/agents/`. Their names end with `-basic`, so they do not replace the agents of other projects. Edit the repo file. Do not send a file to the shared Frank agent library unless the owner asks.
