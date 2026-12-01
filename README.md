# Basictalk

A native Windows desktop app that talks to AI models through their APIs, or to local models. It runs several chats at the same time.

> **Status:** planning. There is no application code yet.

## Planned features

- **Several providers:** Anthropic (Claude), OpenAI, Google Gemini, and local OpenAI-compatible servers (Ollama, LM Studio, llama-server).
- **Parallel chat:** tabs and split view. One chat does not block another chat.
- **Plain files:** a readable `.txt` file for each chat, with a raw `.jsonl` file beside it. CSV and JSON files hold other data. No database and no browser.
- **Cost control:** usage and cost tracking, effort settings, prompt caching, one upload for each document where the provider supports it, and Anthropic Message Batches.
- **Windows features:** drag files from File Explorer, paste screenshots with Ctrl+V, and get a tray notification when a batch ends.

## Security design

- The app keeps API keys only in `data/keys.dat`. Windows (DPAPI) encrypts them for your user account.
- The app does not write API keys to files or logs.
- Chats stay in local files. The app sends chat content only to the provider that you select for that chat.
- Cloud providers charge for API use. You supply your own API keys.

## Stack

Python 3.12, PySide6 (Qt 6), `anthropic`, `openai`, `google-genai`, `markdown-it-py`, `pygments` and PyInstaller.

Model names, prices and local server addresses are in a configuration file. A new model does not need a code change.

## Development order

1. Project setup, model configuration, storage and cost tracking.
2. The first live chat with Claude.
3. Sidebar, tabs and split view.
4. OpenAI, Gemini and local models.
5. Attachments, prompt caching and Message Batches.
6. A packaged Windows program.

There is no timeline.

## For contributors

[`CLAUDE.md`](CLAUDE.md) holds the project rules. The AI agent definitions are in [`.claude/agents/`](.claude/agents/).

Installation and user instructions will be added when the first version is ready.
