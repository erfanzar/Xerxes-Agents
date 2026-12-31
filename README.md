<div align="center">

<img src="https://raw.githubusercontent.com/erfanzar/Xerxes-Agents/main/assets/logo-128.png" width="96" alt="Xerxes logo" />

# Xerxes

### One open-source workspace for every coding agent, on every machine

[![npm](https://img.shields.io/npm/v/%40xsimurgh%2Fxerxes-agents?logo=npm&color=cb3837)](https://www.npmjs.com/package/@xsimurgh/xerxes-agents)
[![npm downloads](https://img.shields.io/npm/dm/%40xsimurgh%2Fxerxes-agents)](https://www.npmjs.com/package/@xsimurgh/xerxes-agents)
[![Bun CI](https://github.com/erfanzar/Xerxes-Agents/actions/workflows/bun-ci.yml/badge.svg)](https://github.com/erfanzar/Xerxes-Agents/actions/workflows/bun-ci.yml)
[![Bun 1.3.12+](https://img.shields.io/badge/Bun-1.3.12%2B-f9f1e1?logo=bun&logoColor=111)](https://bun.sh/)
[![TypeScript](https://img.shields.io/badge/TypeScript-strict-3178c6?logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

**Run Claude Code, Codex, Antigravity and Xerxes' own multi-agent swarms side by side, on your laptop or a remote SSH host, and follow the same live tasks from the desktop app, the terminal, VS Code or your phone.**

[Install](#quick-start) · [Why Xerxes](#why-xerxes) · [Platforms](#platform-support) · [Capabilities](#capabilities) · [External ACP](#external-acp-runtimes) · [Immortals Swarms](#immortals-multi-agent-swarms) · [Docs](#documentation)

</div>

<!--
  Demo slot. Record a 30–60 s clip (for example: start a Claude Code task on an SSH host
  from your phone, then watch the swarm board update in Desktop), save it as
  assets/screenshots/xerxes-demo.gif, and uncomment the block below.

<p align="center">
  <img src="assets/screenshots/xerxes-demo.gif" width="900" alt="Xerxes running Claude Code and an Immortals swarm across a laptop and an SSH host" />
</p>
-->

## Why Xerxes

- **Every agent in one app.** Bind any thread to Claude Code, OpenAI Codex, Google Antigravity, a custom ACP agent or Xerxes' native agent, and switch runtimes mid-thread. History, file previews, diffs and approvals stay in one place.
- **Every machine, every screen.** One daemon per machine owns the work. Desktop, terminal, VS Code and a paired phone show the same live tasks, including tasks on remote SSH hosts such as a GPU or TPU box, and work keeps running across reconnects.
- **Multi-agent swarms built in.** Immortals swarms put a coordinator, workers and verifiers on a shared message board. Each worker can get its own git worktree or clone, and every surface shows the live board and graph.
- **Open source and self-hosted.** Apache-2.0. Use your own API keys or subscriptions, or local models on any OpenAI-compatible server, such as Ollama, LM Studio, vLLM or eSurge. Commands run in a macOS Seatbelt or Linux bubblewrap sandbox, and credentials stay out of the repository.

## Platform support

| Surface | macOS | Linux | Windows |
| --- | --- | --- | --- |
| Desktop app | Apple silicon (`.dmg`) | Not yet | Not yet |
| Terminal (CLI and OpenTUI) | Yes | Yes | Experimental |
| VS Code extension | arm64, x64 | arm64, x64 | x64 |

Phones and tablets pair through Xerxes Hub (`xerxes hub`) and run in the device's browser.

---

## Quick start

One-line install for macOS and Linux (needs `git` and `curl`; installs [Bun](https://bun.sh/) if it's missing). When it finishes, open a new terminal and run `xerxes`:

```bash
curl -fsSL https://raw.githubusercontent.com/erfanzar/Xerxes-Agents/main/scripts/install.sh | sh
```

### Desktop app (macOS)

Download `Xerxes-Agents-<version>-macOS-arm64.dmg` from [GitHub Releases](https://github.com/erfanzar/Xerxes-Agents/releases/latest) and drag **Xerxes Agents.app** into `/Applications`. The app bundles its own Bun runtime, auto-manages the local daemon, and connects to remote SSH workspaces with local rendering.

### CLI & Terminal (OpenTUI)

Requires [Bun 1.3.12 or newer](https://bun.sh/). Install [`@xsimurgh/xerxes-agents`](https://www.npmjs.com/package/@xsimurgh/xerxes-agents) globally:

```bash
bun add --global @xsimurgh/xerxes-agents
# or
npm install --global @xsimurgh/xerxes-agents

xerxes
```

Or run without a global install:

```bash
bunx @xsimurgh/xerxes-agents
# or
npx --yes @xsimurgh/xerxes-agents
```

> **Package-name note:** install `@xsimurgh/xerxes-agents`, not `xerxes`. The unscoped npm package named `xerxes` is unrelated to this project.

The package exposes three binaries: `xerxes` (interactive TUI & CLI), `xerxes-acp` (Agent Client Protocol server), and `xerxes-agents` (alias).

### Install from `main`

```bash
# macOS / Linux
curl -fsSL https://raw.githubusercontent.com/erfanzar/Xerxes-Agents/main/scripts/install.sh | sh
```

Re-running the same command fast-forwards and rebuilds a managed checkout under `${XERXES_INSTALL_DIRECTORY:-$HOME/.xerxes-bun}` and writes launchers to `${XERXES_BIN_DIRECTORY:-$HOME/.local/bin}` without killing active sessions.

```powershell
# Windows (PowerShell — writes xerxes.cmd and xerxes-acp.cmd under %LOCALAPPDATA%\Xerxes\bin)
git clone https://github.com/erfanzar/Xerxes-Agents.git
cd Xerxes-Agents
./scripts/install.ps1
```

Or run directly from source:

```bash
git clone https://github.com/erfanzar/Xerxes-Agents.git
cd Xerxes-Agents
bun install --frozen-lockfile
bun run build
bun run xerxes
```

### VS Code extension

Install the platform-specific `.vsix` (`darwin-arm64`, `darwin-x64`, `linux-arm64`, `linux-x64`, or `win32-x64`) from [GitHub Releases](https://github.com/erfanzar/Xerxes-Agents/releases/latest) via **Extensions → … → Install from VSIX…** (or from the VS Code Marketplace). It bundles Bun, shares sessions and providers with Desktop and CLI, opens diffs/files directly in VS Code, and supports **Send Selection to Xerxes** (`⌘⌥X` / `Ctrl+Alt+X`).

---

## Capabilities

| Area | Highlights |
| --- | --- |
| **Desktop Workspace** | Vibes & Neo visual styles, themed palettes & backdrops, Machine + Project grouped Sidebar V2 with inbox triage (pin/snooze/settle), 3-pane Provider/Model/Thinking/Permissions picker, Side Question (`/btw`), immediate **Steer now** (`⌘⏎`) & queued follow-ups, Files/Diff/Git/Terminal/Artifacts/Outputs tabs, and an embedded Browser with SSH port forwarding |
| **External ACP Runtimes** | Switch any thread live between **Xerxes Native**, **Google Antigravity (`agy acp`)**, **Claude Code**, **OpenAI Codex**, or custom ACP commands with per-runtime model/thinking/mode controls, `ask_question` elicitation, Turbo auto-approve, and SSH ADC/API-key transfer |
| **Immortals Swarms** | Native multi-agent swarms with a shared `#main` / custom channel message board, coordinator/worker/verifier/narrator/monitor roles, isolated git worktrees (`share` / `branch`), interactive Swarm Board & Graph, and synced Desktop/TUI/VS Code/Mobile surfaces |
| **Native Terminal (OpenTUI)** | React 19 + OpenTUI renderer with streaming Markdown, thinking, compact tool trails, live Agents rail, Background Agent View (`Left` / `/background`), and live Terminals inspector (`F8` / `/terminals`) |
| **Hub, Mobile & Channels** | Pair phones and tablets via Xerxes Hub (`xerxes hub`), run **XERXES Supervisor** across workspaces, connect **Slack** with one-click Sign in with Slack, and bridge **Telegram** or **Discord** gateways |
| **SWE Tools & Generative UI** | Native `apply_patch`, `outline`, `test_discovery`, LSP symbol/diagnostic integration, working-set compaction, and sandboxed inline HTML & 3D widgets (`Xerxes3D`) |
| **Security & Sandboxing** | Default `auto` policy with locked pre-existing inputs, macOS Seatbelt and Linux bubblewrap command sandboxes, prompt-injection scanning, explicit host ports, and zero credentials in source control |
| **Persistent State & Cron** | Durable SQLite/FTS sessions with `/resume`, `/branch`, `/compact`, `/snapshot`, `/rollback`, tiered memory, and daemon-owned scheduled jobs (`/cron`) |

---

## External ACP runtimes

Click the runtime trigger in the Desktop composer (or run `/acp` in the TUI) to bind a session to an external agent runtime while keeping Xerxes's UI, session history, approvals, file previews, and remote SSH transport:

- **Google Antigravity (`agy acp`)**:
  - Defaults to **Turbo** mode (host auto-approval) with live model, thinking-level, boolean/grouped config option, and mode switching, plus mid-turn live steering and out-of-turn permission/elicitation handling.
  - Strictly isolated thin-client ACP v1 transport: forwards only locally typed human messages verbatim to `agy acp` (no injected `XERXES.md` / `.xerxes/*` context, no Xerxes-composed turns or hidden git/retry/shell follow-up prompts, raw `@file` resources, and no Hub/schedule automation driving Antigravity).
  - Full ACP protocol support: form & URL elicitations (`elicitation/complete`), granular per-option permission prompts, multi-file diffs & rich tool content blocks (`image`, `resource`, `resource_link`, `terminal`), live `tool_update` streaming, `usage_update` cost tracking, `authenticate` / `authMethods`, `session/list` & `session/fork`, and MCP server / `--add-dir` pass-through.
  - Read-only projection of Antigravity swarms, artifacts, subagents, background `run_command` jobs, `schedule` timers, and `task-*.log` files into **Activity** and **Background**.
  - Transfers user-owned Google Cloud ADC or Gemini API keys to remote SSH hosts over stdin without ever reading or exporting Antigravity's own Google sign-in.
- **Claude Code** (`claude` stream-json) & **OpenAI Codex** (`codex` ACP) & **Custom ACP**:
  - Strict runtime isolation keeps each runtime's own slash commands, skills, and capabilities clean without cross-leaking native Xerxes commands.

---

## Immortals multi-agent swarms

Run coordinated teams of agents directly inside any workspace (see [docs/swarm.md](docs/swarm.md)):

- **Roles**: coordinator, authors/workers, verifiers, narrator, and stall monitor.
- **Shared Message Board**: real-time `@mention` wakeups, channels, status snapshots, and live worker inspection.
- **Worktree Isolation**: workers can share the workspace (`inherit`), get a shared-repo worktree (`share`), or run in an isolated clone (`branch`).
- **Interactive Surfaces**: inspect the live **Swarm Board** and **Swarm Graph** in Desktop, TUI, VS Code, and Mobile.

---

## Run it

```bash
# Interactive OpenTUI session
xerxes

# One-shot request
xerxes "explain this repository"

# Resume a persistent session
xerxes --resume <session-id>

# Pipe stdin for one-shot execution
printf 'summarize the current project' | xerxes

# Project-scoped JSON-RPC daemon
xerxes daemon --project-dir .

# Agent Client Protocol server over stdio
xerxes acp --project-dir .

# Subscription quota windows (Claude, Codex, Kimi Code, Z.ai)
xerxes usage [provider]

# Export a session transcript
xerxes export [session]

# Run a skill directly without opening the TUI
xerxes skill <skill> [arguments]

# Check installation, Bun, providers, and external runtimes
xerxes doctor
```

### Everyday slash commands

```text
/help                 show commands, plugins, and shortcuts
/provider             create or switch provider profiles
/model                choose a model and reasoning effort
/acp                  connect, configure, or disconnect external ACP runtimes
/btw <question>       ephemeral read-only side question without polluting chat
/swarm                open or control Immortals multi-agent swarms
/goal                 set or manage an iterative objective loop
/plan [msg|off]       enter plan mode or steer planning
/new                  start a fresh session
/resume <id|name>     resume saved work
/background [prompt]  detach into Agent View while the turn keeps running
/agents               inspect active sub-agents and presets
/terminals            inspect live background and interactive shells (F8)
/skills               inspect discovered skills (/skill <name> to invoke)
/permissions          select auto, accept-all (/yolo), manual, or plan
/delegate             set delegation eagerness: off, auto (default), or eager
/cron                 manage scheduled jobs
/status               show runtime, context, and session status
```

In the Desktop composer while a turn is running, press **`Enter`** to queue a follow-up or **`⌘⏎` / `Ctrl+⏎`** (or click **Steer now** on the composer or any queued item) to interrupt the current step and steer immediately.

---

## Configure a provider

Run `/provider` in the TUI or open **Settings → Providers** in Desktop to configure API keys, subscription OAuth/ADC accounts, or local OpenAI-compatible servers (Ollama, LM Studio, vLLM, eSurge, etc.). Environment variables also work out of the box:

```bash
export ANTHROPIC_API_KEY='…'
# or OPENAI_API_KEY, GEMINI_API_KEY, OPENROUTER_API_KEY, XAI_API_KEY, ...
xerxes
```

`XERXES_HOME` controls where Xerxes stores profiles, credentials, sessions, daemon sockets, and memory (defaults to `~/.xerxes`). Credentials always stay outside the repository. See [docs/configuration-guide.md](docs/configuration-guide.md).

---

## Workspace customizations & extensions

- **Instructions**: `XERXES.md`, `XERXES.local.md`, `AGENTS.md`, and `.xerxes/*.md` notes.
- **Skills**: `SKILL.md` bundles discovered from `.xerxes/skills/`, `.agents/skills/`, `~/.xerxes/skills/`, `~/.agents/skills/`, `~/.claude/skills/`, and bundled skills. The desktop app lists 100 popular ones to install.
- **Agents & Commands**: specialist agent definitions in `.xerxes/agents/` & `.agents/`, and custom slash command templates in `.xerxes/commands/` (with `$ARGUMENTS` expansion).
- **MCP & Plugins**: manage MCP servers (`/reload-mcp`) and workspace plugins (`/plugins`) directly from Desktop or TUI.
- **Channels**: connect Slack from Desktop (**Settings → Hub & Slack**), or launch Telegram directly with `xerxes telegram --token "$TELEGRAM_BOT_TOKEN"`.

---

## Architecture

```text
Desktop (Electron) · Terminal (OpenTUI) · VS Code · Mobile / Hub
                             │
                             │ v35 NDJSON JSON-RPC (local socket / SSH / Hub tunnel)
                             ▼
                        Bun Daemon
     ├── Native Provider Routing (streaming, retries, caching, budgets)
     ├── External ACP Bridges (Antigravity agy acp, Claude Code, Codex, custom)
     ├── Immortals Swarm Host & Sub-agent Orchestrator
     ├── Tool Registry, SWE Tools, LSP, Permissions & OS Sandbox (Seatbelt / bwrap)
     ├── Durable SQLite/FTS Sessions, Replay, Compaction, Snapshots & Tiered Memory
     └── Skills, MCP, Plugins, Channels (Slack/Telegram/Discord) & Cron Scheduler
```

Every surface consumes the same serializable daemon event vocabulary; the daemon guarantees a terminal event for every turn and keeps work running cleanly across reconnects and remote SSH hops.

---

## Development

```bash
bun install --frozen-lockfile

# Full repository verification gate (repo checks, all 6 TS projects, runtime/TUI/mobile tests, builds)
bun run verify

# Targeted checks & builds
bun run check                       # assertBunOnly + all 6 TypeScript projects
bun run test:runtime                # Bun runtime & desktop unit/integration tests
bun run test:ui                     # OpenTUI tests
bun run --cwd xerxes test:mobile    # Mobile web tests
bun run build                       # runtime + TUI + mobile bundles
bun run --cwd xerxes build:desktop  # macOS Xerxes Agents.app
bun run --cwd xerxes build:installer # macOS .dmg installer
bun run --cwd xerxes build:vscode   # VS Code .vsix extension
bun run docs:build                  # Native Bun docs output
git diff --check
```

### Release validation

```bash
bun run verify
RELEASE_ROOT="$(mktemp -d)"
PACKAGE_DIR="$RELEASE_ROOT/package"
ARCHIVE="$RELEASE_ROOT/xerxes-agents-$(bun -p 'require("./package.json").version').tgz"
bun run release:prepare -- --output "$PACKAGE_DIR"
(cd "$PACKAGE_DIR" && bun pm pack --filename "$ARCHIVE" --ignore-scripts)
bun run release:check -- --package "$PACKAGE_DIR" --archive "$ARCHIVE"
bun run release:smoke -- "$ARCHIVE"
```

---

## Documentation

- [Desktop workspace](docs/desktop-workspace.md)
- [Immortals swarms](docs/swarm.md)
- [Hub protocol & remote access](docs/hub-protocol.md)
- [XERXES Supervisor & Slack](docs/supervisor-slack.md)
- [Configuration guide](docs/configuration-guide.md)
- [Deployment guide](docs/deployment-guide.md)
- [System architecture](docs/system-architecture.md)
- [Testing guide](docs/testing-guide.md)
- [Changelog](docs/changelog.md)
- [Contributing](docs/contributing.md) & [AGENTS.md](AGENTS.md)

## Acknowledgements

Xerxes' OpenTUI presentation was informed by [superagent-ai/grok-cli](https://github.com/superagent-ai/grok-cli) (MIT License).

## Trademark & Non-Affiliation Notice

Xerxes-Agents is an independent, unofficial open-source project and is not affiliated with, endorsed by, or sponsored by Google (Google Antigravity, Gemini), Anthropic (Claude, Claude Code), OpenAI (Codex), or xAI (Grok). All product names, trademarks, and brands are the property of their respective owners and are referenced solely for compatibility and identification.

## License

Licensed under the [Apache License 2.0](LICENSE).

Created by [Erfan Zare Chavoshi](https://github.com/erfanzar).
