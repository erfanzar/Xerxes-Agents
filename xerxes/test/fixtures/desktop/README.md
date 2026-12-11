# Native desktop layout verification

From the repository root, run:

```sh
bun xerxes/scripts/previewDesktop.ts
```

This opens the production React shell in an isolated Electron window with a deterministic bridge and a temporary user profile. It does not attach to project daemons, read credentials, or mutate saved sessions. The launcher prints the fixture PID and artifact directory. Quit this window normally when finished.

The application menu selects Welcome, Populated, Streaming, Reconnecting, Error, and Onboarding states, and Narrow (720×700), Normal (1200×820), or Wide (1600×1000) sizes. Cmd+Alt+1 through Cmd+Alt+6 also select the six scenarios. Use the native zoom action for a maximized window.

The populated state includes forty sessions, eight agents, a long goal, sixty models, 167 skills, deep file paths, and a 200-line diff. Exercise the real shell controls: paste and send a multiline draft; expand the goal and agent rows; filter/select models and skills; select/attach a file; open Changes; resize the dividers with keyboard arrows; switch sessions and workspaces. Scenario changes preserve the mounted shell's layout preferences.

For a repeatable smoke pass through the dispatch workflows (conversation, home, model picker, Settings, error recovery, workspace pages, context rail, and Inbox):

```sh
env -u ELECTRON_RUN_AS_NODE bun xerxes/scripts/previewDesktop.ts --verify-dispatch
env -u ELECTRON_RUN_AS_NODE bun xerxes/scripts/previewDesktop.ts --verify-dispatch --style=neo
```

The headless Electron check writes screenshots and `dispatch-result.json` with the measured viewport and surface bounds. The check covers specific interactions and viewport widths, not every screen or integration. The bridge only supplies fixture responses; it does not exercise live providers, SSH, credentials, the scheduler, or filesystem integrations.

For geometry at all six supported zoom levels, prefix either command with `XERXES_QA_SCALE=1`. This runs a separate matrix for Settings, the command palette and the model picker at 720×700 and 1200×820. It records bounds and hit-test results, not screenshots, and does not change saved display preferences.
