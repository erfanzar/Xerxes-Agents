# Desktop workspace

When both builds support reconnect leases, the desktop preserves its owned turn
for up to 30 seconds after a socket or SSH tunnel drops. Retry rebuilds the
transport, reclaims the same owner, and restores the session and unanswered
permission requests. Expired leases and daemon shutdown still cancel work;
Retry never silently resubmits a cancelled instruction. Older runtimes retain
their immediate disconnect cancellation until updated.

The desktop client renders locally and uses the same daemon and persisted sessions as the terminal client. Start a development build with `bun run --cwd xerxes build:desktop`, then `bun run --cwd xerxes desktop` (requires Electron and Bun).

## Finding your way around

- **Top bar.** Your threads are tabs: the ones waiting for you come first, then running ones, then the most recent. **Superagent**, **Agents**, **Plugins**, **Schedules** and **Artifacts** sit beside them, or under **Go to** in a narrower window. **All threads** opens the full list with search, filters, pins and other machines. A number on it counts threads that need you or failed but have no tab. The list closes itself after a minute without use; **Settings › General › Hide the threads panel when idle** turns that off.
- **Conversation and work area.** The conversation stays on the left. On the right, **Changes**, **Files**, **Terminal**, **Browser**, **Agents** and **Activity** always keep the same place, and **More** holds the rest. An open thread shows its changes, or its activity if nothing has changed yet. Click a changed file in the conversation to open its diff there. The filled button in the header is the next Git step: **Commit all**, **Commit staged**, **Publish branch**, **Push** or **Pull**. A commit without a message takes you to the message field first. The conversation takes just under half of the window until you drag the line between the two sides; your width is then kept. On a wide window **Activity** shows background work in its own column.
- **Terminal** draws text, boxes, block letters and progress bars on the graphics card, so shapes join up and fast output stays smooth. In a light theme, colours too pale to read are darkened. If the graphics card is unavailable it falls back to plain page text.
- **Darius** works until every check passes. You can pause or stop it at any time, and nothing reaches your project until you apply it. **Activity** lists what it did and what it cost.
- **Narrow windows** show one side at a time. Open a view from **Views** in the conversation header, and close it to return.

## Working in the app

- **Local Xerxes** accepts screenshots and copied images with **⌘V**. You can also paste files copied in Finder, use the paperclip or drop files anywhere on the composer. Remove a file with **×**. Send with or without text. While Xerxes is working, **Enter** queues the message and **⌘Enter** stops the current turn and sends yours. Hub and Satrap chats are text only.
  Choose PNG, JPEG, GIF (first frame) or WebP up to 24 MiB, or MOV or MP4 up to 128 MiB. Convert HEIC first. A vision model is required. The Mac app includes FFmpeg's ffmpeg and ffprobe; other installs use the copies on PATH. Xerxes shares a budget of four images and 512 KiB across stills, sampled video frames and later media tools in the same turn. Media is treated as untrusted data.
  Unsent selections expire after an hour. Sent videos appear by name. Desktop keeps up to 128 private image previews for seven days, then shows the filenames.
- **Sessions** opens existing conversations and creates new ones. The composer sends real turns; approvals, questions, cancellation, model selection, and session search use the daemon.
  With a configured local Superagent and Autopilot off, Superagent gets the first chance to answer routine questions from private native desktop tasks, including tasks it started. It can only answer the specific pending question. The conversation shows its answer. If it needs your judgment or cannot reply within 45 seconds, the original question appears with **Superagent needs your input**. Screen access, external ACP questions and ordinary tool permissions stay with you.
- **Plan ready** on a private native task: choose **Ask Xerxes to review** to delegate just this card. You can still decide while it reviews; the first decision wins. Continuing restores the existing permission policy. Sending it back gives the task feedback and leaves it in plan mode. **Decided by Xerxes** shows the result in chat. With Auto on, a new plan starts a review automatically. Watch-only records a proposal for you instead; with Autopilot off there is no automatic review. A missing plan, an external agent or a request to change modes still needs your decision.
  An amber outline marks a question, approval, or plan waiting for your reply, even if the agent is still running. From Superagent or another workspace page, choose **Review request** in the header to return to the question. The desktop checks reply access automatically. If only the original connection can answer, choose **Recover turn…** to review your options. **Stop only** ends the waiting turn. **Stop and ask again** also sends a new message asking the agent to repeat its question. Neither action resends your earlier answer.
- **Agents** opens project specialists. Select one to read or edit its instructions, choose **New** for a manual definition, or press **G** to describe a specialist and generate a draft with the current model. Generation requires a configured provider. Review and save the draft before it becomes available for delegation.
- **Extensions** shows installed skills and tools, their instructions, and plugin inventory. Plugin installation and enable/disable actions use the runtime. MCP configuration opens the existing settings editor.
- **Scheduled work** previews cron timing before creation. Schedules can be edited, paused, resumed, inspected, and removed. History comes from persisted runs. Example: `0 8 * * 1-5` runs at 08:00 on weekdays in the selected timezone.
- **Activity** starts with the current run. The percentage is finished steps out of the steps in the agent's to-do list, rounded down, so it can move back if the agent adds steps. It measures steps, not time left. It is hidden when the run has no steps. Below it are running shells, monitors, agent and goal details, and terminal output. **Context and memory** shows how full the context is and what fills it. All sizes are estimates. **Added by this run** is hidden if a summary replaces older messages during the run. Open **Memory** to read, pin or exclude a source, or press **Summarize now** to free up space. The top Activity control also shows live background counts and compaction progress. These indicators reflect daemon events, not assistant prose.
- **Tool sections in chat** appear from the first tool call, while it is still running. They start collapsed; click the header or focus it and press Enter to expand. Running status and failure counts remain visible when collapsed. Your expansion choices survive new tool calls and turn completion. Pending permission requests remain visible outside the fold.
- **Changes** reviews the working tree, including selectable untracked files. **Snapshots** captures file states, previews changes, and restores a reviewed file using the preview revision. Restore requests use the runtime's backup behavior.
- **Add context** searches project paths and inserts file mentions into the draft. Choosing a directory browses its children.
- **Preferences** retains provider, model, permission, MCP, personal agent preset, theme, and native notification settings.
- **Outputs** (a tab beside Files, and the top of **Artifacts**) lists every file the task wrote, by any tool or script, results first and scripts and scratch files after. A row opens the file in the Files viewer; file names a reply mentions in `code` open the same way.
- **Models & Providers** starts with how new tasks run: **Private** (local-model on this Mac, nothing leaves during a run), **Hybrid** (a cloud model leads and checks; local-model does the file work on this Mac, and your files never reach the cloud) or **Cloud**. Private and Hybrid offer to download and start local-model with live progress; Hybrid also picks the cloud model that leads. In Hybrid the composer shows how much of the task ran on this Mac and how much in the cloud; click it for the model-by-model breakdown in **Usage**. See [Private, Hybrid and Cloud](configuration-guide.md#private-hybrid-and-cloud).

Dialogs support Escape, keyboard focus containment, visible errors, and narrow windows. Errors do not erase the conversation.

## Personalization

Open **Settings → Personalization** in a local workspace with a native Xerxes chat and an updated Desktop app and runtime. Remote workspaces and external agents aren’t supported.

**Remember things about me** is on by default. Xerxes saves lasting facts you type about yourself, such as “I prefer concise explanations.”, and sends the useful ones to the model you choose in private Xerxes chats. There is nothing to approve. A newer fact replaces the saved one about the same setting, and a note you forget isn’t saved again unless you ask. Passing remarks, questions, quotes, code and long pastes are skipped.

To add a note yourself, select **Add note**, choose **Global** for all projects or **This project** for this workspace only, and select **Save note**. Turning the switch off keeps your notes but stops sending them and adding new ones. While it is off, **Use my notes in chats** appears when you add or import notes. Leave that on to turn memory on as you save.

If an earlier version had recall off and suggestions on, updating turns memory on. If both were off, it stays off.

The switch applies to every chat. After a turn that used notes, **Used recently in this chat** shows the most recently recorded notes and matching reasons, not proof the model followed them. If you kept a chat off in an earlier version, choose **Use in this chat** to include it again. Choose **Edit** to change a saved note, or **Forget → Confirm forget** to remove it from future recall.

### Bring in existing notes

Select **Import**. This is a local review, not ChatGPT account sync. No sign-in or upload of your archive is needed.

1. To bring what ChatGPT or another AI knows about you, use **Bring from ChatGPT or another AI**. Choose **Copy prompt**, send it to that AI, paste the whole answer under **Paste the answer** and choose **Preview notes**. If the answer stops early, reply “continue” there and paste every part, one after another. Pasted notes start as **Global**; change **Use these notes in** to keep them in one project. You can also choose the answer as a `.txt` or `.md` file. **Search this Mac** looks for notes in USER.md, Claude Code and Codex without modifying them.
2. Alternatively, select a ChatGPT export ZIP or its `conversations*.json` files. Choose chats and click **Review selected chats**. Only your messages are scanned for candidates. English pattern matching can miss or misinterpret details.
3. Choose **Import all** to save everything that is ready, or use **Select all**, **Clear all** and the checkboxes to choose notes. You can correct wording and scope first. Notes that are already saved, or that conflict with another note, are left for you to decide and list the reason. **Not imported** lists every line or sentence that was left out and why. A sentence with an email address or phone number is left out on its own, and the detail is masked in the list. Near a possible password or key, the sentences around it are left out too and their text is hidden. If a line has no clear sentence ends, all of it is left out. This filter is a best effort, so check the notes before you import. Nothing is saved before you choose an import button. **Cancel** leaves the profile unchanged. If the profile changed during review, **Refresh** and **Start over**.

Headings, lists, paragraphs, tables and text code fences are all read. A heading or parent item such as a project name is kept in front of the notes below it. There is no practical size limit for normal use. These bounds only protect the app: 10,000 characters in one note (a longer paragraph is split between notes), 2,000,000 characters in one paste, 8 MiB in one text file, and 10,000 notes or 12 MiB in the whole profile. ZIPs can be up to 512 MiB, with up to 64 conversations JSON parts totaling 64 MiB uncompressed. For larger exports, select fewer extracted parts. In a ChatGPT export, up to four notes are read from each of your messages, and a message over 64,000 characters is skipped. Both are reported. Use **Export JSON → Download JSON** to back up global and current-project saved notes, not chats. Restore via **Import**. Project notes apply to the workspace where you import them.

With memory on, Xerxes sends all your global and current-project notes with each message when they fit: about 24,000 characters of notes (9,000 tokens), or 5% of the model’s context window if that is smaller. Notes stay in the same place in the request, so providers that support caching can reuse them. A project note replaces a global note about the same setting. If your notes don’t fit, Xerxes sends communication, preference and workflow notes first, then others while there is room, and adds up to 20 notes that share words with your message. That search compares words, not meaning, so it can miss a note worded differently.

Ask Xerxes to remember something about you, such as “Remember that I’m vegetarian”, and with memory on it saves a note in your own words and tells you. Facts it finds elsewhere, such as on a web page or in a file, are never saved.

An earlier Xerxes version can open the profile while every note is 500 characters or less and there are at most 1,024 notes in 5 MiB, and no note uses wording that version refused, such as “The cost per token is important to me” or Persian words typed with a zero-width joiner. Otherwise it reports personal memory as unavailable and leaves the file unchanged. Update Xerxes to use the notes again.

**Privacy:** The local profile uses restricted file permissions (`0600` on Unix), not encryption. Unrestricted programs running as your user can read it. Exports are also unencrypted. Your active provider, including a cloud provider, receives selected notes and the model may quote them. Turning memory off or forgetting a note doesn’t erase earlier requests, history, exports or source files, or change ordinary agent or project memory. Keep secrets out of notes.

## Follow-ups and previews

When you start a new thread, click the project name in the heading or under the composer to switch workspaces and keep your draft. To resume an existing conversation, select its tab or find it in **All threads**.

Open the model picker to search **All models** across configured providers. Choose a provider icon to narrow the list. If an agent needs a connection to list its models, choose **Connect** for that agent.

Press **Enter** while a task is running to send a follow-up. If the agent needs to finish a step first, **Queued for next step** appears below your message until the agent receives it. You only need to send it once. To interrupt the step, hover over the queued message and select the play icon.

In Superagent, expand an approval summary to see the individual actions. Pending decisions and failures stay visible. Returning to a running turn shows its elapsed time.

Select a local HTML link in chat or Superagent to open it in Files. On the local desktop, the isolated offline preview runs JavaScript and loads supported local images. Choose **Static preview** to turn scripts off. Remote and VS Code previews start with scripts off.

Large screenshots load as you scroll to them. If a thumbnail fails to load, choose **Retry image** to request it again from the original message.

Use the marks on the left of the conversation to preview, bookmark or jump to earlier turns. Use the arrow keys to move between marks, or Home and End to reach the first and last.

## Working in multiple windows

Use **File → Open Workspace in New Window…** (Cmd/Ctrl+Shift+O), or **Workspace → Open workspace in new window…**, to keep another project open alongside the current one. **File → New Window** (Cmd/Ctrl+Shift+N) opens an unassigned window where you can select a local or SSH workspace. Each window owns its connection, session view, draft, reconnect and dictation state. Local windows share the global daemon; switching or closing one window does not retarget another window or stop its work. Use the native Window menu to switch between named workspaces. The app saves window arrangements, workspace targets and selected sessions for relaunch.

Session ownership is checked before initialization can replace a binding. A session from another workspace cannot be relocated by opening it under the wrong folder. If an older desktop build saved an invalid workspace/session pairing, startup opens a fresh session in the selected folder and explains that the original conversation remains unchanged. RPC validation, authentication and configuration errors are displayed as workspace problems rather than an offline daemon, and are not automatically retried as network failures.

## Local and SSH workspaces

The workspace control selects local folders or saved SSH workspaces. **Add remote workspace** can discover host aliases from the local SSH configuration, browse remote folders, and save the selected project. Connecting installs or updates the managed remote runtime, then forwards its Unix socket. The desktop renderer stays local.

Selecting SSH keeps the local conversation alive in a retained view inside the same window. **All threads** lists **This Mac** and other connected SSH hosts, including their saved chats and live working status. Selecting one returns to its existing view without reloading or cancelling work. Drafts and remembered sessions are scoped to the endpoint as well as the workspace, so identical paths on different machines cannot overwrite one another. Failed SSH setup leaves local navigation available; disconnected endpoints retain their last known chat list.

SSH uses existing authentication and known-host records. An unknown host key opens a verification dialog naming the host and its fingerprint; **Trust and connect** saves it to `~/.ssh/known_hosts`, and cancelling ends the attempt without opening a tunnel. Only a first-trust prompt is answered: password and passphrase prompts are never shown as host trust, and a changed key is never replaced automatically. Every step opens its own connection instead of reusing a cached `ControlMaster`, so a working terminal session cannot hide a missing known-host record. No provider credentials are copied to the remote machine. Configure providers there as needed.

If the SSH tunnel drops, automatic recovery and **Retry now** recreate the tunnel before retrying RPC calls. The existing renderer and session binding stay in place, preserving the draft. Concurrent requests share one recovery attempt; closing the view cancels it. Authentication and host-key failures remain visible.

Reconnect first probes the existing remote daemon and reuses its address. A live
daemon does not require a GitHub check or installation during Retry. Only a missing
or refused daemon socket falls back to remote setup; a stalled or invalid RPC reply
is surfaced as an error. Explicit runtime updates still check the managed release.

**Reconnect** retries the selected workspace. Reconnecting the same remote host and folder resumes the current session and reloads its transcript. **Cancel connection** stops the current setup attempt. A failed replacement connection preserves the previous workspace. Disconnecting the local tunnel does not delete remote sessions.

## Dictation

In chat or Superagent, tap the microphone or press **⌘⇧D** (**Ctrl+Shift+D** on Windows and Linux). The microphone and the outline around the composer respond to your voice. Tap the checkmark or use the shortcut again to finish. You can also hold the button or shortcut and release to finish. **Esc** discards the recording. Choosing **Send** during recording finishes and submits the message. Edits made during transcription stay in the draft for review.

**Settings → Voice** lets you try dictation without changing a chat, select an input and language, switch between tap and hold, or turn dictation off. Personal spellings and corrections such as `easy dell = EasyDeL` apply on this device. Optional English filler removal also runs locally.

On a Mac, dictation uses **Built-In ASR** unless you choose another method. It runs on the device, and English and Persian work without a download. Words appear at the cursor in the prompt as you speak. Corrections replace tentative words in place. Press **Esc** to restore the previous text and selection. Typing over a live result ends dictation and keeps your edit. If live transcription is unavailable, the recording is processed locally when you finish. A local error never switches to a provider.

With **Language** set to **Automatic**, Built-In ASR hears which language you speak and checks again when you finish. If its first guess was wrong, it writes the text again. It chooses between English, Persian, the languages you have downloaded, and your Mac's own languages when their model is installed. Each recording is written in one language, so a sentence that mixes two is written in one of them. If you clearly speak a language that is not installed, it says which one. In our test it was right on all 763 recorded English and Persian sentences.

To dictate in another language, choose it under **Language** in **Settings → Voice**, then select **Download** (31 to 39 MB for each language group, once, from Hugging Face). Languages in the same group share one download. Russian and Ukrainian come with English, but Automatic uses them only if they are among your Mac's languages. Each file is checked against a fixed checksum before use. **Remove** deletes the download for the selected language. Downloads are stored in `speech-models/tinyasr` in your Xerxes home folder.

Built-In ASR runs Telegram's TinyASR models, covered by the Apache License 2.0. Their training data is covered by CC BY 3.0. The language detector is based on OpenAI's Whisper, and speech is found with Silero VAD. Both are under the MIT License.

**On this Mac · Apple Speech** uses the speech recognizer built into macOS. The first use may download a language model from Apple. Building this option requires the macOS 26 SDK or newer, and running it requires macOS 26 or newer.

**On this device · Parakeet (English)** runs NVIDIA's Parakeet model locally. Choose it in **Settings → Voice**, then select **Download** (731 MB, once, from Hugging Face). Nothing downloads until you ask, and the file is checked against a fixed checksum before use. Audio stays on the device. Words appear as you speak. When you finish, the whole recording is read again to restore punctuation. The model unloads after five idle minutes. **Remove** deletes the download. The model is stored in `speech-models` in your Xerxes home folder and is covered by the NVIDIA Open Model License.

In our test with 394 recorded English sentences from the FLEURS dataset, the word error rate was 5.3% for Parakeet, 8.2% for Apple Speech and 8.7% for Built-In ASR. On 369 Persian sentences Built-In ASR scored 6.7%. It sometimes misses very short phrases such as "Bye", so the wake word uses Apple Speech. Live voice calls use Built-In ASR and add half a second of silence around each phrase. With that, it recognized the short commands we tried, such as "Stop" and "Yes". The languages you download have not been measured here.

Recording continues for a fifth of a second after you finish, so the last word is not cut off.

To use an OpenAI-compatible transcription service, configure the desktop process environment and select **Configured provider** in Voice settings.

```bash
export XERXES_DICTATION_BASE_URL=https://your-provider.example/v1
export XERXES_DICTATION_API_KEY=your-key
export XERXES_DICTATION_MODEL=whisper-1
bun run --cwd xerxes desktop
```

The default model is `whisper-1`. Recordings stop after five minutes and have an 8 MiB compressed size limit. Provider mode sends the audio only after recording stops, using separate dictation credentials.

## macOS permissions

Agents see and control apps through CuaDriver, which Xerxes installs automatically. It needs **Accessibility** to read controls, click and type, and **Screen Recording** to take screenshots. Both permissions belong to **CuaDriver** (`com.trycua.driver`), so they apply whether you start Xerxes from Desktop, VS Code or a terminal. See [macOS computer-use settings](configuration-guide.md#macos-computer-use).

**All set** means macOS has granted CuaDriver both permissions. It does not turn on agent access. **Screen control** starts off; the local owner can turn it on in **Superagent › Controls › Safety**. Turning it off cancels pending confirmations. If the setup window shows **Unknown**, use **Re-check** to read the status again without requesting a grant.

Native agents work in the background when possible, so you can keep using another app. An approval tells you when the action may bring its target window to the foreground. With **Autonomous computer control** on, eligible local agents can do this without a prompt for each step. An agent can also open or raise a missing app, then check the window before acting.

The desktop app has its own Screen Recording permission, listed as **Screen Recording for Xerxes**. It is used only when you share a reviewed screenshot with Artemis. A source launch shows up as **Electron** in System Settings.

The desktop app checks CuaDriver's permissions at launch. If one is off, a small setup window opens at the right edge of the screen. **Open System Settings** has CuaDriver ask macOS for the permission and opens the matching page; each step ticks itself off when its switch turns on, and the next page opens by itself. Nothing in macOS opens until you press that button, and only you can turn the switches on. The check itself never prompts you, but it can start CuaDriver briefly in the background.

While the app runs, this window takes the place of CuaDriver's own guide, including when a terminal or VS Code starts the runtime or an agent needs screen control. When the app is not running, CuaDriver's guide opens instead. The window opens by itself once per launch; an agent that needs a missing permission, or **Set up** in Settings, opens it again. To stop it opening at launch, turn off **Show setup when Xerxes starts** in Settings › macOS permissions. The choice is stored in `~/.xerxes/desktop-permissions.json`.

The app also checks the Hub at start and whenever a window regains focus (at most once every 30 seconds). It reads the saved Hub address from `~/.xerxes/desktop-hub.json` and asks the Hub's public `/healthz`; no cookie or credential is sent. If no Hub is saved, nothing is shown: setting one up lives in Settings › Hub & phone. If the saved Hub does not answer within 10 seconds, or answers with something that is not a Xerxes Hub, a notice names the Hub address, host and reason, and offers **Hub settings**, **Re-check**, **Not now** and **Don't remind me**. The notice has its own opt-out, stored in `~/.xerxes/desktop-hub-notice.json`. Your workspaces keep running while the Hub is down; only the phone app, the Xerxes supervisor and Hub relays need it.

**Settings › macOS permissions** has two groups. **Screen control** holds CuaDriver's Accessibility and Screen Recording. The second group holds the app's own Screen Recording, Automation, App Management, Microphone (dictation) and Full Disk Access. Each row shows what the permission is for, its status and one button. **Set up** opens the setup window. **Allow** shows macOS's prompt and is offered only before you have first answered. **Open Settings** opens the matching System Settings page. macOS has no side-effect-free way to read Automation, App Management or Full Disk Access, so those rows say *Can't be checked* and explain why. Xerxes does not probe them by controlling other apps or reading protected files. The app relaunches only when you click a relaunch button; relaunching does not restart the runtime.

## Verification scope

Automated desktop tests cover transport, session replay, RPC errors, specialist data, diff indexing, remote address validation, subprocess cancellation/timeouts, and transcription input validation. The local walkthrough uses an isolated real daemon. Live provider generation, remote-host setup, and microphone transcription also depend on external configuration and must be exercised in that configured environment.

## Install the macOS app

Build a drag-to-Applications disk image from a source checkout:

```bash
bun install --frozen-lockfile
bun run --cwd xerxes build:installer
```

The output is `xerxes/dist/Xerxes-Agents-<version>-macOS-<architecture>.dmg`. Build on Apple Silicon for `arm64`, or an Intel Mac for `x64`; the image is not universal. Open the image, drag **Xerxes Agents** to **Applications**, open the installed app, and eject the disk image.

The packaged app includes the Bun executable used for the build and its upstream license notice. End users do not need a separate Bun installation or shell PATH configuration. Explicit `XERXES_BUN` / `XERXES_TUI_BUN` overrides still take precedence. Maintainers should keep the bundled license notice aligned with the Bun version used for packaging.

On first launch, choose a folder. The setup checklist then shows runtime connection and model selection, links to the existing provider credential editor, and offers tool-permission review. **Start working** becomes available only after a workspace, connected runtime, and model are present. This checks configuration, not provider authentication: setup never sends a paid test prompt. **Later** dismisses the checklist; **Preferences → General → Open setup checklist** brings it back.

To update, quit the desktop app and replace the application in Applications. Settings and sessions are stored outside the application and remain intact. Removing the app does not delete `~/.xerxes` or an explicitly configured `XERXES_HOME`.

Replace the complete `.app` bundle, not only `Contents/Resources/app`: the renderer,
bundled runtime, and build identity must come from the same package. A partial copy
can leave a build mismatch that restarting the daemon cannot repair. After a full
replacement, use the runtime status control to update an idle daemon; allow active
work to finish before restarting it.

The desktop automatically requests an update when its connected runtime is out of
date. The daemon's atomic idle guard checks all workspaces; a busy runtime stays
connected and the desktop retries after work finishes. Unsupported legacy updates
and setup errors remain visible and require attention rather than a forced stop.
An older desktop never automatically replaces a newer protocol/version daemon.

Managed SSH workspaces prepare the current remote release and use the same idle
guard before replacing a running daemon. The existing SSH tunnel and saved session
are reused. Build compatibility is checked against the release installed on that
host, which may differ from a local development checkout. Closing the workspace
cancels an outstanding SSH setup operation. Custom external sockets without a
managed updater still require an explicit host-side update.

Distribution still requires the existing Developer ID signing and Apple notarization configuration in `packageDesktopMac.ts`. A locally ad-hoc-signed image is a development artifact, not a notarized public release.

Connection recovery keeps retrying transport failures (including certificate verification
failures) until the connection recovers or the turn is cancelled. Backoff grows from one
second to a maximum of 30 seconds. TLS verification remains enabled on every attempt;
incorrect certificate trust must still be repaired. Authentication, validation, and explicit
budget failures remain terminal. Retry events use `maxAttempts: 0` for unbounded network
recovery; HTTP provider errors retain their bounded retry policy.

First-run setup opens in a focused dialog. Later dismisses it, and Preferences can reopen
it. Opening provider or permission settings temporarily hides setup so the editor remains
accessible.

## Conversation-first desktop

New session and Cmd/Ctrl+N open a blank conversation directly. The optional
plan-first control remains below the composer; provider and reasoning controls
remain beside the message input. Changing settings does not create a turn.

Skills & tools and Agents are main-workspace destinations. The skill catalog
has a searchable master/detail view; selecting Use in conversation inserts a
request into the current draft without sending it. Saved agents expose their
delegation name and the same draft insertion flow. Generate still invokes the
runtime generator and opens an editable draft before saving.

Files, Changes and Activity open as nonmodal task context. They do not replace
the conversation or skill/agent page. Close task context returns the space to
the conversation. On smaller windows the pane overlays the edge of the window.
Tracked and untracked diffs use the same runtime-backed review component.

Artifacts lists files changed during the current session and offers transcript
export; it is not a global artifact index. Scheduled jobs and workspace setup
remain focused dialogs. Creator mode remains available through the plugin
workflow rather than occupying primary session navigation.

The macOS DMG uses a compact 680-point Finder window with a Retina background,
a real application bundle, and an Applications shortcut. Instructions appear
in the background; no separate “Start here” document is required. Building the
DMG requires Finder and permission for `osascript` to configure its window.
The builder uses a uniquely named temporary volume to avoid other mounted
installers, persists its layout, converts to a read-only image, and verifies its
checksum before replacing the previous artifact. Installer artwork lives in
`assets/installer/`.

## Shared runtime for desktop and terminal

Desktop and the TUI now connect to one local daemon per Xerxes home, regardless of workspace. Each workspace has independent skills, MCP connections, agent definitions and turn runners; sessions retain their own working directories, instructions, permissions and persisted history. Closing either client leaves the daemon available to the others.

Idle legacy project daemons migrate automatically through the atomic idle-restart endpoint. Busy project daemons stay attached while their work is running. The global runtime refuses to reopen a workspace still owned by a legacy daemon, so migration cannot overwrite running work. After an old runtime finishes and exits, its next connection joins the shared daemon. Explicit custom sockets and remote connections continue to select independent runtimes.

### Package without replacing a running bundle

When an app or daemon is running from `xerxes/dist/Xerxes Agents.app`, build into a separate directory:

```bash
XERXES_DESKTOP_PACKAGE_DIR=/absolute/path/to/package bun run --cwd xerxes build:installer
```

Compiled inputs still come from `xerxes/dist`; the branded application and DMG are written to the selected directory. Use a fresh directory for each verification build. This does not install the app, restart a daemon, or update the copy in `/Applications`.

## Loading long conversations

The desktop requests the latest 100 historical actions when opening a session and starts at the bottom. A message/reasoning entry or a complete tool call/result pair is one action. Scrolling near the top loads the preceding 100 actions; **Load 100 older actions** is also keyboard accessible. The visible reading position stays anchored while earlier content is inserted. Failed pages can be retried without replacing the conversation or draft, and results from a previously selected session are ignored.

Background session/fleet refreshes request metadata only. The daemon retains the complete working conversation for the model; paging limits what is sent to and rendered by the desktop. An older running runtime cannot honor server paging until safely updated; the desktop limits rendering and pages its legacy response locally in the meantime. Existing v35 clients retain the original response unless they request `history_limit`.

### Switching folders while work runs

**Add folder**, workspace headings and cross-project sessions switch retained workspace views
inside the same native window. Each view keeps its own daemon connection, draft, scroll position,
and live response while hidden. Returning to it does not reload it. **Open Workspace in New Window**
is the explicit alternative for another native window.

**File → Close** (Cmd/Ctrl+W) closes the workspace view on screen and shows the one you used
before it; its session keeps running in the daemon and stays in the sidebar. When the window's own
page is on screen, it closes the window.

Explicitly opened local folders remain in `desktop.json` even without chats. Workspace views and
the active selection are restored together on relaunch; each window brings back its active view
and its most recently shown ones, up to ten. Quitting by closing the last window (the usual quit on
Windows and Linux) restores that window. Older saved workspace windows migrate into one window. New
explicitly opened windows retain separate window groups.

The sidebar refreshes live session state every five seconds, including tasks in other workspaces.
Running tasks use blue; a failed refresh preserves the last known state instead of declaring them idle.

### The model a new thread starts on

A new thread starts on the model you picked last, with its thinking level, whichever provider it belongs to. Older threads keep their own model. Choosing another main provider in **Settings** counts as a newer pick. Outside agents such as Antigravity are chosen per thread.

### Renaming or moving a project folder

If you rename or move a project folder, its threads say that the folder is missing. Choose **Find folder…** and pick the new place. The workspace menu marks such a folder too, with **Find…** next to it. Every thread of that project moves there, along with its notes and schedules. Stop any work that is still running in the project first. An outside agent such as Antigravity starts again in the new folder with your next message. If it cannot reopen its own session there, it starts a fresh one and the thread says so.

## How Darius builds

Darius turns one request into a reviewed change. It works in its own copy of your project, so you can keep editing and committing.

1. **Brief.** One agent describes how the result will be used and how it can fail, one writes the brief, and a third looks for gaps. You see its open questions before you start the build. Answer them or ask for a change in the box at the bottom, edit the brief yourself, or start as it is. While that box holds text, its button is **Update brief**, so a request is never skipped by starting the build.
2. **Build.** The checks first run on your untouched project, so you can later see which ones the change fixed. The builder then edits and runs the project's checks itself until they pass.
3. **Verify.** Xerxes runs the approved checks again. The result comes from the command, not from a model.
4. **Review.** Separate reviewers read the change. If they find a real problem, it goes back to the builder.
5. **Apply.** Press **Review changes** to read the patch one file at a time, with the files listed by folder. The arrow keys move through the list. Nothing reaches your project until you press **Apply**. If your files changed in the meantime, Darius moves the change onto them and checks it again.

Darius stops and asks only when it needs you:

| It says | What you can do |
| --- | --- |
| **Darius needs your permission** | Unlock the named files, or let checks use ports on this computer and the GPU. The build continues where it was. |
| **Darius has a question** | Answer it, or choose **Let Darius decide**. |
| **Your files changed** | Rebuild on your latest files. Finished work is kept. |
| **Build needs attention** | Read why it stopped, then continue or edit the brief. An open build stops by itself after the same failure 12 times in a row, 15 rounds of review objections, or 40 repairs. |

Reviewers' other questions do not stop the build. Darius takes the safest option and lists the question under **What was built**.

### What checks can use

Checks run without internet and cannot change your project. They can use dependencies that are already installed: `node_modules`, `.venv`, and downloaded Cargo and Go packages. JavaScript, Python, Rust, Go and Swift projects are supported. Install new dependencies yourself before you start a build that needs them. A Rust project needs a `Cargo.lock`; run `cargo generate-lockfile` once if it has none. Allowing a build to change `Cargo.toml` also lets cargo update `Cargo.lock`.

A check can also run in one part of your project, for example `npm --prefix web test`, `swift test --package-path macos` or `cargo test --manifest-path api/Cargo.toml`.

Files that Git ignores are not part of a change, so Darius removes any the builder made before it runs the checks. What passes there also passes in your project. Your own uncommitted files always stay, even when the build adds a rule to `.gitignore` that covers them.

Existing tests, manifests and runner settings stay locked unless the brief lists them under **Unlocked files**. Credentials, `.git` and agent instructions can never be unlocked.
