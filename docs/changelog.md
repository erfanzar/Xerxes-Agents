# Changelog

Selected highlights from the project's git history, grouped by major theme. For the full history, run `git log --oneline --no-merges`.

The current native work is the Bun/TypeScript cutover. Historical entries below intentionally
describe the earlier implementation and are not current setup instructions.

---

## Unreleased

- **Private work is much faster, though long reading jobs are still slow.** The local model that works on private folders gets four tools or so instead of the full set, thinks for at most 400 tokens a step, does sums with a script and is given small pieces. In a test on four office tasks with private files, on a 24 GB M4 Pro: one went from 12 minutes to under 2, two that had not finished after 20 minutes took 3 and 13, and one still did not finish in 20.
- **You are asked after a minute's wait.** While the local model works on private files, a card offers to keep waiting, to let the cloud model read the named files this once, or to stop. Nothing is opened without that answer.
- **Stop frees the local model.** Stopping a reply also stops its local helpers; before, they kept the model busy for minutes. While the model is writing it is free again at once. While it is still reading a long file it first finishes what it has started: about 9 seconds with the 27B model on an M4 Pro, a little less than before, now that the server reads 512 tokens at a time.
- **Each reply shows what left the Mac.** A reply that used private files says how much of the local model's answers went to the cloud model, with the exact text one click away. The settings say it plainly: the files stay, short answers from them do not.
- **The local server uses less memory.** Saved conversations are limited to a twelfth of the Mac's memory (2 GB on a 24 GB Mac) and 8 checkpoints. Applies when the server next starts.
- **Fewer repeated checks.** `DocxWriter` says about how many pages the document has, so the model no longer makes trial PDFs to count them. After ten web lookups, or three versions of one document in one reply, the model is reminded to finish; nothing is blocked. A PDF on the web is read as its words.
- **Small things.** A file a script of the model's own made is not asked about for its name. Notes open in TextEdit instead of Xcode. The work of a stopped reply counts in the local and cloud share, estimated where the provider had not reported it. A Hybrid chat whose private step was only a script says "Cloud model only" instead of "All in the cloud".
- **A clearer logo.** The Simurgh stands alone, without the clouds and stars behind it, so it can be made out at the smallest sizes. The app icon shows it on a white tile; inside the app it sits straight on the page, lighter in dark mode, and a new chat opens with it above the greeting. `bun scripts/generateLogo.ts` makes every size from `assets/logo-source.png`.
- **Word, PowerPoint and PDF work needs nothing installed.** `DocxWriter` makes Word documents, `SlidesWriter` makes decks with charts, tables, notes and your own template, and `OfficeEditor` changes existing Word, Excel and PowerPoint files. In Word it can show each edit as a tracked change with a comment. `PdfEditor` joins, splits, turns, fills, locks and password-protects PDFs (macOS). Before, the skills told the agent to use Python packages most computers do not have.
- **Scans and photos of documents can be read.** `ReadFile` reads the words in a scanned PDF or a picture with macOS's own text recognition, and lists the fields of a PDF form.
- **57 skills instead of 119.** The ones left are for office work first. New: contract review, invoices and expenses, financial models, data analysis, hiring, sales preparation, decision briefs, meeting preparation, status reports and Apple Notes. Word, PowerPoint, Excel, PDF, Google, maps and Reminders were rewritten to need no installs. Five GitHub skills are now one, and two for action items are one. Skills for training AI models, for tools most people do not have and for the same job twice are gone; copy any of them from an earlier release into `~/.xerxes/skills` to keep it.
- **A skill's own commands work in the desktop app.** Lines such as `xerxes skill find-nearby` failed there with "command not found".
- **Skills can work with Apple Notes and Reminders.** macOS asks once for each app before Xerxes may use it.
- **Files a reply makes show up by themselves.** A PDF, PowerPoint, Word or Excel file, table, web page or picture the agent made appears under its reply as a card: a picture of the first page, its name, **Open in PowerPoint** (or the app that opens it) and **Show in Finder**. The main one also opens beside the chat; turn that off under **Settings → General → Show finished files**. It does not matter which tool or script wrote the file, and the cards are still there when you open the chat again. Before, a reply ended with a file path.
- **PowerPoint and Word files look like themselves.** Files shows real slides, and Word files as a page with their fonts, colours and tables, drawn by macOS with nothing installed. On other systems it shows their words. Before, slides could not be shown and Word files were plain text.
- **Finished files are easy to find.** They go straight into the chat's folder under a clear name; scripts and drafts go into a hidden `.work` folder, and nothing is saved among the files you sent.
- **Desktop starts with one question.** A new install opens on "Where should Xerxes run?": Cloud, Hybrid or Local. Each card says who does the work, where your files go and what it needs. A chat folder is made for you, and `xerxes local setup` is no longer a Terminal step: Local and Hybrid download the model in the background, install llama.cpp if it is missing, pick a free port, and go on after a lost connection. A first message written during the download is kept with its chat, also when you close the app, and sent when the model is ready.
- **Pick a model, then how to connect.** Cloud models appear once under their real names. Choosing one offers only what can reach it: a Claude or ChatGPT account, the maker's API key, OpenRouter, or your own endpoint. A key is checked before it is saved, and an address missing `/v1` is completed. Ollama and LM Studio servers count as Local.
- **You can see which account or key a model uses, and change it.** "How do you want to connect" lists every way at once: what is connected, with the account's address and plan or the end of the key, then what can be added, including another account of the same kind. **Change** is beside every connected model, and Settings → Models shows the same for the model in use. An account signed in to through Xerxes can be signed out there. A Claude login that has ended, or Claude Code running on a key helper, showed as connected and then failed with "The provider rejected this app's credentials"; Xerxes now asks Claude Code itself (`claude auth status`), says you are not signed in, and offers **Fix connection** (`account`, `account_id` and `key_hint` on `provider_list`).
- **The browser says you are signed in.** After a Claude, OpenRouter or Radius sign-in the browser showed "This page isn't working", although the sign-in had worked: Xerxes closed the connection before it sent its page. Declining a Claude sign-in in the browser now ends it in the app too, instead of leaving it waiting.
- **The chat list stays put.** Desktop's left panel lists pinned chats, then the rest under Today, Yesterday, Previous 7 days and Older. A chat that finishes keeps its place, with a dot until you open it; before, it moved to a "Done" shelf at the bottom. **Archive** puts a chat away, with Undo; archived chats are behind the filter button and in search, and one comes back when it runs again. The filter button also groups by folder or by status. Snooze and the Done shelf are gone, and chats that were in them are ordinary chats again.
- **Superagent is not in Desktop for now.** The second assistant that watches every chat, "Ask Artemis", the wake word and screen control have no way in: no page, menu item, shortcut or setting. The code is unchanged; `SUPERAGENT_IN_APP` in `src/desktop/superagentSwitch.ts` brings it all back. Live voice with the open chat stays, and Settings → Voice picks its voice.
- **Claude Code, Codex and Antigravity are out of the way.** Running a chat with another agent, harness mode, delegation, and the Agents page are hidden until **Settings → Models → Advanced → Show agent controls** is on. VS Code still shows them.
- **Private folders.** Keep a folder private from the model menu of the message box or **Settings → Models**, and no cloud model can open, search or run a command on it: in Hybrid, Cloud, side questions, command-line runs and swarms. On macOS, and on Linux with bubblewrap, commands run without the folder, so scripts cannot read it either; elsewhere a command that could reach one asks first. A file named with `@` or attached from a private folder is not sent. Saved in `runtime.private_folders`, changed with `private_folders.set`, and in use from the next message.
- **Hybrid asks before it opens a sensitive file.** The cloud model opens your files by itself, and for one that looks like tax, pay, bank or health records, an identity document or passwords a card asks first: let it read the file, allow any file in this chat, or have the local model do that part. The same card comes up before a result with people's Social Security or card numbers in it is sent. Private folders stay closed and are never asked about. Turn it off under **Settings → Models** (`runtime.sensitive_files: allow`).
- **A refused step stays refused when you open the chat again.** It came back looking as if it had run. A step you kept from the cloud model now reads “Kept on this Mac” instead of “failed”.
- **Command-line runs end when they are done.** A run with a ChatGPT account kept its connection open and did not exit. Several runs started at once on a new profile no longer stop with "database is locked".
- **Hybrid works at cloud speed.** The cloud model does the work itself, files included, and only the private folders go to the local model. Before, every file went through the local model, which took minutes. A Hybrid set up earlier keeps every file private until you choose the faster one, which the app offers once; **Keep every file private** brings the old way back. Cloud is now the recommended choice on the first screen, and going between Cloud and Hybrid no longer restarts the runtime.
- **A cloud model leads Hybrid by default.** The local model's replies about private files reach it as extracts of at most 3,000 bytes, and at most three times that per agent. A picture in a chat on private files is only sent after you say so. An existing Hybrid led by the local model stays that way. `run_mode.set` now defaults `lead` to `cloud`.
- **Leaving Local does not take the chat along.** A chat that ran on this computer stays there; new chats use the new mode. **Send this chat to …** moves it on request (`move_chat`). Such a chat cannot start a helper agent on a cloud model, and in Hybrid what it read earlier still counts as private after a restart. The app tells where a chat runs from the address of the chat's own source (`model_local`), not from the model's name, and an Ollama or vLLM server on another machine no longer counts as local. `provider_select` takes `keep_chat`.
- **A model server on this computer gets time to answer.** Ollama and similar servers send nothing until the model is loaded and the prompt is read. Xerxes gave up after 15 seconds and asked again, so a long first message only showed "Retrying connection…". It now waits up to five minutes for a server on this computer, once. A `connect_timeout_ms` you set still applies.
- **A mode change that has to wait is applied.** While other work runs, Desktop says "Switching to Hybrid when the other work in Xerxes is finished", holds new messages, and applies the change as soon as it can. A messaging channel that is only connected no longer holds it back, and "Stop that work and switch now" leaves the stopped work stopped (`mode_change` on `runtime.restart_if_idle`). Before, it stayed unapplied until the next restart. `run_mode.get` reports `running_mode`.
- **Local can still connect a cloud source.** Fully local mode lets through the one check of the address you are connecting, and nothing else. `XERXES_LOCAL_ONLY=1` still refuses it.
- **PDFs can be read and shown.** ReadFile takes `.pdf` on macOS and returns its text page by page, with nothing installed. The PDF viewer in Files, which macOS builds showed blank, works again.
- **Documents no longer trigger a code check.** After making a page, a table or a drawing outside a code project, or running a script that worked, the model is not sent back to run a test. On a laptop that step cost up to a minute.
- **Attach any file.** Files dropped on or attached to the message box are copied into `Attachments/` in the chat's folder, or used in place when they are already there. Before, only images could be attached.
- **Nothing listens, looks or installs before you ask.** The wake word, background listening and screen look start off. They are also switched off once for people who had them on, because an earlier version turned them on by itself; turn them on again under **Settings → Voice**. CuaDriver is installed when screen control is turned on, and Claude Code when a Claude account is in use.
- **Settings has six pages.** General, Models, Permissions, Connections, Voice and Personalization; the rest is under Advanced.
- **This build does not update itself.** The updater follows upstream releases, which would replace this build. Set `UPDATE_REPOSITORY` in `src/desktop/main/appUpdate.ts` once these builds are published somewhere.
- **The agent makes PDFs on a Mac with nothing installed.** The new `PdfWriter` tool turns Markdown or HTML (inline, or a `.md`/`.html` file in the workspace) into a PDF through macOS's own text system: real fonts, Unicode, tables, images from the workspace, page breaks (`\pagebreak`) and page numbers, in under a second. No JavaScript runs and nothing is fetched; the reply lists any remote image or stylesheet it left out. Before, a local model asked for a PDF would `pip install` a PDF library and spend hours on fonts. The lean prompt now says to use it and never install PDF libraries, the `pdf` skill leads with it, and a result check flags a `.pdf` that holds plain text. It refuses on Linux and Windows for now, and says to write HTML instead.
- **A local model that ran out of GPU memory comes back on its own.** When llama-server's Metal backend runs out of memory (a second model server on the same GPU is enough on a 24 GB Mac), the process keeps running but answers every request with "500: Compute error" until it restarts. Xerxes used to retry against it and give up, and child agents had no recovery at all. That error now counts as an engine failure: Xerxes restarts its own llama-server (only when its log shows the backend failed after its last reply), retries the step once, and says the GPU ran out of memory. Child agents on a local profile get the same recovery. llama-server also starts with one slot (`--parallel 1`), as Prism's Bonsai cards ask and as LM Studio and mlx already run.
- **With agent controls on, the model menu picks the agent first.** Its left rail is the agent: Xerxes, or an external one (Claude Code, Codex, Antigravity, a custom command). Under Xerxes the menu shows its mode (Local, Hybrid or Cloud), who leads Hybrid, and a cloud model list only where one is picked. An external agent's pane lists its own models.
- **Hybrid has a Privacy section, and keeps external agents off.** Led locally: ask before every cloud request, or once per task (`escalation.ask_scope`). Led from the cloud: the lead gets short summaries from local agents, or only that their work finished (`boundary.cloud_results`). Hybrid now refuses external agents, as Private does: they send your files to their own provider. The lead choice is two cards that name the models, and the split bar reads "97% local".

- **The message box names the model, not an alias.** With Claude Code's `default`, the model chip read "default" (or "Default (recommended)" once the list loaded). It now shows the model the alias resolves to, in Claude Code's own words ("Opus 5.5"), and "Claude Code" until the list arrives. The picker keeps Claude Code's labels.

- **You can choose who leads Hybrid.** **Who leads** (Settings → Models → Advanced) picks **Local model** or **Cloud model**. Led locally, the local model does the work and reads your files, and the chosen cloud model is its advisor, asked only through the escalation card; every agent runs locally. Led from the cloud, Hybrid works as before: the cloud model plans and checks behind the data boundary while local agents do the file work. Switching keeps the same cloud model in its other role. `run_mode.set` takes `lead` and `run_mode.get` reports `lead` and `advisor`; `local.setup` takes `then_lead`.

- **Ternary Bonsai 2.5 27B is the default local 27B.** `xerxes local setup` (and Settings → Private) now picks Prism's agentic release when a 27B fits: the Q2_0 GGUF from `prism-ml/Ternary-Bonsai-2.5-27B-GGUF` at a pinned commit, checked by sha256, on stock llama.cpp b11556 or newer, with Bonsai 2's published sampling. Bonsai 2 stays selectable with `--model ternary-bonsai-2-27b`, and mlx and LM Studio keep setting it up until a 2.5 build is pinned for them.
- **The T3 message box shows the local/cloud split and the context ring again.** The layout introduced in 0.8.59 drew only the model picker, which dropped the Hybrid split bar ("97% on this Mac") and the context ring the classic toolbar shows. Both are back beside the model picker.
- **Automatic compaction makes room without a model call when it can.** It first drops the model's thinking from turns before the latest message (the full history is archived first); when that frees a quarter of the thread, no summary is written. A summary, when needed, is asked for with thinking off: on a laptop, Bonsai summarizing at full thinking took minutes per request and ran past the deadline. A failed summary's fallback also starts from the copy without earlier thinking, and the notice says which room was freed.
- **Bonsai's thinking does what the picker says.** It starts On, which is what its chat template does when nothing is sent, and the picker now reads On instead of a placeholder Off. Picking Off now sends the template's off switch (`chat_template_kwargs.enable_thinking: false`); before, a Bonsai on llama.cpp kept thinking at its highest effort with Off showing. A default saved from the picker applies to new tasks without a restart, and a task's own choice wins over it.
- **Private mode keeps a run's inputs read-only under the `accept-all` default.** Commands there already ran in the sandbox, which refuses to change an input. Now a file tool's write to an input (WriteFile, FileEditTool and the other single-file writers) asks first instead of overwriting the original; approving releases that file. Cloud, Hybrid and an explicit `auto` behave as before.
- **A Hybrid lead keeps its turn when it opens several private inputs at once.** Same-tool policy refusals now count once per model round: five reads refused together were one attempt, not five, so the lead gets a round to hand the work to a local agent. A lead that asks again after each refusal is still stopped after five rounds.
- **A lone `=======` is not a merge conflict.** Result checks report conflict markers only when a `<<<<<<<` or `>>>>>>>` line is present, so a separator in an HTML report, a CSV or a docstring heading no longer fails a run.
- **Xerxes asks before escalating to the cloud.** When the cascade or a local model wants a cloud advisor, a card asks first: Send to cloud, Allow for this task, or Keep it local. It is the one question for both paths: the cascade's own consult used to go out unasked, and in `auto` mode AskAdvisor's separate tool approval is gone. Runs that cannot ask keep the work local. `runtime.escalation.ask_before_cloud: false` (or `XERXES_ESCALATION_ASK=0`) turns it off.
- **Private mode refuses external agents.** Claude Code, Codex, Antigravity and custom `/acp` agents run their own model calls outside Xerxes, so fully local mode refuses them before they start.

## 0.10.8 — 2026-12-24

- **CuaDriver installs automatically.** On macOS, Xerxes now installs CuaDriver when its runtime starts, from the terminal, Desktop or VS Code. It checks the download's checksum and signature, and turns off usage reporting and update checks. Run `xerxes install --cua-driver` to retry, or set `XERXES_AUTO_INSTALL_CUA_DRIVER=0` to stop it.
- **One way to control the screen.** Agents use only CuaDriver. The built-in screenshot backend and the `computer_use_backend` and `computer_use_jpeg_quality` settings are gone. If CuaDriver is not ready, agents say why.
- **Permissions belong to CuaDriver.** Turn on Accessibility and Screen Recording for CuaDriver once, and they apply in every Xerxes app. Xerxes checks them every time it starts and opens a guide until both are on. Settings → macOS permissions shows CuaDriver's status.
- **A clearer permission setup in Desktop.** A small Xerxes window now walks you through the two switches and ticks each one off as you turn it on. It replaces CuaDriver's own window while the app is running. Settings → macOS permissions is regrouped, with one status and one button per row.
- **Safer screen control.** Setup leaves agent access off by default. The Desktop connection that started a turn can now confirm its actions, and turning off Screen control cancels pending confirmations. Xerxes rechecks consent before each driver call.
- **More reliable app captures.** Xerxes recovers from an idle driver disconnect and certain unresolved Safari windows. It checks the selected window again before sending input and refuses empty captures.
- **Background first, foreground when needed.** Xerxes tries to work in the background. If an action needs focus, Xerxes can bring the intended window forward. It checks the target again and never repeats input that might already have landed.
- **Less repeated scrolling.** Xerxes detects unchanged views and back-and-forth scrolling. Agents can read long accessibility text in pages without moving the document.
- **Clearer results for clicks and typing.** Input that was sent is no longer reported as a failure when its effect can't be confirmed. The capture returned after an action can be used for the next one.
- **Text-only model servers.** When an OpenAI-compatible server says its model can't read images, Xerxes sends a note in place of each image on both Chat Completions and Responses requests.
- **Context limits for pinned models.** The context meter and automatic compaction now use the selected model's own window, even when the provider reports it only after the first reply. This avoids compacting long chats early because the workspace default has a smaller window.
- **Private routing during compaction.** Mid-turn summaries use the same provider and outbound checks as the active request. A turn routed to a local model no longer falls back to the session's cloud provider for its summary.

## 0.10.7 — 2026-12-22

- **Screen control on macOS.** Fixed screenshots that failed in 0.10.6 with "Cannot establish native window state" when CuaDriver is not installed.
- **Reading an app's controls.** The built-in macOS backend finds app windows again and names icon buttons by their description. These labels are read-only.
- **Clearer capture results.** Screenshots from the built-in backend no longer claim that no elements were detected. Accessibility captures without an app now say to pass one instead of returning an empty 0x0 result.
- **Images with Ollama.** Attached images and screenshots now reach models on the native Ollama API as images instead of text.

## 0.10.6 — 2026-12-22

- **Superagent Home.** Superagent opens on a new Home view that lists what needs you, what is running, what is new and what runs next. The page now says Superagent instead of XERXES.
- **Satraps, Inbox, Watches and Jobs.** Items are cards grouped side by side, with a short preview. Open one in place for its details and actions. You can retire a Satrap or remove a watch after confirming, and empty pages offer templates to start from.
- **Quieter Superagent chat.** Steps fold into a plain line. Actions Autopilot runs by itself appear as one line in the thread and no longer count as waiting for you. Model, safety and connection settings share one **Controls** button.
- **Ask Artemis.** Open a small command bar from **File → Ask Artemis…** or with a shortcut you choose in **Settings → Voice**. Check what is running, waiting or failed, open a task, find a setting or send a request to Superagent.
- **Screenshots you review first.** When you ask Artemis to look at your screen, choose a window, region or display and review the screenshot before it is shared with the model.
- **Thread details.** The details card shows pull requests, changes against the base branch, related threads, context use, and CPU, memory and disk use on the machine running the thread. Pull requests need a signed-in GitHub CLI.
- **Changes view.** Diffs show syntax colors, highlight the words that changed, keep the indent of wrapped lines and replace raw Git headers with a count of unchanged lines. Files take one line each with a status letter, so more fit on screen.
- **Snapshot and worktree diffs.** Fixed diff previews on Desktop that failed with "Buffer is not defined".
- **Learn from a task.** On Desktop, turn the last completed task in a private chat into a draft skill. Drafts use placeholders instead of your inputs and results, and nothing becomes active until you approve it. You can also use `/xerxes learn <skill-name>`.
- **Stricter screen control.** Native screen control follows the same off-by-default switch as Superagent. Each action asks for a fresh approval that shows its exact arguments, unless you turned on autonomous control. Xerxes also checks that it has the right app and window before it acts.

## 0.10.5 — 2026-12-21

- **Desktop provider settings.** Provider cards now fit narrow settings panes. Account badges and SSH actions wrap onto additional lines so you can reach every button without scrolling sideways.
- **Voice preferences.** Uncustomized word lists follow the app defaults across updates. Your own spellings and intentionally empty lists stay as you saved them.

## 0.10.4 — 2026-12-18

- **Choose a harness per chat.** In the Desktop model picker, choose Lean or Full for the next turn. Your choice survives model changes and reopening the chat. It does not change permissions or the global default.
- **Tool discovery.** Both modes list the tools a model can load on demand. Full groups them by task, and Lean can put a directly requested tool in the first turn. Noninteractive Full runs tell the model up front when calls that need approval will be denied.
- **More reliable edits and checks.** An agent can use line anchors from a fresh read to edit repeated text. Stale anchors are rejected. Xerxes also detects repeated empty lookups and checks for evidence before accepting a claim that tests passed.
- **Clearer instruction boundaries.** Text in tool results and recalled memory cannot turn itself into a trusted harness reminder by copying its markup.
- **Desktop chat.** Start a new thread from the sidebar, retry the latest reply to a typed message, and reopen long sessions that were missing from history. The browser tab now follows workspace zoom and stays behind menus.
- **Hands-free voice on Mac.** Opt in to background wake, choose between “Hey Artemis” and “Hey Xerxes”, and mute or end calls by voice. Captions show what Xerxes heard. An explicit request can attach a screen capture when macOS allows it.
- **Superagent controls.** Review private memory in Settings, track work with a checklist, and confirm Update & Restart. Screen control starts off. Only the local owner can enable autonomous control, and turning screen control off clears that choice.
- **Developer tools.** The SWE benchmark includes 16 offline tests for tool use, recovery and verification. The macOS app bundles FFmpeg and ffprobe.

- **No more repeated questions.** Within the same piece of work, Xerxes answers a question you already settled from your earlier reply. A new message, schedule or agent-started turn asks you again. It refuses “should I continue?” without showing it. After two questions in a row with no other work between them, further questions wait for the next turn. Permission requests are unchanged.
- **Tools come back after plan mode.** Leaving plan mode kept the plan-only tool list for the rest of the turn, so the agent could not edit files or run commands and looped instead. The full list now returns at once. With Codex models, searching for a tool no longer hides it.
- **Stuck turns stop.** A tool search says when nothing new was loaded and names the tools already available. A turn that keeps searching, or repeats the same lookups with the same results, ends with a clear message.
- **Autopilot shows Off, Watch only or Auto.** The XERXES page highlighted **Auto** while Autopilot was off. It now shows what is really on, choosing a mode turns Autopilot on, and the page updates when a setting expires or changes in another window.
- **Desktop XERXES attachments.** Paste, pick or drop images and videos into the local prompt. Send them on their own, queue them or steer the current turn.
- **Superagent activity in place.** Steps now appear in the thread where they started, folded into a short "N steps" row you can open. The status line at the bottom shows only what XERXES is doing now. A follow-up sent while a tool runs no longer pushes earlier steps below it.
- **Clearer failures.** Failed or blocked actions, unknown outcomes and model timeouts show as one line with the reason, such as **Model timed out**. Open the line to see the command and the full message. A successful action after a failure now stays below it.
- **One entry per Autopilot action.** Autopilot receipts in the shared thread link to their action, so each action appears once, at the time it ran.
- **Model timeouts.** The timeout message gives the real limit, such as "timed out after 180 s", instead of "Infinity seconds".
- **Reading earlier activity.** Opening an earlier group of steps no longer scrolls you back to the bottom while XERXES works.
- **Labels.** Steps and errors say "Satrap" instead of "Dot". Scripts that start with `echo`, `cd` or a variable show as **Running a workspace script**.
- **Mobile.** The XERXES tab groups steps in the thread the same way.
- **On-device Parakeet dictation.** **Settings → Voice** can download an English speech model that runs locally, with live words in the prompt. Apple Speech stays the default on Mac.
- **Dictation endings.** Recording continues briefly after you finish, so the last word is not cut off.

## 0.10.3 — 2026-12-14

- **Models and workspaces.** Search across configured providers in **All models**, or filter by provider. Click the workspace name in the new thread heading to switch projects and keep your draft.
- **Image attachments.** Large screenshots load on demand in their original order. If a thumbnail fails to load, retry it from the message.
- **Conversation history.** Jump to earlier messages, preview replies and bookmark turns in chat and Superagent. Restored replies no longer repeat streamed text.
- **Follow-ups and approvals.** Follow-ups appear once, in full, with a delivery status while queued. Superagent groups completed approvals with the work they belong to and keeps pending decisions visible.
- **Superagent dictation.** The microphone, animated recording outline and send controls now match chat.
- **HTML previews.** Local HTML files open in an isolated offline preview with JavaScript and local images. Switch to **Static preview** to turn scripts off.

## 0.10.2 — 2026-12-14

- **Question recovery.** Xerxes checks reply access automatically. If an older connection owns the question, **Recover turn…** lets you stop that turn or ask for a fresh question without replaying your earlier answer.
- **Superagent handoff.** With Autopilot off, a configured local Superagent can answer routine questions from private native desktop tasks. If it needs your judgment or takes longer than 45 seconds, the question comes back to you. Screen access, permissions, plan approvals and external ACP questions stay with you.
- **Desktop navigation.** Switch workspaces from the thread header or the composer. The sidebar moves inactive, unpinned threads into Settled and brings them back when work resumes.
- **Notifications and approvals.** Desktop alerts distinguish replies, requests for input and failures. The animated outline now marks decisions waiting for you. ACP forms, link consent and plan reviews keep their own response controls.
- **Agent worktrees.** Xerxes checks the Git directory and base commit before writing a worktree record.

## 0.10.1 — 2026-12-13

- **Immortals tabs.** Overview, Board, Members and Graph now show only the selected view in the side panel. Expanding the panel still lets you see the board and members side by side.
- **Worker inspection.** Opening a worker gives the inspector the full panel. Switching tabs hides inactive controls and preserves drafts and scroll positions.
- **Worker status.** Resuming a worker clears its previous error immediately. A new failure still appears on the board.

## 0.10.0 — 2026-12-13

- **Architecture consolidation & 10x–150x performance overhaul.** Cut total repository code by 46.8% (`830,252 → 441,967` LOC; `-49.5%` production source) with zero feature loss while delivering `11x–150x` speedups across CLI startup (`cli.ts` import `150x`, `--version` `46x` cold), daemon startup (`27x`), transcript appends (`34x`), Desktop stream batching (`35x`), incremental markdown rendering (`34x`), full-turn context assembly (`12x`), and parallelized typechecking (`15x` warm), alongside `-47.8%` peak RSS.
- **Desktop voice dictation & Apple Speech live capture.** Added tap-or-hold voice dictation (**⌘⇧D** / **Ctrl+Shift+D**) with live audio edge feedback, **Settings → Voice** input/language controls, local spelling corrections and optional English filler removal, on-device Apple Speech live transcription on macOS 26+, and explicit opt-in OpenAI-compatible transcription provider support.
- **Antigravity opt-in install & non-affiliation compliance.** Made Google Antigravity CLI (`agy`) strictly opt-in in the installer (`--with-agy` / `xerxes install --agy`) with Terms-of-Service notice, added trademark and non-affiliation disclaimers across the README and Desktop app, and expanded opt-in and terms-compliance test coverage.

## 0.9.4 — 2026-12-12

- **Agent usage.** The Desktop Usage panel separates account limits, conversation context and model spending. See how much of each reported allowance remains and when it resets for Codex, Claude Code and Antigravity. Antigravity refreshes while the Overview is visible.
- **Branch switching.** Search, create and switch local branches from a new thread or the thread details menu. Changes uses the same branch picker. Git reports conflicts without discarding local work.
- **Codex ACP.** The picker keeps the models your CLI reports, including 6.3 Astra when available, and shows the supported thinking levels for each model. Switching between Default and Plan keeps the model selection intact.

## 0.9.3 — 2026-12-12

- **Codex models and Plan mode.** The Codex ACP adapter can use the installed Codex CLI to discover newer models such as 6.3 Astra when the account offers them. An explicit `CODEX_PATH` still takes priority. The Desktop model picker puts Default and Plan side by side and keeps the model list available when switching models.
- **Changes and file previews.** Files and History have separate views. The source and diff preview starts closed, opens when you select a file, and can be resized or closed without leaving Changes.
- **Workspace and Supervisor.** Agents, Skills and Schedules have clearer ways to get started and filter long lists. Supervisor groups updates in the Inbox, separates watches from memory, and avoids repeating job descriptions. Side questions group tool activity so the reply stays readable while the main task continues.
- **Navigation and accessibility.** Desktop search drops stale results, dialogs return focus to their trigger, and menu and tab controls support the keyboard. VS Code history and settings, mobile task sheets and narrow terminal pickers handle limited space more consistently.

## 0.9.2 — 2026-12-11

- **Xerxes Is Now the Pure-Black Theme; the Old Built-In Look Is Obsidian.** The two colour themes traded names: `xerxes` (the default on a fresh install) is the pure-black palette with cobalt accents, and `obsidian` is the renderer's built-in lapis-ink stylesheet colours (`palettes.ts`, `Overlays.tsx`, `backdrop.ts`, `vscodeAppearanceShared.ts`, `buildVscode.ts`). The Desktop choice moves to a new storage key so a saved choice carries over by look (the old Obsidian and the old default both land on Xerxes); in VS Code `xerxes.colorTheme` now defaults to `xerxes` and `obsidian` follows the editor's colours, so an explicit value of either name flips. The default theme's greys, link/working blue and failure red are tuned to read at WCAG AA on its own cards and selected rows, the Obsidian preview card shows its own colours, and an explicit no-palette `applyBackdrop` call is no longer overridden by the stored default.
- **Desktop Motion, Detail & Settings Polish.** Adds a motion layer to Vibes (`@starting-style` entrances, spring easings, cross-faded Style/Theme switches via `withAppearanceTransition`, scroll-edge fades on the thread list, all disabled under reduced motion) and refines Immortals, Activity, Git, Learned, Supervisor lists, Hub pairing, macOS permissions, Settings pages, the update prompt, rename, approval and output-preview cards (`vibes.css`, `neo.css`, `atelier.css`, `DesktopPanels.tsx`, `HubPhonePanel.tsx`, `MacPermissionsPanel.tsx`, `SearchPanel.tsx`).
- **Xerxes Theme: Ambient Top Light on Home.** On pure black the Home glow started only under the header, leaving the title bar, header and sidebar top as one flat slab above it. While Home is showing, the window body now carries a soft cobalt light from the top edge (a fainter violet one over the sidebar corner and a lit line along the edge), the sidebar and header are transparent over it so it is continuous, and the header has one slow highlight that pauses when the window is unfocused, hidden or motion is reduced (`vibes.css`). Inside a conversation the window stays flat black. Settings gets a lit top bar. Light mode uses a much fainter version; custom backgrounds, Neo, VS Code and every other theme are unchanged.
- **Small Desktop Fixes.** The Immortals panel opens wide enough for its Graph tab (`layout.tsx`); the command palette can switch light, dark and system themes; session search no longer shows its error twice; scheduled jobs clamp long unnamed headings and dim paused jobs; the Setup checklist uses the shared green tick; the transcript keeps a keyboard focus mark; and selected-thread meta text meets AA contrast in light mode.

## 0.9.1 — 2026-12-10

- **Desktop Second-Pass Redesign & Persian Superagent Naming.** Refines Desktop Home, task navigation, workspace headers, Views, Settings navigation, and decision access across Vibes and Neo styles (`App.tsx`, `T3Sidebar.tsx`, `DesktopPanels.tsx`, `Overlays.tsx`, `RightPanelLauncher.tsx`, `SupervisorPage.tsx`, `SuperagentPanels.tsx`, `vibes.css`, `app.css`, `atelier.css`, `layout.css`); fixes the rewind/session-navigation race so stale results cannot restore text into another conversation; and updates child Superagent naming and Inbox artifact previews.
- **Zstd-3 Framed Transcript Storage & Storage Hygiene (`6x` smaller sessions).** Introduces RFC 8878 skippable-header Zstd-3 transcript compression (`zstdTranscriptCodec.ts`, `daemonTranscript.ts`, `metadataSidecar.ts`, `archiveHistory.ts`, `compactionRunner.ts`, `sessionExport.ts`) with lossless `tool_executions`/`thinking_content` deduplication and automatic post-boot storage compaction (`storageHygiene.ts`, `zstdStorageCompaction.test.ts`).
- **Session Continuity Across Leave, Switch & Resume + Harness Runtime Fixes.** Preserves running subagents, workflows, pending interactive interactions, and restart-resume markers across session switches and reconnects (`turnRunner.ts`, `runtime.ts`, `server.ts`, `cli.ts`, `agentOps.ts`, `workflow.ts`, `workflowScript.ts`, `useSessionLifecycle.ts`, `sessionContinuityResume.test.ts`); clears stale `context_calibration` on compaction, adds compaction no-op/cooldown hysteresis (`loop.ts`, `compactionAgent.ts`), fixes plan-mode auto permissions and final todo-step completion (`harnessRuntimeFixes.test.ts`), and enables safe global read-only file previews (`filePreview.ts`, `agyBrainBridge.ts`, `FilePreview.tsx`).
- **Real OS Notifications for CLI & macOS Desktop + OpenTUI AGY-Parity Polish.** Adds native terminal notifications (OSC 777/99/9 + `osascript` fallback + `/notify`, `terminalNotify.ts`) and macOS Desktop notification permission diagnostics (`macosNotifyStatus.ts`, `notify.ts`, `ipc.ts`); adds full multi-step Todo rendering, clean `Conversation compacted` dividers, auto-attached pasted/dropped images with AGY-style `▸ 1 image (244 KB)` display (`imageAttachment.ts`, `clipboardPaste.ts`, `useComposerState.ts`, `messageLine.tsx`, `appLayout.tsx`), single-line streaming `Thinking…` deduplication, and AGY-blue highlights across markdown inline code, shimmer spinners, and active pickers (`syntax.ts`, `liveness.ts`, `completionMenu.tsx`, `pickerChrome.tsx`, `dialogChrome.tsx`).

## 0.9.0 — 2026-12-09

- **Daemon Memory, Storage & Process Lifecycle Hardening (+ 4,010-assertion property test suite).** Eliminates multi-gigabyte daemon RAM/swap spikes and zombie build-scoped processes across the entire runtime: adds automatic idle shutdown (`idleExitMs`) and same-install sibling reaping (`reapSupersededBuildScopedDaemons`) for build-scoped fallback daemons (`paths.ts`, `gatewayClient.ts`, `server.ts`, `cli.ts`); adds dirty-tracked sequential `flushSessions()` with per-session targeting (`onlySessionKey`) and a header-only `DaemonTranscriptStore.save()` fast path (`readPersistedHeader`) so matching-generation saves perform zero full-file reads/parses and untouched idle sessions perform zero disk rewrites; compacts and deduplicates `tool_executions` diffs (`compactPersistedToolExecution`, trimming unchanged full-file prefix/suffix lines and eliminating 2x `diff`/`diffs` duplication) while capping in-memory `toolExecutions` (<=200) and `thinkingContent` (<=32) and fixing `recordInflightTrail` O(N²) string copying and whitespace stripping; adds unattached idle-session eviction (`idleSessionEvictMs`) with gentle GC reclaim; and adds bounded `RunHistory.pruneCompleted()` SQLite retention (`runHistory.ts`), all locked down by `daemonMemoryAndLifecycleProperty.test.ts`.
- **Runtime & Desktop Performance Optimizations (+ 6,370-assertion property test suite).** Eliminates hot-path token-counting, markdown highlighting, session block projection, connection-lease, and SQLite/JSON serialization bottlenecks (`tokenCounter.ts`, `windowUsage.ts`, `codeHighlight.ts`, `markdown.tsx`, `richMarkdown.tsx`, `blocks.ts`, `connectionLease.ts`, `store.ts`, `buildDesktop.ts`), verified by `perfOptimizationsProperty.test.tsx`.
- **Local-First Mac Superagent & Remote Session Federation + OpenTUI Background Dock.** Routes Desktop Supervisor seamlessly to the local Mac Superagent even while viewing a remote SSH workspace (preserving local Mac history, models, and remote session control via `superagent.federation`, `localSuperagentClient.ts`, `SuperagentPanels.tsx`, `bridgeApi.ts`), fixes Local Superagent `provider_list` / `provider_models` discovery and `xhigh` thinking effort, and adds the live running background status dock to OpenTUI (`backgroundDock.ts`, `appChrome.tsx`, `appLayout.tsx`).
- **Full Cross-Surface Paseo Design Polish (Desktop, VS Code & Mobile PWA).** Fixes the XERXES Supervisor modal (`SupervisorControls.tsx`, `ModelChooser.tsx`, `vibes.css`) — left-rail tab clipping/centering, sticky `XERXES / <Tab>` topbar chrome, unscoped `.xlist` cascade collisions, `Safety` (`Owner controls`) Paseo card & aligned 2-column budget fields, Light-Mode `.supervisor__badge` contrast, `FirstRunSetup` and `Shortcuts` modal polish (plus top-right close button & `ImportChatModal` `Escape` handler), `.appbanner` docking below the workspace header, calm text-input focus states, VS Code narrow-pane rules (`vscode.css`), and monochrome neutral-grey Mobile PWA controls (`mobile.css`), locked down by `desktopCssDesignFixes.test.ts`.

## 0.8.73 — 2026-12-08

- **Local-First Superagent & Dot-Class Autonomous OS (`/superagent` cockpit, 71 tools).** Embeds a local-first Superagent inside the Bun daemon (`localSuperagent.ts` + `local-superagent.sqlite`) alongside Hub Supervisor with unified CLI 2-pane `ModelPicker`, `/effort`, `/autopilot`, `/safety`, `/local` & `/hub` mode switching, and live OpenTUI collapsed tool status rows + `<SuperagentSessionRoster />`. Adds **71 supervisor tools** across live senses (`machine_health` for Apple Silicon/NVIDIA/ROCm/TPU, `workspace_diff`, `workspace_artifacts`, `workspace_glob`, `runtime_inventory`, `swarm_inspect`, zero-config `web_search`, SSRF-safe `web_fetch`, public `github_read`, CDP `browser_action`), direct actuators & orchestration (`workspace_write`, `workspace_edit`, guarded `workspace_run`, `swarm_launch`, `swarm_post`, `task_start` supporting `xerxes`/`claude-code`/`codex`/local owner-only plain-prompt `antigravity` per Antigravity §6 Terms, production Tier-D `createProductionRiskHost`, `channel_list`/`channel_send`, owner-only `CapabilityEnvelopes`), and **Dot-Class autonomy**: self-spawning persistent child Superagents ("Dots") with isolated `<UNTRUSTED_DATA>`-fenced memory, cron wakes, depth-2 / 10-Dot caps, and `[SILENT_NOOP]` quiet wake suppression (`dot_spawn`, `dot_list`, `dot_control`, `dot_memory`, `dot_message`); zero-cost SHA-256 external World Watchers (`watch_create`, `watch_list`, `watch_control` for `github`/`web`/`webhook` with lazy timers); proactive Inbox, executive briefings, and zero-LLM post-turn preference auto-distillation (`inbox_post`, `briefing_generate`); and a 6-tab Multi-Dot OpenTUI `/superagent` cockpit (`Chat`, `Agents`, `Jobs`, `Memory & Watches`, `Inbox`, `Fleet`, plus `/agent <name|main>` switching).
- **OpenTUI & Daemon reliability fixes.** Fixes sticky `✓ approved (session)` / `denied` permission outcome badges via 3s transient TTL pruning (`turnController.ts`, `turnStore.ts`), improves image preparation (`preparedImage.ts`, `imagePrep.ts`), fixes queued trailing-assistant ordering in `runner.ts`, threads `AbortSignal` into `superagent.cancel`, and wires live local workspace events (`job_review`, `task_idle`) into Superagent auto-wakes.

## 0.8.72 — 2026-12-07

- **Unified `Claude-ACP`, `AGY-ACP`, and `Codex-ACP` discovery, interactive setup/sign-in, and live model picking directly inside OpenTUI `/model` (`ModelPicker`).** Queries `acp.agents` on mount and lists `Claude-ACP`, `AGY-ACP`, and `Codex-ACP` (plus any custom external ACP agents) right alongside native provider profiles in STEP 1 with clear muted-grey `○` (`acp · disabled` / `acp · install`), `acp · sign in`, and emerald `● active` states. Entering an ACP entry in STEP 2 connects via `acp.connect`, fetches live models via `acp.catalog`, switches models via `acp.set_model`, supports in-place interactive sign-in via `acp.login` (`start`/`status`/`submit`/`cancel` with URL + code submission) and `acp.authenticate`, displays clear CLI install hints with `R` live re-check when a binary is missing, provides a `Disconnect ACP` action, and automatically calls `acp.disconnect` when switching back to a native provider model (strictly v35 RPC-only, with typed `acpLogin` support in `GatewayClient`).
- **Fix `/immortals` Turn-1 & mid-turn board-tool unlock, anti-busy-poll guard on `swarm{action:"status"}`, and actionable misrouted-action errors.** Unlocks `post_message`, `read_board`, and `swarm_wait` immediately on Turn 1 of `/immortals` (via `isCoordinatorActivated()` on `SwarmToolHost`) and dynamically mid-turn after the first `swarm{action:"add"}` via `runTurn` `refreshTools`, eliminating `read_board was not configured for this turn` deadlocks; adds an event-driven anti-busy-poll guard in `swarmTools.ts` that transparently parks on `waitForBoard` when `coordinator` repeats unchanged `swarm{action:"status"}` polls while workers are still `working` (preserving immediate return when idle); and returns actionable top-level tool hints for misrouted `swarm{action:"wait"|"read"|"post"}` calls.
- **First-class `/effort` alias for `/reasoning`.** Registers `effort` alongside `thinking` as an alias for `reasoning` across OpenTUI (`session.ts` opening `ReasoningPicker` or setting effort + `useCompletion.ts` suggesting `/effort` on `/eff`), the bridge command catalog (`commands.ts`), and the daemon slash router (`server.ts`).

## 0.8.71 — 2026-12-06

- **OpenTUI `agy`-parity visual overhaul, borderless Slot-1 drawers & full-screen Slot-2 canvases.** Redesigns OpenTUI around a calm, borderless Nocturne chrome with flush top-left `StartupWelcome` typography, unified Braille spinner + saturated sky-blue ping-pong shimmer beam across active status indicators, amber/emerald status dots and live Swarm preview in `ComposerLiveDock`, top/bottom hairlines, and smoother `MacOSScrollAccel` + `stickyScroll` + `React.memo` transcript scrolling. Converts compact Slot-1 drawers (`Conversations` `/resume` with empty unstarted idle chats filtered out, `/model`, `/reasoning`, `/copy`, `/machine`, and content-sized `Side Question` `/btw`) to transparent inline drawers (`maxHeight <= 16`) with unified `Keyboard:` footers and placeholder-safe search inputs; promotes `/capabilities` (`/features`), `/usage` (redesigned 2-pane dashboard without dot leaders, sanitized JSON errors, and disambiguated 30-day model spend), `F6` Agents, `/activity`, `/mcp`, `/lsp`, `/config`, `/custom-agents`, `/presets`, `/schedules`, `/monitors`, `/runs`, `/snapshots`, `/workspaces`, and `/help` to full-screen opaque borderless Slot-2 canvases; introduces `/artifacts` (`/artifact` alias) for session & goal artifacts over v35 `artifacts.*` RPCs; upgrades shared `StyledMarkdownDoc` to native OpenTUI `<markdown>` (box-drawn tables, syntax-highlighted fenced code blocks, and round `•` bullets); and adds high-resolution 2×2 Quadrant-Block Persian Simurgh pixel sprites in Immortals Board and `F6` Agents.
- **Daemon & runtime fixes: `/btw` routing, `/immortals` end-to-end activation, `/chat/completions` fallback & clean transcript replay.** Fixes `/btw` side-question routing for `claude-code/*`, `cc/*`, `codex/*`, and session-pinned provider profiles alongside automatic `ResponsesApiClient` fallback to `/chat/completions` on `404`/`405`/`501` endpoints; wires `/immortals <task>` cleanly across idle turns, Goal (`objective`) mode, and mid-turn steering (preserving the authored prompt and injecting the coordinator directive); strips harness-injected `<turn-context>` envelopes from client transcript/replay projection while preserving LLM prompt-cache history verbatim; fixes `todo-reattach` (`xerxes_todos_v1`) clear vs restart persistence; and deduplicates slash skill completions with trailing whitespace.
- **Tool safety, working-set tracking & bundled skills hardening.** Expands `sweWorkingSet` file-mutation tracking (`find_and_replace`, `copy_file`, `generate_image`), tightens `dataBoundary`, `permissions`, `runSafety`, `resultChecks`, and `toolRegistry` hints and guards, and updates bundled skills (`research-paper-writing`, `llm-wiki`, `subagent-driven-development`, `test-driven-development`, `writing-plans`, `requesting-code-review`, `popular-web-designs`, and `github-*`).

## 0.8.70 — 2026-12-04

- **Preserve org-namespaced model IDs across NVIDIA NIM, gateways, and OpenAI-compatible profiles.** Fixes `providerModel()` (`providerRegistry.ts`) stripping upstream vendor prefixes such as `nvidia/` from `nvidia/nemotron-3.5-super-vl-120b-a12b` (which caused `404 page not found` against NVIDIA NIM and other namespaced OpenAI-compatible hosts) while still stripping Xerxes's own routing prefixes (`openai/`, `codex/`, `claude-code/`, `kimi/`, and outer gateway prefixes like `openrouter/` or `nvidia/meta/...`).
- **Fix Codex WebSocket URL derivation, SSE zstd fallback, and custom-host `openai-codex` isolation.** Fixes `resolveCodexWebSocketUrl()` (`codexWebSocket.ts`) dropping `/responses` on `/codex` URLs (`https://chatgpt.com/backend-api/codex` → `wss://chatgpt.com/backend-api/codex/responses`); gates `content-encoding: zstd` in `streamCodexSse()` (`client.ts`) to ChatGPT's Codex origin with automatic one-shot uncompressed retry and per-origin caching if a host/proxy rejects zstd (`415` or `400 invalid_json`); avoids double-appending `/responses` or `/chat/completions`; and guards custom-host or keyed `openai-codex` profiles in `createLlmClient()` and `DaemonServer` so they never send ChatGPT OAuth tokens or Codex-only WS/zstd framing to third-party endpoints and instead use plain-JSON Responses API + `/models` discovery.
- **Per-profile `responses_api` setting across runtime, daemon, SSH sync, and Desktop Settings.** Persists optional `responses_api` on `ProviderProfile` (`profiles.ts`, `profileSessionOptions.ts`, `runtimeConnection.ts`, `agentProvider.ts`, `cli.ts`, `server.ts`, `profileSync.ts`, `PROTOCOL.md`) and adds a **Use Responses API** switch under **Customized settings** in Desktop's `ProviderForm` (`Overlays.tsx`, `store.ts`, `types.ts`) so OpenAI-compatible profiles can target `/responses` directly.

## 0.8.69 — 2026-12-02

- **Desktop & VS Code Paseo-aligned UI, typography, iconography & layout overhaul.** Introduces the `docs/design.md` tonal design system (including `Paseo` and `Zinc` colour themes), defaults fresh installs to `13px` (`M`) with a clean 2-font system (removing Didot serif), flattens card-in-card cages and decorative chips, aligns Markdown links to palette tokens, removes the oversized Agents hero banner, fixes Neo sidebar header clipping and left group indentation, and unifies chrome iconography on crisp `1.55px` stroke `T3Icon` primitives (replacing heavy filled icons and updating the Activity gauge icon).
- **Redesigned Activity inspector, grouped right-panel launcher & full-height composer step cap.** Replaces boxed Activity KPI tiles with a quiet typographic stream (borderless `2px` context meter, inline expandable `Turns · Steps · Cache` vitals omitting `0s` timings, aligned `Working <clock>` + right-anchored `Stop` with no stray status dot, quiet To-dos without solid green check circles or strikethroughs, and session cards ordered strictly above Workflows, Agents, and executed background tasks); groups the Right Panel Launcher and `+` rail menu into `Workspace`, `Orchestration`, and `Artifacts & runtime`; docks the composer task/goal cap seamlessly onto the Vibes composer with non-scrolling full-height step checklists and no ring behind the active 4-dot spinner; and simplifies VS Code's title bar to keep secondary actions in the overflow menu.
- **Supervisor (`XERXES`) page & modal model chooser polish.** Removes the permanent inline `XERXES model` card that sat on top of Supervisor logs/conversation (opening the **Model** tab in `SupervisorControls` on click instead, with a clean centered empty state when there are no messages yet); rebuilds `ModelChooser` as a calm progressive 4-step picker with online-first sorting, humanized machine health (`Needs attention`, `Offline` via `healthText()`), accurate unreachable-machine copy, and flush-left `ListChoice` rows with right-aligned checkmarks; drops inactive gray dots from `Off`/`Safety` toolbar pills; and softens `Needs attention` event rows.
- **Fix duplicate user & thinking bubbles on mid-turn Desktop reattach.** Replaces the fixed `.slice(-8)` lookback in `applyInflightTurn()` (`store.ts`) with active-turn anchoring via shared tool IDs so reattaching mid-turn after `>8` tool/thinking blocks never duplicates the user prompt or thinking blocks while preserving identical-text consecutive turns.

## 0.8.68 — 2026-11-30

- **VS Code Extension visual parity, full Appearance settings, Artifacts & workspace panels, and live unfocused spinners.** Brings Xerxes Desktop's Vibes and Neo look cleanly into VS Code narrow sidebars (`320px+`) and wide editor tabs with zero horizontal clipping: fixes `SettingsModal` flex overflow and adds a scroll-spied quick-jump bar; enables the unified Vibes rounded-2xl composer with `T3ModelPicker` and compact Ask-aside icon; adds full persisted Appearance controls (`Style`, `Theme`, `Interface text size`, `Sidebar layout`, `UI scale`, `Session list density`, `Terminal font`, and all 23 Desktop `Colour theme`s, defaulting to `Vibes`, `System`, `S`, `Inbox`, `100%`, `Comfortable`, and `Obsidian`) synced live via VS Code `xerxes.*` settings while preserving High Contrast; adds direct **Artifacts** (including deep-linking inline `ArtifactCard`s with `← Back`) and a quick-launcher for all workspace panels (**Activity**, **Subagents**, **Immortals Board**, **Skills & tools**, **Agents**, **Scheduled jobs**, **Outputs**, **Snapshots**, **Background**, **Usage**, and **Side question**) across the header, title bar, and Command Palette; fixes frozen 4-dot `XerxesStatusMark`/`XerxesThinkingMark` spinners and elapsed clocks when the VS Code editor owns focus (`pageVisibility.ts`, `vscode/ui/main.tsx`); removes loud blue focus outlines on non-HC themes and stops container dialogs from spotlighting the close button (`dialogFocus.ts`); switches `chat.js` to a classic defer IIFE bundle avoiding webview CORS module traps; fixes `Stream` / `CommandPalette` React hook ordering; and wires missing VS Code `PanelHost` bridge channels.
- **Zero-knowledge E2EE Mobile Remote Control (`xerxes rc` & Cloudflare Worker Relay) and Hub/AGY image upgrades.** Adds the zero-knowledge AES-256-GCM / ECDH P-256 relay (`relay/`, `hub/relay*`, `hub/rc.ts`, `client/relay*`), Mobile PWA desktop rail & diff sheets (`DesktopRail.tsx`, `DiffSheet.tsx`), Hub image attachment routing, and Antigravity brain bridge/image rendering updates.

## 0.8.67 — 2026-11-27

- **Fix near-invisible Immortals `SwarmGraph` edges on dark themes.** Raises Mentions edge stroke mix (`52%` → `82%`), broadcast stroke mix (`48%` → `68%`), arrowhead fills (`70%` → `92%` / `65%` → `78%`), dense ambient opacity (`.14` → `.62`), dimmed edge opacity (`.09` → `.26`), and dense/base/highlighted stroke widths & marker sizes (`atelier.css`, `SwarmGraph.tsx`), and boosts Map view connector visibility (`1.4px`/`.68` → `1.6px`/`.84`, using `--x-secondary` for awaiting-handoff connectors).

## 0.8.66 — 2026-11-26

- **Fix interactive HTML artifacts under Chromium CSP3 & eliminate full-document CSS/layout distortion.** Rewrites static inline HTML event handlers (`onclick`, `oninput`, `onchange`, `onsubmit`, etc.) and `javascript:` links (excluding `<script>`, `<style>`, `<textarea>`, `<title>`, and `<template>`) into externalized `data:text/javascript;base64,...` registrations; installs isolated in-memory `localStorage`/`sessionStorage` polyfills and a batched `MutationObserver` upgrader for dynamically injected `innerHTML` and cloned `<template>` handlers inside sandboxed `blob:` iframes (`WidgetFrame.tsx`); wraps injected widget tokens in `@layer xerxes-defaults` so author CSS always takes precedence and preserves native root `16px` (`rem`), `height: auto`, and `position: sticky` on full `<!doctype html>` documents; prevents iframe focus clicks from marking the host window unfocused/paused (`pageVisibility.ts`); decodes HTML entities (`&amp;`, `&mdash;`, etc.) in artifact titles across both renderer (`WidgetFrame.tsx`, `RailSections.tsx`, `ArtifactCard.tsx`) and `agyBrainBridge.ts`; strips redundant nested borders/headers inside inline `ArtifactCard` embeds and collapses the inline copy when opening in the right panel; and adds an opt-in `Run interactive` / `Static preview` toggle in `FilePreview.tsx` while keeping `sandbox=""` safe-by-default.

## 0.8.65 — 2026-11-26

- **Redesign Desktop `QuestionCard` (`Needs your input`) into a one-question-at-a-time stepper.** Replaces the tall stacked multi-question wall with a compact single-question wizard (`Question 1 of N`) featuring an integrated progress hairline, clickable step pills (`← ✓ 2 3 →`) with answered checkmarks, automatic advance on single-select option choice (staying on the final question for explicit `Submit ⌘↵` confirmation), active-step `1`–`9` keyboard shortcuts and `←` / `→` step navigation, inset option cards with clean emerald `Recommended` badges extracted from `(Recommended)` option labels (while preserving verbatim answer strings), and a dashed-to-solid unified-focus `Other` textarea row across Vibes, Neo, and the classic fallback.

## 0.8.64 — 2026-11-26

- **Fix `ImportChatModal` CSS cascade & layout clipping.** Adds `flex: none` to `.import-chat-modal__head`, `__tabs`, `__controls`, `__err`, and `__foot` and uses `flex-wrap: wrap` with fixed `30px` pills on `__tabs` so runtime filter tabs and brand icons never squash or clip vertically; adds `.import-chat-modal__search-input` to `#embedded-input-reset` so Vibes, Neo, and Atelier global input focus rules never draw a second border inside the search wrapper; and scopes all modal tokens cleanly across Vibes and Neo.
- **Fix Antigravity import/resume empty-shell eviction race (`saved conversation is missing`).** Pins importing sessions in `importingSessionIds` across `acpBridgeHost.connect(...)` and populates local transcript history, title, `imported_from`, and initial `acp_binding` before awaiting runtime connection so concurrent background probe disconnects can never evict the session before persistence; treats `metadata.imported_from` as durable history in `transcriptHasHistory`; falls back safely on non-existent transcript `cwd` paths; only applies model/thought overrides when advertised by the resumed runtime; and surfaces `openSession` failures inside `ImportChatModal` instead of closing onto a raw error screen.
- **Fix full-file external turn/step counting & filter Antigravity internal subagents.** Replaces 24 KB head-only turn counting with a fast chunked full-file JSONL scanner across Antigravity (using compact `transcript.jsonl` + max `step_index` step counts), Claude Code, and Codex so multi-thousand-step chats show exact turn and step counts instead of `1 turn`; skips Antigravity internal subagent directories (`SYSTEM_MESSAGE` / no `USER_EXPLICIT` prompt); unwraps double-JSON-encoded AGY tool args; and trims orphaned leading `tool` messages after message capping.

## 0.8.63 — 2026-11-26

- **Strict fail-closed session runtime & model pinning across restarts.** Recognizes saved external ACP bindings (`session.metadata.acp_binding`) across daemon restarts (`savedExternalAcpBinding`, `isExternalAcpSession`, `isAntigravitySession`); prevents forced `runtime.restart_if_idle` from stamping `turn_resume_after_restart` onto external ACP sessions while pinning `{ model, provider_profile }` on interrupted native turns; fails closed in `resumeTurnAfterRestart`, `autoCompactIfDue`, `compactSessionByKeyUnlocked`, and `submitTrackedTurn` so disconnected external ACP sessions never fall through to native Xerxes or another provider (such as `claude-code`) and never inject synthetic continuation/compaction prompts into Antigravity; restores the pinned `current_model` and `thought_level` on `acp.connect` and `store.reconnectSavedAcp()`; and pins `modelPinned = true` on started native sessions so default-setting sweeps never silently swap an active session's model.
- **Message Rewind (`session.rewind` RPC + Desktop UI).** Adds a serialized `session.rewind` daemon JSON-RPC method (documented in `PROTOCOL.md`) that truncates `session.messages` at any user message index, prunes dropped `toolExecutions` and `thinkingContent`, recalculates `turnCount`, clears restart/failed markers, and persists cleanly via transcript rewrite; threads `messageIndex` onto `user` transcript blocks; adds a Rewind (`undo`) hover button beside Copy on every `UserMessage` with a confirmation dialog (and optional restore-to-composer toggle); and adds a one-click **Rewind last turn** button in `FailedCard`.
- **Favorite Thinking Effort per model.** Persists per-model favorite thinking levels in Desktop `T3ModelPicker` (`xerxes.desktop.favoriteThinkingEfforts.v1`) with `★` toggles on every Thinking Level row, auto-applies the starred thinking level whenever that model is selected, and displays compact thinking badges on the `★ Favorites` rail.
- **First-class Codex ACP runtime (`id: 'codex'`).** Adds tiered Codex ACP discovery (`XERXES_CODEX_ACP_CMD` → native stdio `codex-acp` / `codex-agent-acp` → official `codex` CLI via `CodexExecJsonRunner` streaming `codex exec --json` / `codex exec resume`, reading defaults read-only from `$CODEX_HOME/config.toml`) and wires `codex` through `externalAgents.ts`, `acpBridgeHost.ts`, `gatewayTypes.ts`, Desktop `store.ts`, `AcpRuntimePicker.tsx`, and `T3ModelPicker.tsx`.
- **Cross-runtime read-only Chat & History Importer.** Introduces strictly read-only scanners and transcript loaders (`externalSessionImporter.ts`) for **Antigravity** (`~/.gemini/antigravity-cli/brain` & `~/.gemini/antigravity/brain` `transcript_full.jsonl`/`transcript.jsonl` + `task.md`), **Claude Code** (`~/.claude/projects/<proj>/<id>.jsonl`), and **Codex** (`~/.codex/state_5.sqlite` opened `{ readonly: true }` + `sessions/**/*.jsonl`), merged with live ACP `session/list` when connected; exposes `acp.importable_sessions` (read-only, queue-bypass) and `acp.import_session` (serialized) RPCs with `already_imported` tracking via `acp_binding.external_session_id`; and adds Desktop `ImportChatModal` accessible from the sidebar toolbar and model picker footer with runtime tabs, search, `All folders` / `This folder` filtering, and manual session UUID import.

## 0.8.62 — 2026-11-26

- **Always-on Desktop sidebar runtime logos, elapsed clocks, working status & Inbox machine labels.** Preserves lean `acp_binding` metadata (`agent_id`, `provider`, `transport`) in fast transcript listing headers and exposes `acp_provider` / `acp_agent_id` in `session.list`; extracts `provider`, `turnStartedAt` (`inflight.started_at`), `activeAt`, and `branch` across remote SSH probes (`remoteAttach.ts`, `contextNavigation.ts`) and Desktop store parsing (`ageOf()` / `epochMsOf()` now handle both epoch seconds and milliseconds); persists observed thread metadata (`xerxes.desktop.threadMeta.v1`) so Pinned, Inbox, and nested folder rows always display runtime brand icons, live ticking elapsed durations, explicit `acting` / `failed` / `idle` / `offline` states, cached offline pins, and direct remote Pin/Unpin controls even when unconnected; and displays `· <host>` on every Inbox card (pinned and unpinned, including active SSH hosts and `This Mac`) whenever multiple machines are configured.
- **Place tool runs above final assistant messages on history replay.** Updates `sessionHistoryActions()` (`historyPage.ts`), Desktop `historyBlocks()` (`history.ts`, covering legacy remote daemons too), and `blocksFromStoredMessages()` (`blocks.ts`) so flat single-message assistant turns render `thinking` → `tools` → final `agent` message instead of dangling tool summaries underneath the final reply, while preserving chronological order on multi-step turns.
- **Fix Antigravity blocking-tool `Steer now` (`⌘⏎`), late steer fallback & chronological mid-turn reattach.** Keeps `⏎` as non-destructive live steer on Antigravity while letting `⌘⏎` / `Steer now` interrupt actively blocking foreground tools (`turn.cancel` → 8s settle → `turn.submit`); falls back to durable queueing with an info notice instead of silently swallowing late rejections on 2nd+ concurrent live steers; adds a non-mutating chronological `messages` + `executions` snapshot to `session.inflight` (omitted on `history_limit: 0` polls) and replays it live in `applyInflightTurn()` (preserving `working` tools and keeping answered steers above their replies); and updates `RailStatus` `runningToolOf()` to track the latest active tool.

## 0.8.61 — 2026-11-26

- **Overhaul Desktop `QuestionCard` (`Needs your input`) layout & freeform `Other` input.** Restores and upgrades `.vq` styling lost in the `v0.8.52` stylesheet rewrite: replaces the narrow single-line `Other` `<input>` with a full-width, auto-wrapping `<textarea rows={1}>` (`flex: 1 1 auto; width: 100%; field-sizing: content`) and click-anywhere row focus so long custom answers never shift horizontally; replaces Markdown-indented `1.` / `2.` question titles with dedicated numbered step badges (`.vq__num`) inside clearly separated `.vq__q` headers and `.vq__item + .vq__item` dividers; adds cobalt selection highlighting and focus rails; and adds a live clickable footer status cue (`1 of 2 answered · Answer #1 to submit` → `✓ All 2 answered`) with automatic jump-to-unanswered-question on `Enter`.

## 0.8.60 — 2026-11-26

- **Fast SSH connections & instant same-host chat switching.** Introduces a ref-counted, host-keyed `SharedRemoteTunnelPool` (`src/desktop/main/remoteTunnelPool.ts`) so multiple views and folders on the same SSH host multiplex over a single `-o Compression=yes` SSH tunnel with single-flight open and reconnect coalescing; reuses idle same-host remote views in-place (`reuseIdle`) instead of spawning fresh `WebContentsView`s and redundant SSH handshakes; moves remote provider CLI checks to the background and short-circuits `ensureRemoteProviderClis` after 1 SSH round-trip when all CLIs are installed; caches session-scoped SSH host verification and throttles idle remote `session.list`/`session.active_list`/`acp.agents` polling; fixes false `Reconnecting…` banners on initial resume and makes `DaemonRpc.onData` line framing `O(N)`.
- **Daemon `initialize` & history wire budgeting.** Moves read-only git, workspace diff/preview, and `session.list` RPCs to `CONCURRENT_DISPATCH_METHODS` so large dirty repos never block chat switches; adds a 10s TTL on `initialize` skill scans, O(1) direct `stat` + `(mtime, size)` caching for `emitResumeRepairNotice`, direct `.git/HEAD` and linked-worktree pointer reads in `gitBranch`, and per-tool (64 KiB) + per-page (4 MiB) wire ceilings with re-anchored `before` cursors in `projectedHistoryPage`.
- **Full GitHub Flavored Markdown (GFM) across Desktop, VS Code & Mobile.** Adds styled GitHub Alerts (`[!NOTE]`, `[!TIP]`, `[!IMPORTANT]`, `[!WARNING]`, `[!CAUTION]`) in both multiline and inline-heading forms, depth-capped recursive block rendering inside blockquotes and alerts, `~~strikethrough~~`, `***bold italic***`, snake_case-safe word-boundary `__bold__`/`_italic_`, nested lists with `+` bullets and continuation lines, GFM table column alignments (`:---`, `:---:`, `---:`) and leading-pipe-optional tables, formatted link labels, and hard line breaks.
- **Accurate `run_workflow` activity & failure reporting.** Settles synchronous `run_workflow` results to `Done`, links backgrounded Antigravity workflow tasks (`task-*`) to `Running in Activity` + `background_changed` completion (stopping idle 2-second SSH fleet polling), and surfaces clear workflow script error messaging in `AgentInspector`.

## 0.8.59 — 2026-11-26

- **Eliminate duplicate live-steer bubbles & harden ACP steering/wakeups.** Flushes Electron's `DaemonEventBatcher` before every `daemon:call` reply; synchronizes optimistic steer materialization and post-`turn_end` continuation tracking (`turnEnded`) across `steer_input`, `steer_applied`, and multi-line joined `turn_begin` events; prevents early-settling cancelled steers from overwriting `end_turn` or failing active handovers; skips live-steer when promoting queued follow-ups or during pending approval/question cards; makes out-of-turn `continuation` a pure liveness heartbeat (preventing text doubling); holds wakeups open across pending ACP tool calls and drains queued steers on settle; preserves `{ outcome: 'cancelled' }` in `AcpStdioClient.resolvePermission` and cleanly aborts Antigravity `interaction_*` questions on `turn.cancel`; clears Host Turbo on agent-initiated mode switches (e.g. `/plan`); preserves custom ACP agent `env`; and records `text_part` onto `session.inflightAssistant` for native mid-turn reattach.
- **Harden SSH reconnect, Electron IPC & remote provider forwarding.** Removes the 5s cap on `silentCloses` so slow broken SSH tunnels still rebuild; forces fresh socket reconnect in `restartRuntime()` and strips `confirmHostKey` on SSH reconnect; preserves `restorable: true` on `grant_unavailable` send/timeout errors; swaps replacement `DesktopProviderForwarding` routes before closing old brokers (eliminating mid-turn relay dropouts) and cancels stale restore timers on disconnect; blocks local-Mac relay binding on external ACP sessions; protects active views across brief disconnects with `REATTACH_GRACE_MS` and active grant checks; routes all picked folders on SSH windows to the remote host; coalesces `think_part` on `payload.think`; keeps daemon `EPIPE` handlers active through shutdown; and adds `-ww` to `ps` checks on Linux.
- **Desktop Store & UI reliability audit.** Fixes `tool_result` and `question_response` ID fallbacks, rolls back optimistic diff folds on denied/failed edits while recording per-turn file edit history (`file.turns`), replays `reconnect_events` before `finalize()`, deduplicates `applyInflightTurn` and suppresses already-resolved `pending_interactions`, restricts `isPlanReview` to single-item freeform questions, fixes `PlanReviewCard` Hooks ordering, `PlanApprovalCard` double-submit, Composer slash-hint trap & compacting send guard, `ApprovalCard` keying & viewport-bounded `.decision-dock`, `savedAcpBinding` fallbacks across header/sidebar/model picker/Git panel, `ThreadDetailsCard` inline-mode close and SSH Reveal-in-Finder hiding, ref-counted `TerminalPanel` detaches, live `<ElapsedClock>` timers, and strict upward-scroll `loadOlder` detection.

## 0.8.58 — 2026-11-25

- **Uninterrupted SSH disconnect & app-close survival across all agents.** Hardens the Bun daemon (`cli.ts`, `daemon/server.ts`) to ignore POSIX `SIGHUP` and broken-pipe stderr/stdout errors before binding its socket; unconditionally promotes external ACP turns (`agy acp`, Claude Code, Codex, custom ACP) into daemon-owned session turns; promotes leased turns and pending approvals/questions to session-scoped ownership on lease expiry (preserving clean `turnOwners` release); pins connected ACP bridges, wakeups, pending interactions, AGY background work, and swarms against empty-shell reaping and `runtime.restart_if_idle`; and resolves `session.open`/`initialize` by session ID so mid-turn reconnects receive live streaming, `pending_interactions`, and offline file changes folded from paged history actions.
- **MemoryGuard external ACP isolation & crash recovery.** Exposes active external ACP subprocess PIDs (`AcpStdioClient`, `ClaudeStreamJsonRunner`, `AcpSpawnedLoginProcess` -> `DaemonAcpBridgeHost.activeProcessPids()`) and excludes them from `MemoryGuard` so heavy external-agent workloads (e.g. TPU/GPU jobs launched under `agy acp`) never trigger `SIGTERM` on `agy` (`code 0`); prevents `DesktopProviderForwarding` from binding local-Mac relays onto live or disconnected/saved external ACP sessions; resumes `savedAcpBinding.external_session_id` on Retry; and auto-reconnects disconnected external ACP sessions on message submit/retry instead of falling back to native Xerxes.
- **Desktop Thread Details quick-open surfaces.** Adds **Artifacts**, **Terminal**, and **Activity** rows directly underneath **Immortals** by default in the floating `ThreadDetailsCard` for one-click access to all key right-rail surfaces.

## 0.8.57 — 2026-11-25

- **Zero-loss chronological ACP persistence & late update enrichment.** Replaces flat single-message ACP turn persistence with a chronological multi-step `AcpTurnTranscriptRecorder` across live turns, mid-turn steers, autonomous wakeups, and session replays so long ACP sessions keep answers after tools (never sliced off paginated history) and persist partial work on mid-turn errors/crashes; preserves late post-settlement `tool_call_update` outputs/diffs/locations, retains diffs/metadata/inline thinking across reload hydration, and warns when `session/resume` falls back to a fresh external session.
- **Reliable Antigravity live mid-turn steer, stop & Side Question (`/btw`).** Keeps active turns alive across Antigravity's `P1`→`P2` live-steer handover with synchronous steer registration and `inflight.steers` persistence, suppresses stale trailing frames after `turn.cancel`, feeds live in-flight turn context into Side Questions with automatic read-only retry, and prevents recoverable ACP tool errors from flashing false `Turn failed` banners.
- **Auto-refreshing ACP skills & commands.** Discovers unlisted native workspace/user skills (`.agents/skills`, `~/.gemini/config/skills`, `.claude/skills`) and automatically refreshes ACP runtime skills on `/` completions, slash execution, `acp.agents`, `acp.catalog`, and end-of-turn without reconnecting.
- **System-wide OS notifications & background thread alerts.** Routes artifact creation, approval/question prompts, stops, failures, and completions directly to native macOS Notification Center (plus Dock badge/bounce when unfocused) via private `session_attention` broadcasts with zero in-app toast popups, and adds a **System Settings** shortcut in Settings → General → Notifications.
- **Desktop T3 Code parity, Xerxes theme polish & Mobile/TUI refinements.** Rebuilds the inline Changed Files card with workspace-relative paths (fixing RTL trailing slashes), collapsed-by-default path-compacted directory trees, and file-type icons; removes colored left-edge accent stripes in Vibes while preserving status dots; fixes ACP auth error banner vertical stacking and button wrapping (eliminating full-height overflow); slims the Files panel tree sidebar (`clamp(180px, 18%, 248px)`) with a collapsed-by-default scrollable Changed files section; fixes phantom jump-to-bottom buttons; and unifies iconography, palettes, Mobile PWA, OpenTUI, and `.agents/` repo harness documentation.

## 0.8.56 — 2026-11-25

- **Native Login with Antigravity (`agy acp --login`).** Replaces the old local-credential transfer buttons in the model picker and ACP banner with an interactive **Login with Antigravity** flow (`acp.login` RPC) that runs `agy acp --login` directly on the target daemon host (local or remote SSH), captures the Google OAuth URL, handles browser callback or pasted auth codes on headless SSH hosts, and auto-connects once signed in.
- **Transferred SSH Claude & Codex credentials run directly on the host.** Passes each profile's `oauth_account_id` and `isolated_auth` through `provider_list { with_readiness: true }` into `providerReadiness.ts` so Account Center-transferred Claude (`~/.xerxes/provider-accounts/<id>/auth/anthropic-oauth.json`) and Codex (`.codex/auth.json`) accounts report ready without requiring a global host login, and updates Desktop `useHostSignIn` to adopt a host-ready transferred profile of the same provider instead of falling back to `via this Mac`.
- **Antigravity (`agy acp`) steps checklist, remaining count & live `update_focus`.** Broadens `update_steps` parsing (all title variants, JSON-stringified steps, and `skipped` status), persists checklists even when an ACP turn aborts or cancels, preserves `update_steps` across `session/load` replay and read-only brain `transcript.jsonl` reloads, projects `update_focus` into the live composer status phrase, and adds an inline expandable Steps checklist with remaining count (`N left · done/total`) above the Desktop composer.

## 0.8.55 — 2026-11-25

- **Read-only Antigravity (`agy`) brain image rendering.** Projects `.png`, `.jpg`, `.jpeg`, `.gif`, `.webp`, and `.svg` images stored inside the active Antigravity session's brain directory (`agy:<filename>`) into the Artifacts panel with strict `realpath` containment and magic-byte / SVG validation, renders `<agent-embed src="file:///.../brain/.../*.png">` inline via `ChatImage`, and supports remote SSH Antigravity brain image previews via read-only `artifacts.read`.
- **Official `agy acp` launch options in Customize & scroll/layout fixes.** Exposes Google's documented `agy acp` CLI flags (`--sandbox`, `--add-dir`, `--agent`) and passed-through MCP server visibility directly inside the Antigravity **Customize → Capabilities** panel with session-preserving reconnect; fixes non-scrollable Antigravity Customize pages and aligns the `agy` glyph, heading, and pill chrome in Vibes, Neo, and VS Code.
- **Unified Xerxes phoenix mark & Linux CI parity.** Removes the legacy split-X SVG glyph from the VS Code welcome screen, header pill, and sprite helpers so the real Xerxes phoenix mark renders everywhere; makes all Desktop platform-label tests (`this Mac` / `this computer`) pass cleanly on both macOS and Linux CI.

## 0.8.54 — 2026-11-25

- **Strict Antigravity (`agy acp`) & external ACP isolation and protocol parity.** Upgrades ACP transport to protocol v2 with honest client capabilities (`fs.writeTextFile: false`, symlink/binary read guards, PDF `resource_link`, `client_view_file` repair, version-gated mid-turn steer, `authenticate`, `session/list` / `session/fork` / `session/load`, boolean & grouped `configOptions`, form/URL elicitations, and `interaction_*` questions in Turbo). Strictly isolates external ACP sessions: hides `.xerxes/skills`, `~/.xerxes/skills`, and bundled skills; prevents `swarm.status` / `/swarm` from spawning a phantom native coordinator; guards native compaction; and routes `/btw`, commit message generation, and project-agent generation strictly through active ACP sessions (`session/fork` or `session/new` → `session/prompt` → `session/close`) with read-only permissions and zero native provider fallback.
- **Desktop Settings, Immortals & brand polish.** Overhauls Settings with a custom portal `SelectField` replacing OS `<select>` menus, aligned `Agent intelligence` tier cards, a `"New agents use"` card, Lucide sidebar navigation icons, unified 36px controls, and pill segmented switchers. Redesigns the Immortals board/graph with equal 1/4-width tabs, sleek pill composers, and hover-revealed member actions. Restores the real Xerxes phoenix icon at all sizes, adds the 4-color Google Antigravity icon, increases main chat typography, and surfaces `This Mac` local sessions across SSH views.
- **Desktop scrolling & TUI/VS Code upgrades.** Fixes trackpad upward-scroll rubber-banding and eliminates the macOS bottom elastic-overscroll oscillation loop across the main transcript, Immortals board, and Side Question panels (with zero-flow-height `.jump-latest-dock` and clamped scroll tracking). Resolves Antigravity `<agent-embed src="file:///.../brain/.../*.html">` embeds inline in the sandboxed `WidgetFrame` with live reload. Brings full `/acp` commands, dynamic `configOptions`, elicitation dialogs, and rich tool diff/content rendering to the OpenTUI terminal and VS Code extension.

## 0.8.53 — 2026-11-23

- **Antigravity (`agy acp`) workspace, credential & background integration.** Bridges project and global `XERXES.md` / `XERXES.local.md` and `.xerxes/{skills,agents,commands}` into `agy acp` (with dynamic content-hash refresh mid-session and `$ARGUMENTS` slash expansion); projects Antigravity background `run_command` jobs and `schedule` timers into Activity, Background, live `task-*.log` inspection, and `manage_task(kill)` cancellation; defaults Antigravity sessions to Turbo mode; and adds credential sync + SSH forwarding (`agyCredentials`, `agyRuntimeEnv`).
- **Mid-turn steering, live shimmer & Desktop polish.** Adds immediate **Steer now** (`⌘⏎`) in the composer and on queued follow-up cards (deduplicating drained steer continuations); replaces working status spinners with a traveling-light text shimmer (`prefers-reduced-motion` aware); removes the composer shadow seam and refines the Stop button crimson; restores mid-turn reattach prompts/elapsed timers and Activity metrics from `session.inflight`; and adds `Back to conversation` (`Esc`) navigation on Plan, Changes, and Log views.
- **Desktop Browser & layout reliability.** Fixes right-panel full-screen expansion in Vibes and Neo (`[data-context-full]`), hides the native Electron Browser `WebContentsView` whenever an overlapping menu/popover/dialog opens so menus are never clipped, recovers truncated JSON tool arguments without leaking raw JSON into status phrases, and hardens Hub/Mobile device and remote-provider flows.

## 0.8.52 — 2026-11-23

- **Immortals multi-agent swarms.** Native shared message board, interactive Swarm Board & Graph, coordinator/worker/verifier/narrator/monitor roles, bundled Immortals skills, and synced surfaces across Desktop, TUI, VS Code, and Mobile.
- **External ACP runtimes & unified Desktop workspace.** First-class ACP integration for Claude Code, Google Antigravity, OpenAI Codex, and custom ACP commands with official brand marks, a 3-pane Provider/Model/Thinking Level/Permissions picker with live reasoning effort discovery, Machine + Project grouped Sidebar V2 with inbox triage and right-click workspace removal, icon-only right-panel tabs with a surface launcher and rehauled Lucide icons, floating Thread Details card, bottom Terminal Drawer, and Side Question (`/btw`).
- **One-click Sign in with Slack & themed palettes.** Create a XERXES Slack app from a pre-filled manifest and sign in straight from Desktop; themed palettes and backdrops now colour Settings, menus, and controls consistently, plus four new palettes (Toxic Forest, Electric Night, Afterglow, Mahogany).
- **Generative UI, SWE tools, LSP & performance hygiene.** Sandboxed inline HTML and 3D widgets (`Xerxes3D`) with a bundled `generative-ui` skill; native `apply_patch`, `outline`, `test_discovery`, LSP discovery, and working-set compaction; IPC event batching, bounded daemon caches, and lazy startup surface loading.
- **Desktop reliability fixes.** Live Git branch sync across terminal and external checkouts (`git.branch`), eliminated macOS window blackout / repaint stalls on window switch by keeping the active surface unthrottled while throttling covered workspace views, removed noisy inline control-change transcript notices, fixed `Agents` and full-page layouts in Vibes and Neo, and fixed `.dictation-error` popover width and anchoring.

## 0.8.51 — 2026-11-20

- **Cache numbers no longer double count.** On OpenAI-compatible streams, a frame reporting 1,000 input tokens before a later frame said 700 were cached was counted as 1,000 fresh plus 700 cached. It now ends as 300 fresh plus 700 cached.
- **One cache hit rate everywhere.** The cost tracker and the terminal status bar left cache writes out of the denominator, so 100 read and 100 written showed 100% there and 50% in the daemon and Desktop. All of them now divide reads by fresh + read + written input.

## 0.8.50 — 2026-11-20

- **XERXES on Slack.** The Hub can connect XERXES to Slack as the signed-in user (OAuth install, user scopes only). It talks only in one-to-one DMs with peers you approve, through a policy-gated transport, and the supervisor gets Slack tools. Desktop has the Slack settings. Setup: `docs/supervisor-slack.md`.
- **Unattended plans proceed after three minutes.** A plan card nobody answers proceeds with its first option (accept edits) after three minutes, and the card shows the deadline. Answering, cancelling, hiding a refused reply or a newer request disarms the timer.
- **Notifications while the app is focused.** A task that stops, fails, finishes or needs you now notifies even while Xerxes is in front, with the reason it stopped. Clicking a notification shows its workspace.
- **XERXES replies without the bird mark.** The name and the accent rail carry the signature.
- **Neo prompt bar fixed.** Neo still drew its old card (a frame around the input and the controls together, and a filled toolbar) on top of the shared layout, so the controls sat boxed inside the prompt. Neo now uses the shared layout, a framed input with the controls unframed below it, and keeps its `❯` prompt and mono type.
- **Pasted screenshots line up with your message.** The thumbnail's link box grew to the screenshot's full width, which pushed the image far left of the bubble. The image now ends on the same right edge as your message, in Vibes and Neo.

## 0.8.49 — 2026-11-20

- **Codex prompt cache covers the system prompt.** The ChatGPT subscription backend never cached the `instructions` field, so every round re-sent the whole system prompt uncached (a 164K-character prompt cost about 39K uncached tokens a round). The system prompt now leads the request as a developer message, where it becomes part of the cached prefix; `instructions` keeps one fixed line.
- **Creator mode opens while a task runs.** "Open Creator mode" was disabled for the whole turn. It now opens a Creator session in another view of the workspace, the way New task does, and leaves the running task alone.
- **XERXES controls list fits its rows.** Each row's second line (Autopilot state, model, …) was cut in half and centred; rows now grow to fit and sit left-aligned.
- **One composer status at a time.** "Sending…" no longer draws over "Compacting…"; the message is sent once compaction finishes.
- **Plain XERXES mark.** The glowing blue bird beside XERXES replies is now the mark on a small quiet tile.

## 0.8.48 — 2026-11-20

- **Claude Code prompt cache stays warm with pasted screenshots.** Claude Code resizes any image over 4,784 tokens (one per 28×28 tile), even when both sides are under 2000px. A resized image stopped the cache at the system prompt, so every later round rewrote the whole conversation. Xerxes now sends images at exactly the size Claude Code would pick, so it passes them through untouched.
- **Plan card like Claude Code's.** "Ready to code?" shows the plan itself in the card (a preview that unfolds, or opens beside the chat), then "Would you like to proceed?" with three answers: auto-accept edits, approve each edit, or keep planning with feedback. Keys 1–3 pick, ⌘↵ continues.
- **Jump to latest is a small round button** in Vibes and Neo instead of a wide pill lying over the text.
- **The agent message box spans the agent's conversation column.**
- **XERXES messages have their own signature:** the mark with a soft glow, a tracked gradient wordmark and an accent rail beside each reply.
- **Browser explains a refused address.** Over an SSH workspace, an address nothing listens on now says which machine could not reach it and why, with Try again, instead of a raw ERR_SOCKS_CONNECTION_FAILED over a blank white page.

## 0.8.47 — 2026-11-20

- **Vibes is the default style, and Neo shares its layout.** Shading and Classic are retired on Desktop and in VS Code. A saved Shading or Classic choice opens as Vibes, and VS Code's `xerxes.style` setting still accepts the old values. Neo keeps its own mono font, square corners and purple accent over the same layout. Backgrounds (pictures, gradients, the transparent window) work in both styles and are off by default.
- **Claude-style cards and pages.** Questions and permission requests use one card: "Needs your input", the question on a header band, radio rows, and Skip/Submit or Deny/Allow for this session/Allow once. Artifacts open as documents with a large title, date and version labels and an outline. The Artifacts page lists the documents the agent saved instead of changed files. Customize, Artifacts, Scheduled and Specialists are full pages with no grey sheet. Each side panel keeps its own width and has a minimum.
- **Clicking a task always shows its chat.** A view that was left on the XERXES page (or another page) used to come back on that page when you clicked one of its tasks.
- **Claude Code prompt cache.** When the API refused Xerxes' cache marker once, the marker stayed off for the whole connection, so every call rewrote the whole conversation into the cache. It now comes back after five minutes, and each refusal is logged to `~/.xerxes/claude-code/cache-marks.jsonl`.
- **Plan first with Accept all decides without a card.** Read-only calls run; anything that could change files or start agents is refused with a reason instead of asking.
- **Browser tab over SSH.** WebRTC and stopped port forwards fail with a clear message instead of hanging.
- **The agent message box is centred.** In an agent's view, "Message this agent" sat at the pane's left edge while the conversation above it was centred.

## 0.8.46 — 2026-11-16

- **Sign in again.** Every Claude and Codex account in Settings → Providers has a Sign in again button. It renews a broken or expired login in place, keeping the same account, profile and model. If the open SSH workspace already has that account, its copy is replaced with the new login. No other host is written.
- **Settings shows the provider this conversation actually uses.** Each conversation keeps its own provider. Settings used to mark the default for new conversations as active instead, so after you changed the default in another conversation, a conversation still on a broken sign-in looked already switched, and picking that provider did nothing.
- **Artifacts stay visible when a tool group is collapsed.** An artifact saved inside a collapsed "Read 2 files and used 1 other tool" group now shows its card right below the group's summary line, so you no longer have to expand the group to find it.

## 0.8.45 — 2026-11-16

- **Gemini: no more "Function call is missing a thought_signature".** Every replayed model turn now signs its first function call: with the signature Gemini returned, or, for history that has none (older, compacted, relayed or from another provider), Google's documented skip placeholder. Fixed for both the Gemini API and Vertex. Conversations that already hit the error work again after Retry.
- **The spinner says what the model is working on.** While a model reasons, the activity line and the composer status show its latest bold heading ("Analyzing Technical Details", "Reviewing Algorithm Enhancements") instead of just "Thinking".

## 0.8.44 — 2026-11-16

- **Usage and Providers grouped by family.** The Usage tab and Settings → Providers list accounts under Claude Code, Codex, Gemini and Other, with the account in use first.
- **Account auto-switch within a family.** When a Codex or Claude Code account reaches 95% of a usage window, or a request hits its limit, the turn moves to a sibling account of the same kind with room, and the chat names both accounts. Off with `runtime.account_failover: off`; threshold `runtime.account_failover_threshold`.
- **Gemini.** Thinking-effort levels are offered again (low/medium/high on Gemini 3, on/off on 2.5). A Gemini key's usage card shows requests sent today, the last limit Google reported with its reset, and a link to your AI Studio limits.
- **Sync all providers to an SSH host** in one confirmation, next to Refresh provider status.
- **Plan ready card.** Open the plan opens the plan itself, the card uses the plain card look with less wasted space, and the strip behind the prompt box lets the conversation show through.
- **Fixes:** the Artifacts list no longer drops its own answer during a busy turn, so new artifacts appear; scrolling over tool output moves the conversation (long output shows a preview with Show all); structured tool results no longer draw a doubled divider; the artifact editor fills the panel; signed-in accounts whose profile was lost are relinked.

## 0.8.43 — 2026-11-15

- **Goals keep a live artifact.** A goal's agent writes one artifact with the objective, criteria and plan, updates it after every round, milestone and piece of evidence, and ends it with a Result or Blocker section.
- **Parallel research.** A new `parallel-research` skill inventories every TPU, GPU and CPU unit, gives each independent unit one grounded idea in its own agent, and compares every result against one shared baseline. The system prompt now names `run-research` and `parallel-research`, and research goals point to the latter.
- **Plans are approved through the Plan ready card, in every permission mode.** Under accept-all, leaving plan mode used to be approved automatically, so the card never appeared. The agent is also told never to ask for "go" in chat.
- **More notifications.** "Plan ready" when a plan waits for you, and "Goal complete" / "Goal blocked — needs you" once when a goal changes state. Clicking opens the task.

## 0.8.42 — 2026-11-15

- **Plan ready: continue or refine.** When the agent finishes a plan, it no longer asks for Allow/Deny. A "Plan ready" card offers **Continue with the plan**, a box to refine the plan with a note (the agent stays in plan mode and revises it), and a link that opens the plan artifact. The agent enters plan mode on its own for larger or unclear tasks, and the `run-research` skill now plans first and updates its plan artifact after every step.
- **Right panel tabs.** The right panel keeps open views as tabs with a **+** menu of every view. Each file opens in its own tab, so several files stay open side by side, and every tab has a visible close button. A new **Background** tab lists background shells and watchers, and the terminal splits side by side or stacked, with a Clear button. The panel header adapts to the panel's own width.
- **Artifacts you can find.** A saved artifact appears as a card in the conversation with an Open button, a toast offers Open when the panel shows something else, and a system notification for a new artifact or a failed task opens what it is about when clicked.
- **Xerxes colours are the fresh-install colour theme again.**
- **Fix:** live conversation blocks no longer reuse ids seeded from older history, which caused duplicate React keys.

## 0.8.41 — 2026-11-15

- **XERXES keeps working until it is done.** A Hub supervisor turn no longer ends on a wall-clock limit. It ends only after real silence: 30 minutes with no model call or tool activity by default, set with `XERXES_HUB_SUPERVISOR_IDLE_MS` (`off` disables it). The owner's stop, pause and kill controls and every daily cap are unchanged.
- **No model, no dropped request.** When no online machine offers XERXES's model, the turn now waits instead of failing. It says so once in the thread, keeps later messages and wakes queued behind it, and retries when a machine comes back online (or every 30 s).
- **No more wake storms.** A blocked goal wakes XERXES once per real change of state (task, goal and reason), not once per Hub resync. Replayed old events never wake or reset anything, a burst of the same fact merges into one wake, and a wake stuck as "claimed" is retried once (marked as a retry) and then expired. A claim of unknown outcome from before this release is never replayed.
- **Desktop: one layout for every style.** Shading, Neo and Classic share one layout sheet; styles differ only in colour and type. Fresh installs start in Shading, Dark, no background, with the Mono colour theme.
- **Real syntax highlighting in the file editor.** The editor uses the same grammar engine as chat code blocks (about 40 file types) with a fixed dark and light palette, so keywords, types, functions, decorators and multi-line docstrings are all coloured.
- **Editable artifacts.** The artifact viewer gains Edit with Save and Cancel (`artifacts.update`), a highlighted Source view, and a visible tick when Copy succeeds.
- **Background panel.** Running and Finished folds; each command card is titled by the work it does, not its setup lines.
- **Plan mode.** The agent can enter plan mode itself, and Shift+Tab toggles it in the composer.
- **Hub link survives a backlog.** The daemon's event pump waits while a client has unwritten output, so a Hub catching up over SSH is no longer dropped.

## 0.8.40 — 2026-11-13

- **Shading, redrawn.** The Shading style is rebuilt from a written design plan (`docs/shading-design.md`) instead of neutral near-black greys. It now uses a lapis ground and parchment text, and four glaze colours that only mark state. A working task gets a turquoise rule on its sidebar row, a waiting task a saffron one and a failed task a pomegranate one; idle tasks get none. The task title and wordmark use a serif face, numbers line up with `tabular-nums` instead of monospace, and the goal and folder rows above the composer are no longer separate boxes. Failure cards lead with a readable line and keep the provider's raw words below it. Both themes still clear WCAG AA on every surface.
- **A Gemini model runs on the Gemini profile.** The model picker sends only the model id, so the daemon guessed the profile. An id models.dev does not list (`gemini-4-carbon`, and `gemini-2.5-flash` before the catalog loads) fell back to the `openai` provider, and an OpenAI-compatible profile such as QwenPlan took it, so the turn failed with `404 Model not exist` while the footer showed the Gemini model. A profile that saved or discovered the exact id now owns it before any guess.
- **The update banner's buttons click where they are drawn.** The banner floats over the toolbar, which is the window's drag region, and in Electron the drag region won clicks on the overlapping part of each button. The banner and its contents are now excluded from it.

- **Anthropic's `frontend-design` skill ships with Xerxes.** Vendored verbatim from `github.com/anthropics/skills` under Apache-2.0, with its `LICENSE.txt` alongside. It asks for a design plan, checks that plan against the brief, and names the tells of generated pages (the warm-cream-and-terracotta palette, the SaaS-card kit, all-caps eyebrows, `01 / 02 / 03` markers on content that is not a sequence) so a design is a choice rather than a default.

## 0.8.39 — 2026-11-13

- **XERXES gets ten minutes for a model turn.** `hub.model.complete` aborted at a hard-coded 120 seconds, so a slow reasoning model was cut off mid-thought and reported as "the model did not answer within 120 seconds" instead of answering. The default is now 600 seconds, raisable with `XERXES_HUB_MODEL_TIMEOUT_MS` and clamped to 15 s–900 s, and the timeout names the model and profile and points at that setting.

## 0.8.38 — 2026-11-13

- **One registry row per linked profile.** `register()` de-duplicated accounts by id only, so a later sign-in could add a row reusing an existing profile name: the profile stayed unique while the registry accumulated rows. The SSH sync receiver correctly refused the orphan (`profile.oauth_account_id !== accountId`), which surfaced as an account that could never sync. `list()`/`metadata()` now collapse to the row the profile owns, and `register()` drops any other row for that profile.
- **Provider CLIs are ensured on this computer too.** Claude Code and Codex were only installed on SSH hosts. Startup now installs only the missing CLI, reports each failure separately, and probes `~/.bun/bin`, `~/.local/bin`, Homebrew and `/usr/local` as well as `PATH`, so an installed CLI is not reported missing.
- **"Use via Mac" says what is actually wrong.** It claimed this computer had no `claude-code` profile when the profile existed but had no model chosen yet; it now says that and points at Models & Providers.

## 0.8.37 — 2026-11-13

- **Google-hosted profiles report their context window.** Model discovery chose its endpoint, credentials and payload shape from the profile's wire label, so a profile pointed at `generativelanguage.googleapis.com` but labelled `openai` authenticated with a bearer token, got 401, and listed every model with no context or output limit. The endpoint now decides, as the completion path already did — all 49 Gemini models report their native limits.
- **Capabilities no longer depend on a warm catalog.** Profile inventory read the shared model catalog synchronously, so a cold start reported catalog-known models as unknown until another call loaded it. The catalog is loaded first; a failed refresh keeps the previous answer.
- **A failed account sync now says which step failed.** The "sync was not acknowledged" message replaced the real cause, so a refusal was impossible to act on. It now names a secret-free stage — transfer, receipt, identity or reload — and a receipt is read past harmless login-shell noise instead of being rejected as invalid.
- **A provider that publishes no limits is reported as unknown, not guessed.** Qwen plan's `/models` returns only id/created/object/owned_by, and the catalog's nine reseller entries disagree on the window, so no limit is invented. Set an explicit per-model override when you know the number.

## 0.8.36 — 2026-11-13

- **XERXES reports live progress instead of filler.** An empty supervisor reply is never replaced by "I have nothing to add." Scheduled check-ins post the observed facts — task, status, agents, tool calls, edits, tests, last activity and anything waiting — and a wake with nothing observable posts nothing at all. A direct question always gets a substantive answer, or a named reason why the check failed.
- **Unconfirmed supervisor actions are verified.** When a mutation cannot be confirmed, the supervisor reads the task back and says what it checked, while still never retrying a command automatically.
- **Unknown SSH hosts are trusted in the app.** Connecting to a host with no saved key opens a fingerprint dialog; only a first-trust prompt is answered, password prompts are never shown as host trust, and a changed key is never replaced. Every step opens its own connection so a cached `ControlMaster` cannot hide a missing `known_hosts` entry.
- **Gemini models are served by the native API.** A profile that declares an OpenAI-compatible wire but points at Google's host now reaches the native Generate Content API instead of the compatibility shim that answered `404 model_not_found`; a 404 names the model and the endpoint.
- **Codex transport failures are attributable.** A Codex 400 from the HTTP fallback now names the WebSocket failure that forced the downgrade; previously that detail was discarded.

## 0.8.35 — 2026-11-12

- **Bonsai is now local-model.** App setup, mode descriptions, model-card labels, CLI help and documentation use local-model. Existing saved settings, model/download identifiers and the `bonsai-local` profile remain compatible; `bonsai` remains an alias for the new `local-model` command.
- **Multiple Claude/Codex sign-ins are back.** The account center supports isolated labelled logins, switching, per-account usage and explicitly reviewed SSH synchronization alongside Private/Hybrid/Cloud modes and per-task model usage.
- **Gemini is a first-class provider.** The existing native Gemini transport powers app, CLI and setup selection plus multiple named API-key accounts and account-attributed usage. API keys only: no Google OAuth client or third-party client secret is embedded. Provider-side remaining quota is unavailable, not estimated.
- **Native child worktree allocations avoid a shared Git registry race.** Registration and removal serialize per repository; child tool and provider work stays concurrent. Real-Git contention and isolation tests cover the behavior.

## 0.8.34 — 2026-11-11

- **OpenAI API output budgets work on the next request.** OpenAI and selected OpenAI-compatible routes default to 32,768 output tokens; `/sampling max_tokens -1` removes the user-set cap while retaining model, context and authorized relay ceilings. Changes apply after a tool completes in an existing turn. Pinned sessions use their own provider for validation, and one-shot/ACP defaults no longer expand to the model's maximum. Codex subscriptions keep their existing behavior.
- **Desktop action reviews stay in view.** Shared viewport-bound confirmation dialogs keep keyboard focus and nested Escape ownership with the active review. Late document, history and terminal responses no longer overwrite a different selection, and panel/clipboard failures stay visible. Reviewed learning and skill batches use a fixed snapshot and report individual failures.
- **XERXES work history survives reopening a thread.** The Hub retains a bounded record of supervisor steps for exactly the requester who could see them live, and desktop/phone clients restore those steps on revisit.
- **OAuth callback reliability.** Copyable authorization URLs remain available when a callback port is occupied; Codex binds before opening the browser and finishes the callback page before closing its listener.
- **Read-only knowledge curator.** A dedicated preset audits skills and lessons, checks evidence, and proposes keep/update/merge/retire recommendations without editing or approving knowledge.

## 0.8.33 — 2026-11-09

### Permissions

- **Accept all now applies immediately to running turns.** Switching from Auto to Accept all no longer leaves later tool calls waiting for approval.
- **New sub-agents inherit the main runtime's live permission mode.** They no longer retain a stale Auto policy after the parent switches to Accept all.
- Plan mode and explicit per-agent permission restrictions remain enforced.

## 0.8.32 — 2026-11-09

- **Hub: reconnects no longer replay the same journal forever.** Live event batches are held back during explicit backfill, the subscription resumes at the caught-up cursor, and post-handshake failures keep their exponential backoff. Lesson sync has an online-trigger cooldown and health events are emitted only when visible health changes. This stops sustained relay traffic and workspace-event floods when a daemon has a large backlog.
- **Compaction retries after an output-token cutoff.** A summary that ends with `finish_reason: length` is regenerated once with a 64K output window instead of failing auto-compaction. The truncated draft is discarded and never stored; repeated truncation still preserves the original history.

## 0.8.31 — 2026-11-08

- **Automatic compaction frees room, and you choose when it runs.** An oversized last round used to be protected, so compaction removed a few hundred tokens, said "Nothing to compact" and the turn still failed. That round is now summarized. A new **Auto-compact** setting (Settings → General) picks when a task's history is summarized: **60% of the model's window by default** (earlier releases waited much longer), a token count such as `400k`, or `off`. The full history is archived first.
- **Kimi.** A "Your request exceeded model token limit" refusal is now treated as a full context: Xerxes compacts and retries, and remembers that model's window. Tool names Kimi rejects are renamed on the wire and restored in its replies.
- **Sub-agents survive a model switch.** Resuming a saved sub-agent after the main model changed now continues it on the new model instead of refusing. Retries for one agent run one at a time.
- **Codex on a server.** A host with a signed-in Codex CLI, or a stored Codex sign-in, counts as ready, so "Run on the server" is offered without relaying through this Mac.
- **The desktop app no longer freezes at launch on a keychain prompt.** The saved Hub session is read in the background: the window opens while macOS asks for keychain access, and the Hub sign-in loads once you answer.
- **Desktop fixes.** Sign-in links in the terminal open the real address after you press OK, instead of a blank page. The XERXES header hides its Autopilot/Watch/Model chips when space runs out instead of clipping them. The status card says "To-dos" instead of a second "Steps". Folders from SSH servers no longer show up as empty "This Mac" sections. Background and theme card descriptions wrap instead of being cut off, and "Session edits" stays on one line.
- **No more impossible generation speeds.** When a provider counts output it never streams (Claude Code's hidden thinking), the tokens-per-second figure is left out instead of reading thousands of tokens a second.

## 0.8.30 — 2026-11-06

- **Finished XERXES actions no longer pile up under the chat.** An action that is done, cancelled, expired or failed is now one quiet line in the conversation at the time it happened ("XERXES did: task.steer: …", red when it failed). Only actions still waiting for your Confirm stay as cards. Desktop Chat and Activity, and the phone's XERXES tab. Placing them at the right time needs the updated Hub; with an older Hub they go after the newest message.
- **The XERXES page follows the conversation again.** It now scrolls with live steps, the "Working…" line and growing replies, stops following when you scroll up to read, and jumps back to the bottom when you send.

## 0.8.29 — 2026-11-06

- **XERXES works out loud.** While XERXES runs a turn, the Hub streams every step to the person who asked: a status line with a clock ("Searching every task for “shader”… 4s"), XERXES's own short lines about what it is about to check, and every tool it runs with a spinner, a check mark or a red error. When the answer lands, the steps fold into "Ran N steps" above it. This shows in Chat and in Activity (Autopilot wake-ups), on desktop and on the phone. Steps go only to the requester, are not stored, and need the updated Hub; an older Hub keeps showing "Thinking…".
- **No more native dropdowns in the XERXES popup.** Watch a task is a filterable list of your tasks with their workspace; review intervals and stop times are choice chips; the Model tab's machine, profile and model are clickable lists and thinking effort is chips.

## 0.8.28 — 2026-11-05

- **Desktop: the XERXES page is redesigned.**
  - **One-row header.** A **Chat | Activity** switch on the left (Activity replaces "Autopilot thread" / "Back to chat" and carries a badge when something waits for you). On the right, one pill each for **Autopilot**, **Watch** and **Model** showing its live state with a dot (green on, amber problem, grey off); each opens the controls popup on its tab. Then the Hub with its connection dot and a gear for Hub settings. The duplicate status chips and buttons are gone, and narrow windows shrink the pills to their names.
  - **Quiet events.** Hub notices are one-line rows with an icon and a time instead of tall yellow "Notice" boxes. Identical notices in a row merge into one line with ×N, long runs fold their older lines under "N earlier events", and only real failures (such as "XERXES stopped: it could not reach its model") show in red.
  - **Slim Watching bar.** One row per watched run (task, workspace, problem flag, last activity); click it for the counters, failing tests and problems.
  - **Empty chat** with three one-tap questions, XERXES replies with a small avatar, a one-line composer hint, and action cards with an amber edge while they wait for Confirm.

## 0.8.27 — 2026-11-05

- **Desktop: Autopilot, Watch and Model open in one popup, like Settings.** The header buttons now open a dialog with a tab per control (each tab shows its state, such as "on · all workspaces" or "Watching · 1 task") instead of stacking forms above the conversation. Escape, Close or a click outside closes it, and the conversation stays where it was.
- **Autopilot tab redesigned.** An **All workspaces** card on top with its switch and a *Watch only | Act* toggle, then one line per workspace with a status dot, its state, an **Edit** button and a switch that saves on flip. Edit opens that workspace's mode, stop time and instruction in place with Save and Cancel.
- **Watch tab redesigned.** One row to start a watch (task, review interval, **Start watching**), then one line per watched task with **Edit** and **Stop watching**.
- **Fixed: the agent switcher menu was see-through.** With a background image on, the "N agents" menu let the conversation show through its rows. It (and the dictation error card) now use the solid popover surface.
- **Model tab.** The machine, profile, model and effort chooser, inside the popup. While XERXES has no model yet, the chooser stays on the page, because the chat cannot work without one.

## 0.8.26 — 2026-11-04

- **XERXES Autopilot: one switch for all workspaces, 24/7.** A new **All workspaces** row turns Autopilot on for every workspace, including ones you link later, and stays on until you turn it off (no expiry). A workspace's own settings (standing instruction, watch-only mode) still win where you set them. The header chip says "Autopilot on · all workspaces". On the wire this is additive: `workspace_id: '*'` in `supervisor.autopilot.set`, an `all` row in `supervisor.autopilot.get`, and `via_all: true` on a workspace row that is on only through it. The Hub server needs this build for the switch to appear.
- **Autopilot panel rebuilt (desktop and phone).** Instead of a full form and a Save button per workspace, each workspace is one line with its name, its state ("On", "On · watch only", "On · all workspaces", "Off") and a switch that saves the moment you flip it. Mode, expiry and the standing instruction sit behind a per-line "Settings" disclosure.

## 0.8.25 — 2026-11-04

- **Claude Code: a cache-order 400 no longer fails the step.** When the API refused our transcript cache mark ("a ttl='1h' cache_control block must not come after a ttl='5m' cache_control block"), the client retried once with a 5m mark. On long sessions Claude Code can put its own 1h marker after ours, so the 5m retry was refused too and the step, or a sub-agent before it did any work, failed. The client now steps the mark down 1h → 5m → no mark of its own; with only Claude Code's markers left the request goes through. It keeps that choice for the client's later steps. Remote hosts need this runtime to benefit.
- **Tools: a JSON-encoded array or object argument is accepted.** Models often send `"args": "[\"-c\", \"…\"]"` (a string) where a tool declares an array, mostly on long, heavily escaped shell commands, and the call was refused and retried. When the schema declares `array` or `object` and the string decodes to exactly that type, the decoded value is used. Element checks still apply, and anything else (a bare word, the other container, invalid JSON) is still refused with the declared type.
- **XERXES Autopilot: a watch-only mode.** Each workspace's Autopilot now has a mode: **Act** (as before: wake-ups act without a Confirm) or **Watch only**. In watch-only mode wake-ups still run, but every action becomes a normal Confirm card, and an answer to a question or permission request is only posted as "Autopilot (watch only) would answer …"; nothing reaches the task. Start there, then switch to Act once what it would do looks right. The desktop and phone Autopilot editors have a "What it may do" choice. Existing rows keep acting; the field is additive on the wire (`mode: auto|observe`), and a Hub that sends none is read as `auto`. Idea from DeepSeek's dsh-superagent (`observe` accept mode).
- **XERXES speaks only when you're needed.** The supervisor persona now says every message costs the owner attention: message only for a finished result, a decision only the owner can make, or work it cannot finish, and never a second message to explain the first.

## 0.8.24 — 2026-11-04

- **Remote sessions: polls no longer pile up on a slow link.** The live-session list (`session.active_list`) carried every sub-agent's `files_read`, `files_written`, `toolsets` and `rules` lists in each summary row. One chat with 63 agents made each reply 266 KB, which the desktop, the TUI and the Hub poll every second or two. The summary rows now leave those lists out (`session.status` and `subagent.inspect` still return them). The desktop's agent and sidebar polls keep one request in flight at a time instead of starting a new one every tick, and `session.status` carries a `subagent_revision`: a client that already holds it gets `subagent_snapshots_unchanged` and a few bytes instead of every agent row. Remote hosts need this runtime to benefit.
- **Hub: no more busy-loop after the event store fills up.** The cleanup that deletes events older than 7 days ran on every new event and walked the whole table each time, even when nothing was that old (about 130 ms per event at 190,000 events). On the live Hub that meant about 50% CPU and 700 MB/s of disk reads. It now asks the `occurred_at` index first, which answers in microseconds, and only scans when old events exist. Measured on the live Hub: reads dropped to about zero and CPU to 3–5%.
- **Desktop: a notice when the Hub is missing or down.** Like the macOS permissions notice, the app now tells you when no Hub is set up ("Set up a Hub" opens Settings › Hub & phone) or when the saved Hub does not answer. The second notice names the Hub address, host and reason, with **Hub settings**, **Re-check**, **Not now** and **Don't remind me**. The app checks the Hub's public `/healthz` at start and when a window regains focus (at most every 30 s, 10 s timeout); no cookie or credential is sent. Each notice has its own opt-out in `~/.xerxes/desktop-hub-notice.json`. Your workspaces keep running while the Hub is down; only the phone app, XERXES and Hub relays need it.
- **Agents: an unanswered question continues with the recommended option after a minute.** When a model question (`AskUserQuestionTool`, `ask_user`) with choices gets no answer within 60 s, the turn goes on with the option marked "(Recommended)", or the first one. The model is told the answer was automatic, and every client (desktop, TUI, Hub, phone) drops the card. Open questions without choices, permission approvals and provider setup still wait for a person.
- **Agents: `lesson_list` and more lesson reading.** A new `lesson_list` tool returns one short row per lesson (id, cue, status, confidence), and the learning policy now asks the model to scan it at the start of non-trivial work and recall the lessons that apply.
- **Agents: two new default coding rules.** "One job, one path": new code that does an existing path's job replaces it instead of sitting beside it. And configuration comes in through explicit inputs; environment variables are read only when the user asks.

## 0.8.23 — 2026-11-02

- **Desktop: a sub-agent opens in the conversation pane, like DeepSeek Harness.** The chat header shows `N agents ⌄`, a list of every sub-agent with its state, model and tool count. Picking one replaces the conversation with that agent's own chat: its task as the opening message, then its replies, reasoning and "Ran N commands" groups, updated live. The header becomes `Task / Agent ⌄`; the arrow switches between sibling agents and the task name goes back. Where the composer was, a box messages the running agent (it reads it at its next step), stops only that agent, or retries a finished one. The agent's model, profile, effort, assigned task, result, files and runtime details sit in a card at the top of the Activity rail. Your half-typed message in the main composer is kept.
- **Runtime: `subagent.inspect` can return the sub-agent's full conversation.** An opt-in `history_limit` (with a `before` cursor) returns a bounded page of the child's saved transcript in the `session.history` shape. Clients that don't ask get the old response unchanged. Older runtimes still show the agent as a chat built from its summary, notes and tool calls.
- **Agents: stopping a turn no longer cancels its sub-agents.** Esc and Stop end the turn only; running agents keep working and report to the next turn. The desktop agents card has a two-click "Stop all agents" button, and closing the session or shutting down the runtime still stops them.
- **Agents: steering wakes a turn that is waiting.** A steer that arrives while the turn is blocked in `AwaitAgents`, `check_command` with `wait_ms`, `computer_use` `wait` or the end-of-turn wait for background agents now ends that wait, and the steer is applied at the next model round of the same turn. Running commands and agents are not stopped.
- **Desktop: images and clickable links in chat.** Markdown images and image files read by tools render inline and open larger when clicked. Files are read through the workspace's own runtime, so SSH workspaces work too. Links open in your browser (http, https and mailto only). The VS Code panel gets the same.
- **Remote sessions: much less lag.** The Hub's event store no longer runs a slow retention scan on every insert once it is near its quota; it frees a block down to 90% of the quota instead. The desktop app now runs one Hub relay per host across all its windows instead of one per window, which halves the traffic through the SSH tunnel.

## 0.8.22 — 2026-11-01

- **Desktop: the Shading style is now Claude Code's layout in black, white and grey.** The sidebar, conversation and inspector sit edge to edge with 1px lines between them, with no floating cards or soft shadows. "New task" is a quiet row, each task is one line, and your own messages sit on the right in a grey bubble. The composer is one bordered box with plain text controls under it. Code blocks no longer show a grey chip behind every line. Choose it under Settings ▸ General ▸ Style ▸ Shading.
- **Desktop: the sidebar no longer reorders when you click, and no longer lumps tasks under "This Mac".** Every host and folder gets its own section (`This Mac · Xerxes-Agents`, `This Mac · eyvan`, `dev · demoapp`), in a fixed order: this Mac first, then other hosts, folders by name. The order no longer depends on which view is open. An SSH view labels its own folders with the host's alias.
- **Desktop: sidebar sections show the last five tasks and fold.** Each section lists its five most recent tasks plus the open one, then "Show N more". Clicking a section's name folds it to just the name, and folded sections are remembered. The task filter still searches every task.
- **Desktop: the right panel's tabs are icons.** Files, Git, Terminal, Activity and Usage are a row of icons, like Claude Code's. Hovering shows the name, and screen readers still read it.
- **Desktop: tool steps read like Claude Code's.** Inside "Ran N commands", each step is one muted line with no icon or "Done" badge. Opened, it shows a `$ command` box and the output as plain monospace text, with copy and full-screen on hover. The command and the error each show once, and finished steps no longer say "Completed".
- **Agents: two new default rules and three bundled skills.** The default prompt now prefers deep modules over pass-through layers and asks for typing in proportion, without checker-silencing casts. New bundled skills: `codebase-design` (adapted from Matt Pocock's, MIT), `codebase-rescue` and `python-types`.

## 0.8.21 — 2026-10-31

- **Fix: a remote chat could vanish and show as an empty "New task".** When the Hub read a task, its per-task connection opened the session by key without asking to resume it. For a chat bound under its own id, the runtime then dropped the loaded chat and put an empty session with the same id in its place, so every client showed it blank. The transcript on disk was never touched. The Hub and the desktop app now attach to such a chat by id, and the runtime loads the saved chat instead of replacing it. The runtime part takes effect on a host after its runtime is updated.
- **Fix: Claude Code turns failed with "a ttl='1h' cache_control block must not come after a ttl='5m' cache_control block".** When Claude Code puts a 5-minute cache marker earlier in the request, Xerxes now retries the step once with a 5-minute mark on its transcript and keeps using it for that chat.
- **Desktop: two folders on one SSH host are two workspaces.** Each saved folder gets its own sidebar entry labelled with the host and folder (for example `dev · easydel-src` and `dev · demoapp`), lists only its own tasks, and stays reachable from the other's view. Opening a folder resumes its newest task instead of a blank chat.
- **Phone: tool calls fold into one row.** Two or more tool calls in a row collapse into one group between replies ("Ran 3 commands, 2 command checks, read 1 file"), and each call still expands to its command, diff and output. Polling a background command shows as "Checking a command" with its arguments instead of "Running {".

## 0.8.20 — 2026-10-30

- **Fix: `/xerxes-sync` reported most lessons as "skipped".** Lessons recorded before 0.8.14 got their repository key only in memory during export, never on disk, so the next import could not rebuild them and counted the machine's own files as conflicts (28 of 37 on one TPU host). The key is now saved, and the report groups skipped lessons by reason.
- **Committed lessons load without a command.** When a pulled repo contains `.xerxes/lessons/`, its lessons are imported before your next message. Writing this machine's lessons back still needs `/xerxes-sync` once per repo.
- **Project skills load from subfolders.** `<git root>/.xerxes/skills/` is found even when a session starts in a subfolder, and each skill is still listed once.
- **No more trimmed lessons.** Lesson text is injected whole, never `[clipped]`. Evidence keeps up to 16,000 characters of the tool result instead of 500, and shared evidence up to 20,000 instead of 1,000. A lesson already in the conversation is not injected again, and earlier messages are replayed unchanged, so prefix caching is unaffected.
- **Honest commit hint.** `/xerxes-sync` names the `.xerxes/` folders `git status` shows as uncommitted, including ones left by an earlier run, and says so when everything is committed.

## 0.8.19 — 2026-10-30

- **Fix: lesson sync skipped every lesson recorded before 0.8.14.** Those lessons only stored the folder they were recorded in, not a repository identity, and export ignored any lesson without one. On a machine with a long history most lessons never left it: one TPU host exported 4 of its 32. Before exporting, each such lesson now takes the identity of the Git repository its folder belongs to, once. Lessons from another repository, or from a folder that no longer exists, are left alone. Run `/xerxes-sync` (or `/xerxes lessons sync`) again to share them.
- **`--dry-run` is really read-only for lessons.** A preview used to save a one-time export snapshot on older lessons as a side effect. It now writes nothing to the lesson store.

## 0.8.18 — 2026-10-30

- **`/xerxes-sync`: pass what one machine learned to the others.** One command, run in any Git project, syncs three things through `<git root>/.xerxes/`. Approved lessons go to `.xerxes/lessons/`. Project memory (MEMORY.md, topic files and other notes, but not the journal) is merged both ways with `.xerxes/memory/`. Skills you approved from reflection in this project, or named with `/xerxes-sync skill <name>`, are published from `~/.xerxes/skills/` to `.xerxes/skills/`, which every machine already loads. Machines match by the git `origin` URL, so clones at different paths and SSH or HTTPS remotes all match. Commit those folders, pull on the other machine and run `/xerxes-sync` once there. Nothing is ever deleted: a file changed on one side flows to the other, notes appended on both machines are combined, and a document edited on both sides is reported and left alone. Imports go through the prompt-injection scanner and the credential check, nothing that looks like a key is exported, and `--dry-run` writes nothing. The command warns when Git ignores one of the folders.
- **Nothing loads twice.** A published skill is discovered and listed once (from the project), keeps command trust on the machine that published it, and `/skills lint` reports it as one note instead of a duplicate warning. The same lesson text under two ids (recorded here and imported from elsewhere) is injected into a turn once, so duplicates never take the five lesson slots. `.xerxes/memory/` is never injected as raw project notes.
- **Fix: `/xerxes lesson sync` showed "Runtime error".** Only the plural `lessons` was recognized, so the singular fell through to the help text, which the desktop showed as an error. Both spellings work now, and a mistyped `/xerxes` subcommand names the word it did not recognize.
- **The phone shows what the agent is doing.** Assistant text streams live. Questions and permission requests appear inline at the bottom of the task with one-tap answers (Allow, Allow for session, Deny, or the question's options). Every tool call is an expandable row with its exact command, file or pattern and its output; edits show as a diff. A new Agents sheet lists the task's subagents with their own steps, and the current todo list is shown as a card. The Hub now receives full conversation events from runtimes and redacts them per recipient: the owner and operators see full question and permission details, viewers stay redacted. New Hub methods `agents.list` and `agents.inspect`. Resuming the app, reconnecting and keeping the session alive are more reliable, and several voice call recovery bugs are fixed. Subagent full tool inputs and results need the 0.8.18 runtime on each machine.
- **Shading style.** Desktop and VS Code gain a third look, Shading (neutral greys, a sans font, rounded cards with soft shadows), next to Neo and Classic. VS Code's Switch Style command cycles through all three.

## 0.8.17 — 2026-10-29

- **XERXES is the Hub owner's personal agent, not a permission box.** When the owner is the one talking to XERXES, everything it does runs at once, on any task, with or without Autopilot: starting, steering and stopping tasks, messaging agents, setting goals and changing models. There are no Confirm cards. If another person writes in the same thread, its actions still become Confirm cards, so nobody else can borrow the owner's authority. Every action is still audited and posted to the thread.
- **No caps on a XERXES turn.** The limits of 8 tool calls, 10 model calls, 60K tokens and 90 seconds per turn are gone, along with the 2M tokens/day bound and Autopilot's hourly caps on wake-ups and actions. Replies can be up to 8K tokens instead of 1.2K. A Hub operator can still configure any of these quotas, and the owner can stop a turn at any time.
- **XERXES answers questions and permission requests for the owner.** Answering a task's question no longer needs Autopilot. `pending_interactions` now shows each waiting permission request with its tool, description and inputs, and the new `answer_permission` tool approves or rejects it under a new owner-only scope, `permission.delegated`. A machine's runtime must run 0.8.17 before XERXES can answer permissions there; older runtimes refuse and XERXES says so.
- **XERXES can search every task at once.** The new `tasks_search` tool searches the history of every task the owner can read in one call. Searching a single task also works again: XERXES read the wrong field of the runtime's search reply, so every search came back empty.

## 0.8.16 — 2026-10-29

- **XERXES can start new tasks again.** Confirming a "Start a new task" card from the phone or the desktop XERXES tab always failed with `hub_auth rejected (session_mismatch)`. A new task has no session id when it is opened, so the Hub signed the open request without naming a session, and the runtime refused it. The Hub now signs it with the session key the task is opened under. The runtime still checks every signed request against its session, so a request signed for a different session is still refused. The Hub needs 0.8.16; machines can stay on older versions.
- **The phone shows only what you typed.** The hidden `<turn-context>` block Xerxes adds in front of a message for the model (goal state, refreshed memory) appeared in phone task chats as if you had written it. The phone now removes it from live messages and loaded history, as the desktop and terminal already did.
- **Calls stop saying "Didn't catch that" over and over.** On-phone speech recognition (Moonshine Streaming small) crashed whenever a clip's length was not a multiple of 80 samples, which was most real speech. Audio is now padded before it is transcribed. XERXES's spoken replies also stream: the next sentence is prepared while the current one plays, and the first one starts sooner. XERXES's own voice coming back through the microphone no longer interrupts it, because voice barge-in now needs about 0.7 s of clear speech (tapping the orb still interrupts at once).
- **Steers sent from the phone show up in the desktop chat.** A steer sent from the phone while a turn was running reached the model but never appeared on the desktop. It now appears, including after a reload.
- **Windows builds of the phone app work again.** The mobile build compared package paths that Windows spells differently through links. It now compares the resolved package roots.
- **`bun run check` passes in a checkout that has gitignored clones of other projects.** The Bun-only repository check scanned every file on disk. In a git checkout it now checks only what git would commit.

## 0.8.15 — 2026-10-28

- **Talk to XERXES hands-free from your phone.** A waveform button beside Send opens a full-screen voice view: one orb that follows your voice and XERXES's, a Listening / Thinking / Speaking line, short live captions, and Mute, Chat and End. Speech recognition (Moonshine Streaming small) and the voice (Kokoro-82M) run on the phone, so no Hub voice provider or key is needed. **Light** mode uses Moonshine tiny and the phone's own voice for low-memory phones. Tapping the orb interrupts XERXES. **Chat** shrinks the call to a bar at the top of the XERXES tab and keeps it running while you read or type.
- **The Hub downloads the voice models itself.** `xerxes hub run` fetches the pinned model files in the background, checks their sha256, and serves them from its own address. The phone downloads them once (about 265 MB for Standard, 34 MB for Light) and keeps them; later calls say "Starting voice" instead of counting the download again, and the phone asks the browser to keep the cache.
- **Calls survive a speech-recognition crash.** When on-phone transcription fails, the call drops that sentence, says "Didn't catch that — say it again", and starts a fresh speech engine while the microphone keeps running. Three crashes within a minute end the call with a suggestion to use Light.
- **See what the phone heard.** Voice settings has an off-by-default **Keep last utterance for debugging**: play back or save as WAV the exact audio passed to speech recognition. It stays in memory on the phone and is cleared on End.
- **Re-pair from the phone when signed out.** The Signed out screen scans the desktop's pairing QR code with the camera inside the app (or takes a pasted link), and only opens this Hub's own pairing links. On iPhone this matters: the Camera app opens Safari, which keeps a separate sign-in from the Home Screen app.
- **Phones stay signed in through recoverable errors.** A 403 from the Hub or an unauthorized reconnect after the phone slept no longer signs the phone out; it refreshes once and reconnects. Refused refreshes are now audited on the Hub with their reason.
- **The phone works like an installed app.** Call mode fits the screen with its controls always visible, every tap target is at least 44 px, the XERXES chat opens on its newest message, and Usage names workspaces instead of showing ids. The page no longer bounces or zooms, and in a browser tab it suggests adding Xerxes to the Home Screen.
- **SSH workspaces open on hosts without Bun.** The desktop app's remote probe reported "bun: not found" (exit 127) as a failure; it now recognises a missing runtime and runs the normal setup.

## 0.8.14 — 2026-10-27

- **Lessons travel with the project.** Lessons used to be tied to a folder's absolute path, so a clone of the same repo on another machine (another TPU box, a server) never saw them. They now carry a repo identity taken from the git `origin` URL (or the first commit when there is no remote), so every clone of a repo shares them. `/xerxes lessons share` writes approved lessons to `.xerxes/lessons/<id>.json`, one file per lesson, for you to commit. On another machine, pull and run `/xerxes lessons sync` once. Its lessons are then imported and approved automatically, and kept in sync before each turn. Import needs that one local step per repo, so cloning someone else's repo or checking out a PR branch can't put lessons into your agents. Only approved lessons that aren't confidential or restricted are shared. Imported text goes through the prompt-injection scanner, and a lesson you retire is retired everywhere.
- **The Hub syncs lessons between linked machines.** A Hub syncs approved lessons for each repo between its linked machines every 60 seconds and whenever a machine comes online, with no setup. Set `XERXES_HUB_LESSON_SYNC=off` on the Hub or `XERXES_LESSON_SYNC=off` on a machine to turn it off. Both the Hub and the machines need 0.8.14; older daemons are skipped.
- **Phones stay signed in.** A phone that showed an old sign-in token again, for example from Safari and the home-screen app sharing one device or after losing a refresh reply while asleep, used to be signed out completely. It now starts a new token chain instead. Each device keeps at most 4, and every new chain is logged.
- **Computer use recovers when CuaDriver ends a session.** CuaDriver 0.28 ends idle sessions and then refuses every call. Xerxes now starts a new session and retries once, and a failed screenshot is reported to the model instead of being lost.
- **Phone replies render as Markdown.** Replies in task chats and the XERXES thread show headings, lists, tables, code blocks, bold, italic and links instead of raw Markdown. Messages written by people stay plain text, and links open only for web and mail addresses.

## 0.8.13 — 2026-10-26

- **Computer use sees the screen and clicks by element.** Screenshots were swapped for a short text preview once a tool result passed 16,000 characters, so the model never saw the picture. They now reach the model whole, and only the latest one stays in the chat. The Claude Code and Anthropic transports send them as real image blocks instead of base64 text. On macOS, computer use now drives CuaDriver (0.28 or later) when it is installed. CuaDriver returns each window's buttons, fields and text, so the model can click and type into a specific element. Without CuaDriver it falls back to the pixel-only backend. `computer_use_backend` selects `auto` (default), `cua` or `macos`, and `computer_use_cua_driver` / `XERXES_CUA_DRIVER` overrides the driver path.
- **macOS keeps its privacy permissions across app updates.** The desktop app was signed ad hoc, which ties Screen Recording and Accessibility to one build, so every update lost them. Packaging now signs with a stable local certificate named "Xerxes Agents Local Signing" when one exists (`bun run --cwd xerxes signing:local` creates it). A Developer ID still wins when present.
- **Every saved SSH host shows in the sidebar.** The sidebar lists each saved host with its chats, refreshed about once a minute, without opening a window for it. Connecting to a host whose runtime is already running now attaches to it without running setup. The background update check that could restart an idle host's runtime is gone; a host's runtime only updates when you ask from its runtime panel.
- **Run code blocks from the chat.** Shell code blocks in replies have a **Run** button beside Copy. It types the command into one of your Terminal-tab shells that is idle at its prompt, or opens a new shell, and shows it in the Terminal panel. It never types into an agent's shell or a busy one, and the Hub cannot call it (`terminal.run`).
- **Phone chat reads like a chat.** A task opens on its latest 30 steps, scrolled to the bottom, and loads older ones as you scroll up. The model's replies now appear, not only its commands, and runs of tool steps collapse into one row such as "Ran 4 commands · 1 failed". `hub.history` accepts up to 40 actions per page.

## 0.8.12 — 2026-10-26

- **Remote chats that use this computer's provider no longer fail with "unsupported or oversized request".** Messages Xerxes writes into a chat itself (goal rounds, reminders, empty-reply nudges, sub-agent results) carry a tag naming who wrote them. The local provider relay accepted only a fixed set of message fields and refused the whole request when it saw that tag, so once such a message was in a remote chat's history, every later turn through the relayed provider failed. The relay now accepts the tag, refuses an unknown value, and leaves it out of the model request. Both the remote host and this computer need 0.8.12, since each checks the request.
- **SSH chats move back to the server's own sign-in.** Only a brand-new SSH chat used to check whether the host's own Claude Code sign-in works, so a chat that had once run through this computer stayed "via this Mac" for good, even on a host with a working login. Now, whenever such a chat is idle, the app checks the host again and moves the chat there when its sign-in works. A chat you explicitly put on this computer ("Use via Mac") stays there. Settings also offers **Run on the server** for a relayed chat whose host reports a working sign-in. The host confirms the switch through `set_model {host_credentials: true}`; an older host that does not confirm keeps the chat on this computer, so a half-finished switch can't happen.

## 0.8.11 — 2026-10-25

- **Remote runtimes match the app that installs them.** Setting up or updating a runtime on an SSH host used to install whatever was newest on GitHub `main`, so an app could put a runtime newer than itself on a host, and then could neither use it fully nor restart it. The app and the terminal UI now install their own release tag (`v<version>`); only a build with no matching tag (a development build) still uses `main`.
- **A newer runtime is never downgraded.** `runtime.status` now reports `daemon_version`. A client that finds a host already running a newer release leaves it running instead of replacing it with its own older one, so two clients of different releases cannot restart a host back and forth.
- **The runtime panel offers the action that works.** When the runtime is newer than the app, the panel now offers "Update the app" (in VS Code: update the extension and reload) instead of a "Restart workspace runtime" button that could never succeed.

## 0.8.10 — 2026-10-25

- **The chat right-click menu works again.** Copy ID, Delete and the other items in a chat's right-click menu sat underneath the menu's own invisible dismiss layer, so every click only closed the menu. The menu now sits above it, in the desktop app and the VS Code extension.
- **Delete asks inside the menu.** Deleting a chat now confirms in the menu itself ("Delete permanently" / Cancel) instead of a browser dialog, which VS Code webviews block silently. Copy ID uses the system clipboard API, with the old copy method as a fallback.
- **Release package restored.** 0.8.9 shipped without its `.tgz` because a test used a fixed date that passed on release day; that test now uses a far-future date.

## 0.8.9 — 2026-10-25

- **XERXES Watch.** The Hub owner can watch individual tasks from the desktop XERXES tab or the phone. A watcher on the Hub follows every step of a watched task without using a model: edits, tool calls and failures, test runs and failing test names, errors, running agents and context use. Live cards show it as it happens.
- **XERXES wakes only when a run looks wrong.** A repeating call, a stall, the same test failing three times, a burst of errors, nearly full context or a blocked goal wakes XERXES with everything that happened since its last look. An optional review every 5 to 60 minutes also judges whether the task drifted. Wakes are bounded per task, per problem and Hub-wide, and XERXES has a default token window when none is configured (`XERXES_HUB_WATCH_STALL_MS` sets the stall threshold).
- **Wake-ups stay narrow.** XERXES sees tool names and argument names, never argument values. A wake-up acts without Confirm only on the task it woke for, and only when the same owner's Autopilot is on for that workspace; anything else becomes a Confirm card. Phone notifications carry no task names.
- **macOS permissions check in the desktop app.** At start the app reads Accessibility, Screen Recording and Microphone without prompting, and offers to open the right System Settings page when computer use is missing one. Settings → macOS permissions lists each permission with Open Settings, Request where macOS allows it, Re-check and Relaunch. Computer-use errors now name the app that runs Xerxes instead of "the terminal app".

## 0.8.8 — 2026-10-24

- **XERXES Autopilot.** The Hub owner can turn Autopilot on per workspace from the desktop XERXES tab or the phone, with an optional standing instruction and expiry. XERXES then wakes on its own when a task asks a question, waits for a person, fails, gets blocked or finishes its goal, and checks in every 15 minutes on workspaces with a running task (`XERXES_HUB_AUTOPILOT_CHECKIN_MS`, 0 turns it off).
- **It answers questions and acts without Confirm.** Autopilot answers a task's questions with the recommended option, or as the standing instruction says, and asks the owner when a question is open-ended. It steers, stops and messages tasks without a Confirm tap, attributed to XERXES on behalf of the owner. Every action and answer posts a thread notice and pushes the owner; anything it will not decide pings the owner at once.
- **Permission approvals stay with people.** XERXES can never approve a command or edit: the Hub grants, the command router and the daemon each refuse it. Answering questions uses a new scope, `question.delegated`, that only Autopilot can hold; it cannot be stored as a grant, and agents with it still see permission requests redacted.
- **Bounded on purpose.** Wake turns run in a private Autopilot thread only the owner can open. A wake turn cannot start a task or change a goal or model on its own: those come to the owner as Confirm cards. Autopilot is limited to 12 wake-ups and 30 actions per workspace per hour, turns itself off when it expires or the enabler is no longer the owner, and tells the owner when it does.

## 0.8.7 — 2026-10-24

- **The Learned panel says where its count is.** The Skills & tools badge adds pending proposals and pending lessons together, but the panel gave no hint which sub-tab held them: with one pending proposal and the Lessons sub-tab open, it showed "No pending lessons" next to a badge of 1. Each sub-tab now shows its own pending count, and the panel opens on the one that has something waiting.

## 0.8.6 — 2026-10-24

- **Tool calls written as text with the `mcp__xerxes__` prefix run again.** On the Claude Code transport the prompt names Xerxes' tools `mcp__xerxes__<name>`, and a call the model wrote as text kept that prefix, so the registry refused it ("was not configured for this turn") and every such edit failed. The prefix is now removed when the remaining name is a tool the request offers; native calls were already mapped.

## 0.8.5 — 2026-10-24

- **An SSH host with its own Claude Code uses it.** A new SSH task used to relay every prompt through this computer's Claude Code sign-in, even when the host had its own working one. The desktop now asks the host first (`provider_list {with_readiness:true}`; only a state such as `ready` or `not_signed_in` is returned, never a token or path), runs the task on the host's sign-in when it works, and relays only when it does not, or when the host runs an older version. The composer then says "via ‹host›" instead of "via this Mac".
- **A tool call closed with the wrong end tag still runs.** On the Claude Code transport, a call whose JSON arguments were complete but that ended with a parameter, invoke or call-block close was shown in the reply as text and never ran. Those slips are now accepted once the arguments are whole; a tag only mentioned in prose is still text.
- The "missing Claude Code CLI" test no longer runs a real `bun add`.

## 0.8.4 — 2026-10-23

- **XERXES sees your remote machines, by three routes.** A remote can link out to the Hub (`xerxes hub link`), the Hub can dial it itself over SSH (`xerxes hub machines add-route --alias …`), and the desktop app shares SSH workspaces it is connected to as a last resort (`XERXES_HUB_SHARE=off` turns that off). All routes to one runtime are one machine with stable project ids; the Hub uses the best route that answers, never a route that reaches a different runtime, and moves back when a better one returns.
- **XERXES keeps answering when the Mac is off.** If the machine its model runs on is offline, it uses the same profile and model on another online machine and says so in the conversation.
- **The Thinking spinner stays up until XERXES answers**, instead of disappearing as soon as the message was stored.
- New Hub commands: `hub machines add-route`, `remove-route`, `attach`, and `hub trust`.

## 0.8.3 — 2026-10-23

- **XERXES feels like a chat.** Your message shows as soon as you send it, and while XERXES works you see the task view's "Thinking…" row with a clock. Long replies are part of the conversation instead of a small scroll box. A failed send puts your text back in the box.
- **Agents, Skills & tools, Artifacts and Scheduled jobs are full pages**, like XERXES: the header names the page, the task's message box is hidden (your draft is kept), and a slim bar has the description and a close button. Scheduled jobs used to open as a pop-up.

## 0.8.2 — 2026-10-23

- **VS Code: Neo matches the desktop.** The conversation and the message box share one 20px side inset, the message box is the desktop's (with the `❯` prompt and the full-size send button), and the toolbar sits under it without its own frame.
- **VS Code: every action is on the title bar.** Search, Activity, Usage and Export Transcript are icons next to New Task, History and Settings instead of hidden in the ⋯ menu. Switch Style stays in the command palette and Settings.
- "Show full goal" is a plain text link; it showed as the browser's default grey button.
- The To-dos label no longer wraps at its hyphen in Neo.

## 0.8.1 — 2026-10-23

- **Neo is the default style**, in the desktop app and now in the VS Code extension too. Its accent is purple. Classic is one click away: Settings → General → Style, or "Switch to Classic style" in ⌘K. Colour themes work in Neo. A background never shows in Neo; only its colours are used, and Settings says so.
- **VS Code: a Xerxes: Style setting** (Neo or Classic), a "Xerxes: Switch Style" command and a Style toggle in the extension's Settings page. Every open Xerxes view follows a change at once. High-contrast themes always keep VS Code's colours.
- **The XERXES tab is its own page.** The current task's title, status line and steer box no longer show under it. Replies render as Markdown, your messages are bubbles, and the composer is the task view's.
- **The app no longer restarts a shared runtime by itself.** A build mismatch used to trigger an automatic restart whenever the runtime went idle, so two clients with different builds (the desktop app and the VS Code extension) kept restarting each other's runtime and dropping unsaved chats. Now the app shows the warning and restarts only when you ask.
- A screenshot sent while a task is running now shows in the conversation; it was dropped when the runtime's acknowledgement arrived before the reply.
- Neo spacing fixes for the activity header and the message box.

- **Xerxes Hub.** A new always-on `xerxes hub` service lets you reach every workspace from your phone. It runs on a server or a Mac and is exposed through Tailscale Serve. Phones pair with a QR code and a comparison code and get a revocable device token. Server and provider credentials never reach the phone. Several people can join the same session: steers queue in order, the first answer to an approval wins, and every action is attributed and audited. Daemons verify each Hub command through a signed `hub_auth` envelope. A daemon that cannot verify one stays read-only.
- **Machines connect themselves.** `xerxes hub link <user@hub-host>` forwards this machine's daemon to the Hub over SSH from a background service. Every project the machine has chats in shows up on its own, and new ones appear live. Linking again keeps the existing tunnel, and the Hub keeps whichever connection to a runtime is actually live.
- **Phone app (PWA):** Inbox, Task, Xerxes and Usage tabs with live thinking, working and waiting states, image attachments and push notifications.
- **XERXES supervisor.** A third desktop tab and a phone tab where an agent lists, reads, messages, steers, starts and stops tasks across every workspace. Every change it proposes waits for a person to confirm it. It can never approve anything. You choose the machine, provider profile, model and thinking effort in the app, from what your machines publish. The model call runs on that machine, so its keys stay there. Push-to-talk and live voice are opt-in, and audio is never stored.
- **Desktop Settings → Hub & phone:** connect to a Hub, link this Mac and pair a phone with an in-app QR code. No terminal needed.
- **Restarts no longer stop your work.** A forced runtime restart used to bring back only sessions with an armed goal. A turn you started that gets cut off by a restart now continues once on its own in the new runtime.
- **The learning features are actually used now.** `session_search`, `lesson_record` and `lesson_recall` were registered but missing from the built-in agents' tool lists, so no model could call them. They are now visible with guidance on when to use them. A new learning-policy prompt layer says when to recall, record and search, and how lessons differ from memory.
- Reflection now defaults to `all`: besides goal endings, it also reviews turns with at least 25 tool calls or 20 minutes. Set `runtime.reflection: goals` for the old behaviour.
- The Workflow guidance says when to use `select()` (pick the best of several candidates against a baseline) and `expect_agents` (a run-count ledger).
- Desktop: an optional "Neo" style.

## 0.7.1 — 2026-10-21

- Long sessions remember more. The model can search its own full history with `session_search`, including turns that compaction summarized away (they are archived verbatim); the summary tells it the search exists. The summarizer now sees 1,200 characters of each tool result and 4,000 of each failure (was 400), and summary size grows with the context window (8K–32K before a turn, 2K–8K mid-turn, capped by the model's output limit).
- A failed automatic compaction no longer pauses the session: the full transcript is archived, then the oldest tool outputs are shortened (the newest 8 stay whole), with a warning naming why the summary failed. A manual `/compact` still reports the failure.
- GrepTool and GlobTool skip files listed in `.gitignore` (pass `include_ignored: true` to search them). Grep handles files up to 8 MiB and says how many larger files it skipped.
- Notebook editing (`NotebookEditTool`) is available by default.
- Sessions on a plan (Claude Code, Codex, GitHub Copilot, Anthropic signed in without an API key) show "Included in plan" instead of a dollar figure, and plan-paid models stay out of spend totals. `cost_basis: "subscription"` marks them on the wire.
- New `bun run --cwd xerxes playground:recall` measures whether facts stated early in a session survive several compactions.

## 0.7.0 — 2026-10-21

- Steer with screenshots: a message sent while a task runs can now carry images. They reach the model at its next step with your text (an image alone works too), use the same checks and size limits as a normal send, are kept with a steer saved for the next turn, and show in the chat with their thumbnails. `turn.steer` accepts optional `images`; text-only steers are unchanged.
- An agent's tool calls fold behind one "Tool calls" header, closed by default, with how many are running or failed. A busy agent's hundreds of calls no longer push its summary and output out of view.
- The agents card header keeps "2 working · 36s" at the right edge instead of mid-card.
- Pasted images get their own full-width row above the message text and scroll sideways, instead of pushing the text further right with every paste.

## 0.6.53 — 2026-10-21

- Same product code as 0.6.52, released so the Linux `.tgz` package can be attached. The remote Bun install tests now build their fixture archives in-process instead of calling `zip` and `bsdtar`, which GitHub's Ubuntu runner and many Linux hosts don't have. The full check passes on Linux, macOS and Windows.

## 0.6.52 — 2026-10-21

- `/xerxes` reviews what Xerxes learned. The desktop has a Learned panel (Proposals and Lessons tabs), in-chat proposal cards and a pending badge; in the TUI, `/xerxes` alone opens a review overlay, a "to review" chip shows pending items, and proposal notices stay until dismissed. Typed subcommands: `proposals`, `show <id>` (readable, or `--json`), `approve`, `reject`, `lessons [cue]`, `lessons approve|reject|rollback`, `improve` (budget preview only).
- Lessons need evidence: `lesson_record` cites a successful tool call (checked by the host) or a reported test result. Approved lessons that match the task are added to the turn context, bounded and with their evidence.
- When a goal finishes or is blocked, Xerxes may propose one skill, agent or plugin-idea improvement that quotes the transcript as evidence. Nothing is applied until a human approves it. Set `runtime.reflection` or `XERXES_REFLECTION` to `goals` (default), `all` (also long turns) or `off`.
- `/skills lint` and `skill_manage` report every authoring problem at once; skill bundle writes are all-or-nothing. All bundled skills now pass lint (64 fixed at the source); a user copy that overrides a bundled skill shows as one info note.
- Workflow: `expect_agents` ledger with duplicate-label checks, preflight before large runs (daemon, ACP and one-shot), and a blind `select()` helper. Opt-in `playground:improve` evaluates harness edits against the hard-task battery with a declared budget.
- One `[ACTION]/[OBSERVATION]/[ERROR]` transcript format for compaction, titles and reflection; a clipped preview says it was clipped and gives the original size. An always-on prompt budget warns once per chat and never truncates.
- Fix: a TUI on a host with one very long chat lost its connection every 1.5 s. Session lists now ask for summaries only, and an oversized reply fails only that request instead of closing the connection.
- Fix: nested git repositories and generated review/report files under `.xerxes/` are no longer sent as project context on every turn.
- Fix (Linux): providers saved by rename now sync, and the file monitor notices same-size writes. The release CI passes on Linux again.
- Theme and appearance changes now apply to every desktop window and SSH view. Large session files are much smaller: subagent snapshots, workflow runs and goal history move to an append-only metadata sidecar (nothing is dropped).

## 0.6.51 — 2026-10-20

- Plugins: tools carry their own description and JSON-schema parameters; `/plugins uninstall` and `/plugins reload` (no restart needed); plugins can add slash commands; installed plugin tools now actually reach the main session and the full-access subagents (`plugin_*` in agent tool lists).
- The model can manage plugins with `PluginManageTool`. Every change asks for approval, even in accept-all; installs are temporary unless kept; the plugin's own tests must pass first. A plugin installed mid-turn is callable at the next step.
- Plugins run in their own `bun` process: a hung or crashed plugin is restarted and never takes Xerxes down. Declared `env` is enforced (plus `PATH`, `TMPDIR`, `LANG`); `network` guards `fetch` only; `filesystem` is shown, not enforced. This is a guard rail, not a sandbox.
- Encrypted per-plugin secrets, set from a terminal (`xerxes plugins secret set`) or the desktop Plugins tab, never through chat. Trusted project plugins under `.xerxes/plugins/` (`/plugins trust`), loaded before the first turn. Per-tool usage numbers, `/plugins export`, and git installs that preview before a one-time confirmation. Xerxes suggests `/plugin-creator` when the model repeats the same shell command.
- A conventional `<workspace>/plugins` folder is no longer loaded without a trust decision.
- Disconnects: the runtime records why it restarted, shut down or crashed (`~/.xerxes/daemon/exits.jsonl`), warns every client first, and `/daemon status` shows the last reason. A TUI whose chat had no finished turn when the runtime restarted opens a new chat instead of stopping on "saved conversation is missing".

## 0.6.50 — 2026-10-11

- An agent title longer than 48 characters is shortened instead of refusing the spawn. A title is a label, but the schema rejected it, and one long title in a `SpawnAgents` batch failed all six agents in it ("agents[3].title: must be at most 48 characters").

## 0.6.49 — 2026-10-10

- Claude Code keeps its prompt cache in a task that already holds large screenshots. Images pasted before 0.6.44 (3600px, and one 7.6 MB) were resized by Claude Code on every request, and a task re-wrote its whole 680K conversation each round (3% cache hit). The adapter now scales any image over 2000px or the API's size limit itself, the same bytes every time, so the cache extends from round to round. It uses pure-JavaScript decoders (fast-png, jpeg-js), the same on every host.

## 0.6.48 — 2026-10-10

- The agent can resume a workflow run instead of starting it over: `Workflow` with `resume=<workflow_id>`. Agents that finished return their saved results at once, agents that failed, were stopped or timed out continue in their own conversation, and only new work starts new agents. The run's script is saved with the task, so a resume can omit it, or pass an edited one.
- A failed agent is retried with `SendMessageTool` under the same id, keeping its conversation, including agents from earlier turns or from before a runtime restart; the tool now says so.

## 0.6.47 — 2026-10-10

- A task waits for the network to come back instead of failing. A stalled stream ("no chunk received within 120000ms") got five tries and then failed the agent; it is now treated like a refused connection and retried, 1s, 2s, 4s, 8s, 16s and then every 30s, until the provider answers or you stop the task. A dropped connection reads as silence: a half-open socket, or Claude Code retrying the API by itself.
- Claude Code giving up on a connection ("API Error: Connection refused … (ECONNREFUSED)", after ten of its own tries) is treated the same way.

## 0.6.46 — 2026-10-09

- Claude Code models call tools natively. Xerxes declares its tools to `claude -p` over a loopback MCP endpoint, so a call is a real tool_use and the API itself ends the reply there. With the text protocol, a reply ended only when the model wrote the block close, and `claude -p` has no stop sequences: one subagent wrote 1,336 calls and 2,673 blank lines in a single 23-minute reply, and two more ran away the same way. Xerxes still runs every tool itself, through its own permissions and policy; Claude Code runs with `--permission-mode dontAsk` and never executes them. If Claude Code cannot reach the endpoint, that request falls back to the text protocol.

## 0.6.45 — 2026-10-09

- An attached image reaches the model. A detailed render pasted as a 7.6 MB PNG was over the API's 5 MB image limit, and the model saw only a placeholder. An image still over the limit after scaling to 2000px is now sent as a JPEG small enough to fit.

## 0.6.44 — 2026-10-09

- Claude Code keeps its prompt cache. A task with a pasted screenshot fell to a 26% cache hit: every round re-wrote the whole conversation (500K tokens) and read back only the system prompt. Two causes, both measured through `claude -p`:
  - Claude Code resizes an image wider than 2000px itself, and a resized image stops the cache from extending. Pasted and dropped images are now scaled to 2000px on their longest side before they are attached; the API scales them to 1568px anyway.
  - The API looks back only 20 blocks from a cache marker. Each tool result was its own block, so a step with 19 or more calls re-wrote everything on the next round. One step's results now share a block.

## 0.6.43 — 2026-10-09

- An attached image shows whole above your message, at a readable size, instead of as a small cropped thumbnail inside the bubble.

## 0.6.42 — 2026-10-09

- An image you attach shows in your message, in the desktop app and VS Code: when you send it, and when the task reloads. History keeps a screenshot up to 256 KB inline; a larger one shows as "[image omitted: N KB]" after a reload, while the model always received the full image.

## 0.6.41 — 2026-10-09

- A monitor reaction runs until its watch ends, not 60 seconds. A reacting watch without an explicit timeout, including "tell me when this command finishes", cancelled its reaction turn after 60 seconds ("Reaction deadline exceeded"), so on a large-context model the turn was stopped before its first round finished. A reaction is a turn, bounded by the turn's own limits, Stop and the watch's lifetime; an explicit timeout can now be up to the watch's 24 hours instead of 2 minutes.

## 0.6.40 — 2026-10-09

- Paste or drop images into the message box, in the desktop app and VS Code. A screenshot shows as a thumbnail you can remove and is sent with the message; the runtime already accepted images, but the message box never sent any. While a step is running, images wait for it to finish, because a steer carries text only.
- The VS Code release build keeps each verified Bun download, so a dropped connection costs one file instead of the whole build.

## 0.6.39 — 2026-10-08

- VS Code: the runtime update notice is readable. It used the theme's warning fill without the text colour paired with it, so light text sat on a pale yellow; it now uses the editor widget surface and text, with the warning colour as its edge.

## 0.6.38 — 2026-10-08

- VS Code shows when the runtime it is talking to is older than the extension. The runtime is shared, so reloading a window reconnects to the one an earlier install launched, and an update that was waiting on running work was invisible: a 0.6.33 runtime kept serving after 0.6.37 was installed, and none of the fixes in between ran. The view now says the update is pending, what it waits for, and offers Restart now.

## 0.6.37 — 2026-10-08

- Compaction works for OpenRouter models with a vendor prefix (`mistralai/mistral-large-4-0`) on every path — `/compact`, the check before a turn, and subagents — not only mid-turn. The summary request asked the bare provider registry which provider owns the model id, only to choose a reasoning hint, and `mistralai` is an OpenRouter vendor, not a provider; every compaction failed with "unknown provider prefix 'mistralai'". The client is already routed by the session's profile, so an id the registry cannot place now goes without the hint.

## 0.6.36 — 2026-10-08

- Compaction waits for the threshold the context meter shows. It reserved the model's whole output ceiling before applying the threshold, and for a model whose ceiling is half its window (Mistral Large 4: 262K of 524K) that compacted a task at 40% full, every round. The threshold is now a share of the window, and each round's `max_tokens` is fitted to the room the window has left, so a long prompt no longer makes a request that exceeds the window. Only a `max_tokens` you pin is still reserved.

## 0.6.35 — 2026-10-08

- Compaction during a turn reaches the provider the task uses. It resolved the provider implicitly, found none on that path, and fell back to the default connection, which read an OpenRouter vendor (`mistralai/mistral-large-4-0`) as a provider prefix and failed with "unknown provider prefix 'mistralai'". The turn now hands compaction its own session.

## 0.6.34 — 2026-10-08

- Compaction is visible: the composer shows its progress ("Compacting: summary request 2…") with the working ring, and says the task will take messages when it finishes. It used to show nothing while the task was busy, and a send went nowhere.
- VS Code: the working and compacting status line lines up with the message box in a wide view instead of drifting into a centred column.
- A request stays alive while the runtime keeps reporting progress. A multi-minute `/compact` failed with "rpc timeout: slash (120000ms)" and dropped the connection, which cancelled the compaction; a runtime that goes quiet still times out at the deadline.
- VS Code: one conversation column — replies, your messages, status, to-dos and the message box share its width and edges, full width in a sidebar and a centred column in a wide view, instead of 760px replies beside full-width everything else.
- VS Code: a wide view (a full window or wide editor tab) shows the task's activity beside the conversation — status, steps, context, to-dos, goal and agents.

## 0.6.33 — 2026-10-08

- Claude Code compaction finishes. Claude Code's output cap covers thinking as well as the reply, so a compaction summary's 2,048-token cap left opus nothing to write after it thought, and compaction failed with "summary did not finish (length)". With thinking on, the model's own reported output limit now stands, as the Anthropic path raises its cap past the thinking budget; with thinking off, the cap is exact.

## 0.6.32 — 2026-10-08

- Compaction aims at what the context meter will measure. The meter scales its estimate by each task's measured calibration and adds the system prompt and tools; compaction was given the raw budget, so a task calibrated at 3.8x read 206% full while compaction judged it to fit, shed nothing, and every turn stopped with "Context remains above the automatic compaction threshold".

## 0.6.31 — 2026-10-07

Claude Code replies that end where their tool calls end.

- Claude Code is asked to put a step's calls in one `<tool_calls>` block and close it, and the reply ends at the close — what the API's stop sequence does, which `claude -p` lacks. One reply had run on past its calls for 135,461 tokens and 1,176 reads of one file, which filled the context and broke the task.
- A request is one model response. When a response hits the output limit, Claude Code quietly asks the model to continue; Xerxes no longer takes that continuation as part of the reply.

## 0.6.30 — 2026-10-06

- Compaction makes room when a single tool round is bigger than the model's window. One Claude Code task held 1,176 calls in one round (1.25M tokens); summarizing could not split the round from its calls, so `/compact` answered "Nothing to compact" and every turn overflowed. The oldest tool results now give way to a one-line note ("result omitted to fit the context window"), each call keeps its result, and the newest results and every user message stay as they were — 1.25M tokens down to about 96K for that task.
- A compaction that made room without a summary is no longer discarded for having no summary.

## 0.6.29 — 2026-10-06

Claude Code tasks that compact before they overflow, and long histories you can scroll back through.

- Claude Code reports each model's window on every reply; Xerxes now uses it, so a plain alias such as `opus` compacts ahead of time instead of running into "Prompt is too long". A size you set yourself still wins.
- When the conversation does not fit and automatic compaction cannot make room, the stop message says why instead of dropping the reason.
- A failed run notice names its failure ("Monitor reaction stopped before completion: …") instead of its id.
- "Show earlier conversation" keeps loading until something new appears: a stretch of tool calls folds into one line, so a page of them used to change nothing on screen. A task that fits the view loads earlier history when it opens, so there is something to scroll back to.
- The folded tool line counts every call (Claude Code reuses call ids) and says when one file was read over and over ("Read 1 file 1,091 times").
- Scrolling up while a reply streams stops following the newest text at once.
- VS Code: the view's files carry a build stamp, so an updated extension never shows a cached old view.

## 0.6.28 — 2026-10-06

- VS Code: the to-dos and queue bar sits a step above the message box instead of touching it, with the box's corners and its text in line with the message.
- VS Code: Settings has Agent intelligence (the light, balanced and smart tiers) between Models & Providers and Permissions.

## 0.6.27 — 2026-10-06

- The agents card's batch header spins while its agents run, instead of showing a still icon above spinning rows. It stops with the rest when reduced motion is on.

## 0.6.26 — 2026-10-05

Xerxes in VS Code: a chat in the sidebar, on the Visual Studio Marketplace.

- The **Xerxes Agents** extension (`erfanzar.xerxes-agents`) is a chat view like Claude Code's or Codex's: the task title is a searchable history, the message box holds the add-files, approval, plan, model and context controls, and the colours and fonts follow your VS Code theme.
- Files open in the editor, a file's changes in VS Code's diff, and Git in Source Control; **+** adds files through VS Code's file picker. New task, history and settings are the view's title-bar buttons; activity and usage are in its menu. Settings is one page: providers, models and approvals.
- The Bun runtime ships inside the extension, one package per platform (macOS, Linux and Windows), and under Remote-SSH it runs on the remote machine.
- If another copy of the extension is installed (an earlier build under a different ID), its buttons no longer just appear twice: the extension names it and offers to uninstall it.
- `bun run publish:vscode` builds every platform, publishes to the Marketplace and attaches the packages to the GitHub release.

## 0.6.25 — 2026-10-03

SSH tasks that keep running through your Mac when the link drops, and task switching without reloads.

- A task running through the Mac's provider is re-linked automatically after a dropped SSH link or an app restart, even mid-turn, and the desktop keeps retrying until it is back. The running turn waits (about 40 s of retries) and continues instead of failing. The server still discards a dropped binding; only an explicit re-link of the same provider and model restores it, and a revoke still stops at once.
- The badge shows "Reconnecting to this Mac…" while it restores the link instead of "access ended", and names the provider.
- OpenRouter: thinking off sends an off effort only when the model reports one. Models that report nothing got `effort: none` and failed with 400 on routes taking only low/high/max.
- Switching between tasks of an SSH workspace while one runs brings forward the view already showing the task instead of opening a new view, a new SSH connection and a full reload each time.

## 0.6.24 — 2026-10-03

SSH providers that work as expected, Claude Code installed automatically, and a cleaner Providers list.

- On an SSH workspace, ChatGPT/Codex and Claude Code are marked "runs on this Mac"; choosing one moves the task onto the Mac's sign-in instead of the host's empty copy, and renewals keep that choice. The list shows the provider a task really uses ("via this Mac") and the host's own default separately.
- A provider added or changed on the Mac reaches a connected SSH host within a second, and opening a task re-syncs as a backstop.
- Choosing Claude Code installs it through Bun when it is missing; a copy Xerxes installed is updated at most daily (Anthropic's own installer updates itself). Set XERXES_AUTO_INSTALL_CLAUDE_CODE=0 to turn this off.
- The Providers list is a set of cards: name and status, model, one Use action, and quiet edit/delete tools.
- Settings and other dialogs are solid instead of see-through.
- The welcome ring keeps moving instead of stopping after nine seconds, and a frame dropped while the window was hidden can no longer stop it for good.

## 0.6.23 — 2026-10-03

Your providers work on SSH workspaces automatically, and you can always see when a task runs through your Mac.

- Keyed providers: a host that never chose a provider now starts on the Mac's active one (or the first copied one that works) instead of an empty model list. A key rotated on the Mac replaces the copy on the host; the host's own model and limits stay.
- ChatGPT/Codex and Claude Code: their logins are not copied (a copy would sign one machine out, or live in the Mac's keychain). New SSH tasks automatically send their model requests through the Mac's own sign-in, renewed before the eight-hour limit and resumed after a reconnect. Tasks already run on the host's providers are left alone. Claude Code can now use this route, running on the Mac as a model only with its tools off.
- A composer badge shows "via this Mac" while a task runs through your Mac, pulses while a request is in flight, and turns into "Mac access ended" when the connection is gone. Hover for the provider, model, request count and last error; click to inspect or stop it.

## 0.6.22 — 2026-10-03

Check for Updates works again.

- Check for Updates… and the automatic update prompt never reached the window: the check ran in the background and its answer was dropped, so clicking it showed nothing and a new version was never offered. Both now show, and a desktop build without the update channel says so instead of staying silent.
- Installed 0.6.21 or earlier? Install this version once from the release page; later updates are offered in the app.

## 0.6.21 — 2026-10-03

Remote workspaces set up on servers without curl.

- Remote setup installs Bun itself instead of running Bun's curl-only installer. It picks the official build for the server (Linux or macOS, x64 or ARM, musl, CPUs without AVX2, Rosetta), downloads it with curl or wget, checks it against Bun's published SHA-256 sums, and unpacks it with unzip or bsdtar.
- When something essential is missing, the connection error names the one tool to install.

## 0.6.20 — 2026-10-03

Remote workspaces on a non-standard SSH port.

- The remote workspace form has a Port field, and an SSH host may be written as `user@host:port`; `/machine add` in the terminal accepts the same. Folder browsing, setup, the tunnel and runtime updates all use the port.
- Connections still use key-based login and a known host key. To set up a password-only server once, run `ssh-copy-id -p <port> user@host`.

## 0.6.19 — 2026-10-02

Reliability release, round 2: 55 more bugs, each confirmed by an independent check and fixed with a test that fails without the fix, including two regressions from 0.6.18.

- Messages and sessions: a message sent between goal rounds is no longer dropped. Renaming, saving, compressing or undoing another chat no longer switches this window to it. Unsaved edits in the Files editor are no longer lost when the panel closes or changes. Session cost now counts cached tokens.
- Approvals and questions: a hidden approval card can be brought back instead of leaving the turn waiting forever. Approvals from goals resumed after an update, monitor reactions and schedules can be answered, and an answer clears the card in every window.
- Channels: Telegram turns can ask and be answered (/approve, /deny, /answer, or a plain reply; in a group, address the bot, e.g. /approve@YourBot). /stop reaches a running turn, long replies are sent in full, context survives restarts, and group commands addressed to the bot work.
- Startup and extensions: a broken managed plugin no longer stops the runtime from starting. Reloading skills or plugins no longer hides a running turn, skill commands run in the session's workspace, and block-scalar skill descriptions parse.
- Schedules: one running job no longer blocks the others, cancelling a one-shot run no longer reschedules it, and follow-ups no longer time out while queued behind your own turn.
- Terminal UI: a prompt sent while switching sessions goes to the right one, a pending approval shows when you switch to its tab, and /undo removes the undone exchange.
- Providers: Codex turns retry a dropped connection and handle its final event. A stored Anthropic subscription token is no longer sent to other Anthropic-compatible providers. Unknown finish reasons are no longer fatal, and parallel agents no longer race on OAuth refreshes.
- Context: compaction and limits follow the profile the session runs on, images are no longer counted as huge text, and a token-capped goal is not blocked by one transient failure.
- This week's features: finished workflow agents are not delivered twice, the memory guard no longer over-counts shared memory on Linux or reports a reused process id as stopped, and structured agent results keep every field.

## 0.6.18 — 2026-10-02

Reliability release: 46 bugs found by a whole-codebase review, each confirmed by an independent check, fixed with a test that fails without the fix.

- Messages and sessions: a turn that was running when the app quit, crashed or updated is recovered on reopen, including a brand-new session's first turn. /undo and /retry after a compaction no longer wipe the session. Opening a chat mid-turn, or reconnecting, no longer hides, duplicates or reorders messages. A save conflict no longer leaves a window on a hidden empty session. A damaged pre-compaction archive no longer makes a session unopenable.
- Goals: after a runtime update every armed goal continues, not only the session you reopen. A steer sent while a turn is saving is applied. A forced restart no longer drops the goal.
- Agents and workflows: agents are not lost or merged after a restart, and retries keep their settings and count correctly. Reconnecting an MCP server or changing LSP settings no longer kills running agents. Workflows no longer fail at a hidden 100-agent cap, and an agent's background commands end with it.
- Claude Code: tool calls are no longer cut at a literal "</function>" inside their arguments, a reply is no longer swallowed after markup mentioned in prose, and a call cut off by the output limit is not run half-written.
- App and SSH: windows can be closed, reloading a window keeps its own session, and windows restore on Windows and Linux. A dead remote runtime is restarted instead of reconnecting forever, and connecting no longer overwrites the server's own provider settings.
- Tools: large command output keeps its beginning and its final error lines. An agent's own file append no longer blocks its next edit, and agents no longer evict each other's read-before-edit records.

## 0.6.17 — 2026-10-02

- Memory guard: an agent command, with everything it starts, is stopped once it uses more than a limit (default: half the computer's memory; GPU memory counts on macOS). The agent is told why and how to run less at once. Set the limit, or turn it off, in Settings → General.
- Desktop: opening a chat shows your latest message. A chat opened on its newest 100 actions, and a goal or workflow session can run hundreds of tool actions after the last thing you said, so the conversation looked lost. It now pages back until your last message is on screen; the button reads "Show earlier conversation".

## 0.6.16 — 2026-10-01

- Claude Code: a reply rejected with "The model's tool call could not be parsed" is retried (twice at most) with a note telling the model it used the native <invoke> syntax and must call tools as <function=NAME>{json}</function>. Sonnet slips into the native form in long, tool-heavy agent runs, and each slip used to fail the whole agent. Text already shown is not repeated.

## 0.6.15 — 2026-09-30

- Agents: a reply with no text and no readable tool call no longer ends an agent as "completed without a final response". After tool work, the agent is asked again (twice at most) to call a tool in the required form or give its answer. Workflow agents on Claude Code hit this after large tool results.
- Settings → Agent intelligence: point the light, balanced and smart tiers at any provider, any model (from the provider's list or typed in) and any reasoning effort that model supports, and choose which tier new agents use.
- Updates: the app checks for a new version every five minutes. "Check for Updates…" now says when you are up to date instead of showing nothing, and "Not now" keeps a version from reappearing until you ask or relaunch.

## 0.6.14 — 2026-09-30

- Compaction: a long session's summary no longer grows until compaction cannot make room. Each pass used to keep the previous summary word for word and add the new one after it; a goal session reached a 25K-token summary against a 2K budget and its turns failed with "Automatic compaction could not make room". Once the carried summary and the new one pass twice the budget, they are folded into one summary. The full history stays in the pre-compaction archive.

## 0.6.13 — 2026-09-30

- Tools: a large file can be read and edited. ReadFile refused any file over 256 KB, even a 50-line window of it, and since an edit needs a read first, such a file could not be edited at all. Windows of any file up to 32 MB now read normally; only a whole-file read (limit=-1) keeps the 256 KB limit.
- Agents ask with clickable choices. AskUserQuestionTool takes `options` (recommended first); the desktop shows them as buttons with number keys plus a field for your own answer, and the question text renders as Markdown. The daemon used to drop options from the plain question form.
- Desktop: a question's options are single-choice; a second click moves the choice instead of sending both.

## 0.6.12 — 2026-09-30

- Desktop: a new task no longer shows the task it replaced. After switching, a window could keep asking the runtime about the previous task, so the new one showed that task's goal, background jobs and model time. It now always uses the task the runtime says it opened, ignores answers meant for the task it left, and a finished turn's totals only reach the window still showing that task.
- Desktop: the side panel's tabs no longer overlap when it is narrow. They keep their width and scroll, the open tab stays in view, and only an edge with hidden tabs fades.

## 0.6.11 — 2026-09-30

- Desktop: the side panel's edge runs unbroken around its rounded corners, and the resize divider beside it no longer draws a second line through the gaps above and below the panel (it still highlights on hover).

## 0.6.10 — 2026-09-29

- Desktop: a workflow agent's full output shows in the inspector. Agents in a workflow used to be saved with only their first 2,000 characters; they now keep up to 16,000 like any agent, and only the oldest agents of a very large run are trimmed. Trimmed output is labelled as such.
- Desktop: an agent's structured result (a workflow schema answer) shows as labelled fields instead of one line of JSON, and its output is pretty-printed.
- Desktop: workflow phase headings line up with their agents, and the inspector's "All activity" link points back.

## 0.6.9 — 2026-09-29

- Desktop: the Files panel lists dot folders and files (.github, .vscode, .env.example…); only .git and .DS_Store stay hidden.
- Desktop: a rendered Markdown file fills the preview and scrolls as one page; it was capped at 380px, which cut long files off at the first big code block.
- Desktop: with a transparent background, the side panel's corners no longer show a sliver of bare desktop beside the conversation.

## 0.6.8 — 2026-09-29

- Desktop: "Restart workspace runtime" works while the runtime is busy. The popover names what is still running and offers Restart now; an active goal picks up again on the new runtime (older runtimes are shut down and the goal is resumed).
- Desktop: a clearer icon for the Agents chip and card, and the Tasks / Agents switch is a proper segmented control instead of a bent underline.

## 0.6.7 — 2026-09-29

- Desktop: the app updates itself from GitHub releases, with your permission.
  It checks at startup and every six hours (and from Xerxes Agents › Check for
  Updates…), shows the new version and its release notes, and asks: Install and
  restart, Not now, or Skip this version. On yes it downloads the installer,
  checks it against GitHub's published SHA-256, verifies the app's signature,
  and swaps it in when the app quits, then relaunches. Development builds and
  unwritable Applications folders get the release page instead.
- Desktop: reopening the app during a long turn no longer hides what that turn
  already did. The conversation only catches up when a turn ends, so a goal
  round that ran for hours looked like it had lost its last several steps
  until it finished; the runtime now serves the running turn's messages to a
  client that attaches mid-turn.

- Agents: an **Agents** chip beside Plan in the composer (and `/delegate`):
  **Off** works alone, **Auto** (default) fans out when work splits and asks
  once before a run of more than about ten agents whether to be budget-minded or
  thorough, **Eager** delegates whenever work can split, with a verify step.
- Agents: the model gets a playbook for choosing between working alone, one
  agent, a batch and a Workflow — reviews, sweeps, migrations, research,
  claim-checking, competing debugging theories and benchmark matrices each have
  a shape, and the costs of fanning out are spelled out.
- Workflows report their cost at published prices; the run's card shows it.
- Git: **Review** runs large changes as a find-then-verify workflow (a reviewer
  per slice, a skeptic per finding) and reports how many findings survived.
  **Create PR** runs the project's checks and writes a sectioned description:
  summary, changes by area, behaviour changes, how it was tested, risks and
  rollback, follow-ups.

## 0.6.6 — 2026-09-29

- Desktop: agents and workflows stay visible in the conversation. They used to
  fold away with the tool calls around them; now only the tool calls fold.
- Desktop: the agents card follows Claude Code's shape — "Running 4 agents…"
  over a tree, one branch per agent with its model, tool uses, tokens and
  time, and under it what it is doing now or "Done (15 tool uses · 23.4K
  tokens · 1m 13s)"; "+N more tool uses" opens its latest calls in place.
  Workflows keep their phases, progress bar and dot grid for large runs.
- Desktop: workflow runs get their own card in the Activity panel, by phase;
  the Agents list keeps the agents started outside a workflow.
- Agents' live activity reads as a command line ("Running env
  JAX_PLATFORMS=cpu,mps python bench.py") instead of "cmd=env, args=…".

## 0.6.5 — 2026-09-29

- Runtime: an update no longer waits forever behind an armed goal. It holds
  the next goal round, installs when the current one ends, and the fresh
  runtime re-arms the same goal and carries on. 0.6.3 had stopped restarts
  while a goal was armed, so a long-running goal kept the old runtime (and
  new tools such as Workflow) indefinitely. The sidebar says "Update after
  this goal round" meanwhile.
- Desktop: a steer leaves "Queued messages" as soon as the model receives it.
  It used to stay there until the turn ended, which in a goal round can be
  hours after the model had already answered it.

## 0.6.4 — 2026-09-29

- Agents: a `Workflow` tool. The model writes a short script with `agent()`,
  `parallel()`, `pipeline()` and `phase()` to fan work out to as many
  subagents as the job needs (reviews, audits, migrations, find-then-verify),
  picking a model per agent and getting structured results back. The script
  runs in its own process without provider keys; stopping the task stops the
  script and every agent it started.
- Agents: the model delegates on its own initiative and matches the model to
  the job, using a new prompt section that lists the models each configured
  provider reports (with published prices) so mechanical work can go to
  cheaper, faster models.
- Desktop: the in-chat agents card is rebuilt for one agent to thousands. A
  workflow shows its name, phases, each agent's model, what it is doing right
  now and its clock; large phases draw as a dot grid with rows only for agents
  still running or failed. Spawn batches are no longer cut at 24 in the card.
- TUI: a Workflow row shows its run's phases, tallies and live or failed agents.
- Runtime: compaction now fires on the provider's real prompt size. The context
  estimate ran about 1.8x low on code-heavy Claude transcripts, so a 1M window the
  meter put near half full was rejected as full and auto-compaction never started.
  Each round's reported prompt tokens now calibrate the estimate, which is kept on
  the session for the pre-turn check and the context meter.
- Runtime: a long goal round can overflow and compact more than once. The
  compact-and-retry was spent once per turn, so the second overflow in an
  hours-long round blocked the goal.
- Runtime: Stop takes effect at once. A tool that ignored the stop (a
  `check_command` waiting up to a minute on a background build) held the turn
  open; interruptible tools are no longer awaited after a stop, and
  `check_command`'s wait ends on it.
- Desktop: Escape needs a second press within two seconds to stop a running task.
  One stray press (reaching for a screenshot shortcut) cancelled the task and every
  agent it had spawned; it now shows "Press esc again to stop". The Stop button is
  still one click.
- Desktop: connecting to an SSH workspace copies this Mac's key-based provider
  profiles (OpenRouter, Z.ai, Kimi and the like) to the host, so they work there
  without re-entering keys. The host's own profiles and selection are kept;
  Claude Code and ChatGPT sign-ins stay per machine.
- Providers: the built-in Claude Code profile is now `claude-code` instead of
  `cc`. Saved profiles and selections migrate on load, and `cc` still resolves
  for older sessions, `/provider cc` and `cc/<model>` ids.

## 0.6.3 — 2026-09-29

- Desktop: much lower energy use. Every workspace page a window has opened kept
  listing all saved and live sessions every five seconds, even when hidden; with
  several workspaces open that polling dominated the runtime's CPU. Hidden or covered
  pages now skip it and catch up when shown, an unfocused window refreshes its lists
  every thirty seconds, and background output, agent and run pollers pause while hidden.
- Runtime: an idle-only runtime update no longer restarts while a goal is armed; a
  restart silently disarmed the goal and stopped autonomous work at its next round.

## 0.6.2 — 2026-09-28

- Usage: OpenRouter keys show credit left, spend today, this week, this month and
  all time. A new "By model" section totals the last 30 days per model from the
  runtime's own record of every task and subagent round, priced at published prices
  ("price unknown" when none exists).
- Providers: the model is optional when adding a provider. Left blank, the runtime
  asks the provider which models the key can use and starts on the first; an edit
  keeps the saved model.
- Desktop: command and skill suggestions, menus and pickers stay opaque over a
  transparent or image background.
- Desktop: the rail's Touched card expands in place, and clicking a file opens
  Session edits on that file's diff.

## 0.6.1 — 2026-09-28

- Desktop: fresh macOS installs open with the transparent window, system blur, an
  opaque chat column and see-through side panels; other platforms keep solid surfaces.
- README: a real screenshot of the desktop app replaces a design render that never
  loaded on GitHub.

## 0.6.0 — 2026-09-28

Desktop application
- Claude-style layout: list sidebar, one reading column, a composer with the
  repository bar (branch, diff, Review, Create PR), model, effort and a context ring.
- Dotted agent status orbs for tools, reasoning, writing and waiting, on one shared
  low-rate timer that stops when the window is unfocused, covered or settled.
- Files open and edit in place with rendered Markdown, save conflicts and revert;
  read, write and edit tool rows show their content inline.
- Themes and backgrounds (Xerxes default, Claude colours), working blur, a transparent
  mode, copy buttons on replies, chat deletion and Claude-sized type.
- Lower energy use: covered workspace views are throttled, stream updates are
  batched, and looping animations pause while unfocused.
- Running chats reattach after an update or reconnect instead of opening a new task.

Runtime
- Leased clients' turns and armed goals keep running while the desktop is away
  (a locked laptop, a dropped SSH link) and reattach on return.
- Goal rounds lost to transient provider failures retry after 1, 3 and 10 minutes
  instead of blocking the goal.
- Session recovery never splices journal entries from older compaction generations
  onto a compacted session; a live session that loses a save conflict is preserved
  under `sessions/divergent/` before the saved copy is reloaded.
- Claude Code: streams stay alive while a large tool call is written, tag-form tool
  calls parse, the system prompt is passed by file and the CLI is kept current.
- Goal evidence can cite the latest successful tool call; reasoning effort reports
  "default" rather than a false "off"; outdated SSH runtimes update when idle.

Terminal UI
- Welcome screen, transparent-mode panels, accurate status and turn durations;
  diff panel seeks land after layout.

## 0.5.0 — 2026-09-20

- Add a selectable transparent TUI background alongside Chrome styling.
- Reuse supported local providers for SSH tasks with one scoped setup approval;
  credentials and refresh stay local, with explicit expiry and revocation.
- Keep approved local models discoverable and usable by delegated agents.
- Continue finished spawned agents through SendMessageTool with stable identity,
  saved history, and ordered follow-up input.
- Persist model, mode, effort and permission choices atomically; preserve prior
  settings on save failures and restore task policy after daemon restart.
- Improve task navigation, history, output, cancellation and recovery behavior.
- Correct empty optional provider fields in model inventory.
- Avoid Linux watcher failures caused by unrelated Unix sockets by polling scoped
  file metadata; report unsupported Windows PTY runtimes without orphaned panels.


- Reconcile restored active-agent statuses with workers owned by this daemon.
- Show provider response waits explicitly and avoid generic working verbs during silence.
- Deliver compaction and retry progress before the first model output, and retain terminal errors from silent attempts.

- Show the compaction spinner for automatic and mid-turn summaries, preserve
  lifecycle statuses through the TUI adapter, and clear the indicator on failure.

- Bound compaction input chunks independently of the model context window and
  retry timeouts with smaller chunks, including mid-turn compaction.
- Identify automatic compaction failures explicitly while retaining the original conversation.

## 0.4.5 — 2026-09-09

- Explicit model selections now take precedence over intelligence tier hints when
  spawning agents; working-tree isolation accepts an explicit HEAD reference.

- Fixed saving custom agents whose names are derived from their filenames,
  including agents created by project setup.
- The custom-agent editor now lists and edits nested Markdown specialists and
  preserves valid declared names that differ from their filenames.
- Agent drafts without a discovery description now fail validation instead of
  saving successfully and silently disappearing from the runtime catalog.
- Background task creation now exposes, validates, and forwards worktree settings.
- Cancelling SSH setup returns promptly even if SSH ignores termination.
- A tunnel drop during renderer handoff no longer launches a TUI on a dead tunnel.

## 0.4.4 — 2026-09-09

- Added bounded SSH reconnects, manual retry, connection progress, and recovery of
  the last recorded remote session.
- Redesigned the custom-agent browser and added model-generated, editable drafts.
- Enabled automatic workspace snapshots before model turns and shell commands.
- Fixed automatic compaction checks inside long-running tool loops, bounded
  oversized compaction requests, and preserved compaction state across saves.
- Kept status RPCs responsive during compaction and extended the manual
  compaction timeout.

- Interrupted commands retain partial stdout/stderr and report cancellation with
  its available reason, instead of mislabeling valid arguments as a validation error.
- Added `/activity`: a unified panel for session shells/watches and workspace
  schedules, with elapsed times, output/details, stop/pause controls and brief
  completion/failure badges. Lifecycle events replace composer status polling.
- Bound provider profiles to conversations and inherited subagents. Model picker
  selection applies the provider and model together; GPT models cannot be routed
  to Kimi subscriptions. HTML provider error pages now show concise messages.

- Added live blue shell/watcher counts beside the composer settings, including
  while idle. Click a count to inspect background work; completed work clears.

- Remote workspaces now render locally over a private SSH-forwarded daemon
  socket. Tunnel failures return to the original local workspace.
- F7 collects changes on the daemon host and includes navigable untracked-file
  previews, with empty-file and binary-file handling.

- Fixed inline swarm status lists splitting comma-containing titles into phantom
  queued agents; saved transcripts reconcile titles with actual agent records.
- Added `TaskOutputTool` character pagination (`offset`, optional `limit`, up to
  8,000 characters). Follow the returned next offset to read complete saved
  reports without rerunning agents. For new work on a completed agent, use
  `AgentTool` with `resume` and `prompt`; `SendMessageTool` targets running agents.

## 0.4.3 — 2026-09-07

- Redesigned operational TUI dialogs, forms, empty states, and capability guides.
- Added SSH config host discovery, remote project folder browsing, and automatic
  installation and updates of managed remote Xerxes builds.
- Added Plugin Creator mode with native TypeScript plugin examples and Bun tests.
- Exposed custom-agent editing and skill/plugin controls, with project specialist
  discovery and Claude-style agent workflows.
- Improved goal configuration, provider/model discovery, reasoning visibility,
  session restoration, and attachment handling.
- Fixed bang-command output and exit codes; command results now receive a model
  follow-up and remain available when restoring the conversation.

## 0.4.0 — 2026-09-03

- Published the native distribution under the scoped npm identity
  [`@xsimurgh/xerxes-agents`](https://www.npmjs.com/package/@xsimurgh/xerxes-agents).
- Added Claude Code compatibility for project instructions, `/init`, shell mode, memory capture,
  hooks, project MCP, headless output formats, model fallback, and injected skills.
- Added timeout-driven command backgrounding and persistent PTY sessions with live terminal
  inspection and control from the TUI.
- Added a live spawned-agent roster with animated activity cubes, elapsed time, tool summaries,
  completion state, and restoration after session reattachment.
- Improved Agent View attachment, session-tab switching, reasoning-model pinning, provider-profile
  capability resolution, and full tool-argument summaries after resume.
- Corrected cumulative LLM/TTFT accounting and rejected fabricated Codex throughput samples from
  tool-only terminal events.
- Added provider-stream retries, fresh instruction-file overlays, and complete daemon-capability
  mapping across the TUI and desktop renderer.

## 0.3.0 — Native Bun/TypeScript migration

- Added the native runtime, CLI, daemon, session, streaming, API, and OpenTUI client paths under the
  Bun workspace.
- Replaced the handwritten RST/Sphinx documentation branch with Markdown sources and generated
  TypeScript API pages.
- Added native examples, installer, CI/release paths, and focused contract/parity coverage.
- Completed the Bun-only cutover: retired Python source, tests, tooling, playground paths,
  virtual-environment artifacts, caches, and distributions are removed; the frozen install,
  typecheck, full native test suites, build, release-package check, and Bun-only guard pass.

Project identity has shifted over time: originally `eLLM`, renamed to `AgentX`, then `Calute`, and now **`xerxes-agent`** with the native `xerxes` command.

---

## 0.2.6 — 2026-06-23

- Added the bundled `bug-bounty-hunter` multi-iteration swarm repair skill.
- Bumped the package/runtime version to 0.2.6.

## 0.2.5 — 2026-06-22

- Added the bundled `eternal-army` swarm-orchestration skill.
- Fixed skill discovery refresh for source checkouts and resilient frontmatter parsing.
- Tightened `/steer` delivery so queued guidance reaches the next provider request or is saved for the next turn.
- Bumped the package/runtime version to 0.2.5.

## 0.2.4 — 2026-06-19

- Replaced static/clamped tool-result handling with project-memory spillover plus agent-written summaries.
- Added context-window provisioning before provider calls and after tool batches.
- Tightened DeepScan so subagents save full findings to project memory and return only compact pointers.
- Bumped the package/runtime version to 0.2.4.

## 0.2.3 — 2026-06-19

- Fixed bare `/provider` with zero saved profiles so it opens the add-profile picker instead of returning dead-end text.
- Bumped the package/runtime version to 0.2.3.

## 0.2.2 — 2026-06-19

- Added the managed `~/.xerxes-venv` installer flow and terminal alias setup.
- Updated `xerxes update --force` to target the managed venv when present.
- Bumped the package/runtime version to 0.2.2.

## 0.2.1 — 2026-06-19

- Bumped the package/runtime version to 0.2.1.

## 0.2.0 — 2026-04-16

### Project rename and restructure

- **Renamed Python module** `xerxes_agent` → `xerxes` ([543fb74](https://github.com/erfanzar/Xerxes/commit/543fb74)).
- Distribution package stays `xerxes-agent` for PyPI compatibility.
- All build config (pyproject, hatch hook, pytest.ini, CI, Dockerfile, pre-commit) repointed to the new module.
- Orphan `src/python/xerxes_agent/` shim directory removed.
- Metric `xerxes_agent_switches_total` renamed to `xerxes_switches_total`.

### Security hardening

- **Fixed sandbox pickle-escape vulnerability.** Child-to-parent IPC in both `docker_backend` and `subprocess_backend` now uses JSON instead of pickle. The old symmetric pickle design was an arbitrary-code-execution vector via `__reduce__` (a malicious sandboxed tool could craft a payload that would execute `os.system(...)` in the parent process upon deserialization).
- **Fixed `math_tools.Calculator` eval-sandbox bypass.** Replaced `eval(expr, {"__builtins__": {}})` with an AST-whitelist evaluator that accepts only numeric literals, the arithmetic operators `+ - * / // % **`, unary `+/-`, the functions `sin cos tan log sqrt abs pow exp`, and the constants `pi` and `e`. The previous pattern was bypassable via `().__class__.__bases__[0].__subclasses__()`.
- Both fixes verified with negative proof-of-concept tests.

### Feature work

- CLI feature buildout and scrollable scrollback ([543fb74](https://github.com/erfanzar/Xerxes/commit/543fb74)).
- Agent orchestration, hand-off, and planning features ([a816780](https://github.com/erfanzar/Xerxes/commit/a816780)).
- Markdown rendering and CLI enhancements ([edfcfa9](https://github.com/erfanzar/Xerxes/commit/edfcfa9)).
- `Cmd-Enter` submit in the TUI ([7e88262](https://github.com/erfanzar/Xerxes/commit/7e88262)).
- Hardened tool routing and TUI behavior ([20e143b](https://github.com/erfanzar/Xerxes/commit/20e143b)).

### Removed

- **Chainlit UI package.** The `xerxes/ui/` subpackage wrapping Chainlit was removed; UI now belongs outside the core framework. Removed `chainlit` from optional dependencies, eliminated the `ui`/`research`/`full` extras' Chainlit dependencies, and stripped `create_ui` methods from `Xerxes`, `Cortex`, `CortexAgent`, `CortexTask`, `TaskCreator`, and `DynamicCortex`.
- Outdated `docs/api_docs/calute.rst` and other stale Sphinx references.

### Test fixes

- 15 previously-failing tests restored to passing. All referenced the old `xerxes_agent.*` module via `mock.patch` / `monkeypatch.setattr` strings that static-analysis couldn't catch. Rewritten to use `xerxes.*`.
- pytest coverage target corrected from nonexistent `src/python/xerxes_agent` to the real `src/python/xerxes`.

---

## 0.2.0 prerelease — early 2026

- **Modular runtime and TUI** ([88e9ac8](https://github.com/erfanzar/Xerxes/commit/88e9ac8)) — released as "Calute 0.2.0".
- Enhanced LLM functionality: reasoning-token extraction, sampling parameter overrides, compat shims for OpenAI-wire-compatible providers ([dcdbfdf](https://github.com/erfanzar/Xerxes/commit/dcdbfdf)).
- Comprehensive docstrings added across the codebase ([d2067be](https://github.com/erfanzar/Xerxes/commit/d2067be)).

---

## 0.1.x series

### 0.1.2 ([bda33b9](https://github.com/erfanzar/Xerxes/commit/bda33b9))

- Modified `create_ui` parameter signature (since removed).

### 0.1.1 ([659cf05](https://github.com/erfanzar/Xerxes/commit/659cf05))

- Added `create_ui` method across `Xerxes` / `Cortex` / `CortexAgent` / `CortexTask` (since removed in 0.2.0).
- Gradio-based UI components added ([6194f5f](https://github.com/erfanzar/Xerxes/commit/6194f5f)) — later replaced by Chainlit, now removed.

### 0.1.0 core

- **MCP (Model Context Protocol) integration** ([474d7f7](https://github.com/erfanzar/Xerxes/commit/474d7f7), [8d1afaf](https://github.com/erfanzar/Xerxes/commit/8d1afaf)) — stdio + SSE + streamable-HTTP transports; `MCPClient`, `MCPManager`, `MCPTool`, `MCPResource` public API.

---

## 0.0.x series (Calute era)

- **Architecture overhaul with new LLM abstraction layer** ([7779931](https://github.com/erfanzar/Xerxes/commit/7779931)) — introduced `BaseLLM` as the abstract provider interface.
- **Migrated from custom chat types to OpenAI proxy types** ([9b4fbf1](https://github.com/erfanzar/Xerxes/commit/9b4fbf1)); improved API server streaming.
- **API server (FastAPI)** added in 0.0.19 ([0535858](https://github.com/erfanzar/Xerxes/commit/0535858)).
- **EnhancedMemoryStore** and general helper assistant ([cf05bec](https://github.com/erfanzar/Xerxes/commit/cf05bec)).
- Comprehensive tools suite: web search, code execution, browser tools, data tools, math tools, etc. ([45edc91](https://github.com/erfanzar/Xerxes/commit/45edc91), [061a762](https://github.com/erfanzar/Xerxes/commit/061a762)).
- Advanced delegation engine + memory management system ([02255dc](https://github.com/erfanzar/Xerxes/commit/02255dc)).
- `reinvoke_after_function` option for re-prompting LLM after tool execution ([d54b9ec](https://github.com/erfanzar/Xerxes/commit/d54b9ec)).
- Python 3.13 support ([9909837](https://github.com/erfanzar/Xerxes/commit/9909837)).
- XerxesConfig hierarchical config system; `/context`, `/cost`, `/compact` slash commands.

---

## Historical (pre-Xerxes: eLLM / AgentX era)

Deep history predating the current multi-agent framework shape. Highlights:

- eLLM → AgentX rename with project restructure ([8ecb339](https://github.com/erfanzar/Xerxes/commit/8ecb339)).
- Early Gradio GUI experiments (later deprecated).
- Initial Ollama backend support ([38654fc](https://github.com/erfanzar/Xerxes/commit/38654fc)).
- Original RAG work, LLM quantization support, WebSocket server experiments.

These commits are preserved for archaeological purposes but don't reflect current API or design.

---

## How to read this

Commit SHAs link to the GitHub commit if the repository is public. Dates are approximate (inferred from tag history and commit clustering, not author dates).

For a precise diff between any two points in history:

```bash
git log --oneline <from>..<to>
git diff --stat <from>..<to>
```

For a live changelog of the most recent work:

```bash
git log --oneline --no-merges -20
```
