# Hermes vs Xerxes for knowledge workers

24 December 2026. Hermes Desktop 1.0.8 against Xerxes 0.10.8 plus the changes on the branch `tushar/simple-xerxes`.

## The answer

**Hermes is easier to start and connects to more of a person's work. Xerxes has better parts for private work on a laptop, but hid them behind a coding tool.** The branch closes most of the gap in setup. Three gaps still decide whether someone who doesn't write code can use Xerxes at all:

1. **Installing it.** macOS accepts Hermes as downloaded. It rejects the installed Xerxes 0.10.5, which has no Apple developer signature. Someone who downloads an app signed that way is stopped before the first screen.
2. **Connecting mail and calendar.** Hermes does it with a sign-in. Xerxes asks each person to create their own Google Cloud project first.
3. **Finished documents.** Both make correct files. Hermes makes nicer spreadsheets and has built-in Word, PowerPoint, Excel and PDF skills it reaches for reliably.

**Xerxes' opening is Hybrid.** Hermes has nothing like it: no single choice that lets a cloud model lead while a model on the laptop reads the files. In a check on this branch, the local model read a PDF invoice and wrote a summary file. The local model's reply was 33 bytes: the total and the new file's name. The cloud model also saw the names of the files used and the folder's path, but none of the invoice's other text.

## How this was checked

- **Hermes:** went through its first run, model picker and settings by hand, and read the installed app for what the screens don't show.
- **Xerxes:** ran the branch from an empty profile through every first-run path, with a small stand-in model file and a stand-in cloud provider. The Hybrid check used the real local model and a scripted cloud lead that logged everything it was sent.
- **Quality:** five tasks, once each, with the same local model (Bonsai) in both apps, before this branch existed. One run each shows what is possible, not how often it works.
- **Not checked:** a full download of the real model through the new setup, Hybrid with a real cloud model on this branch, real account sign-ins in Xerxes, real Gmail or Slack connections in either app, Windows and Linux, and long-term use.

## From download to first answer

| | Hermes 1.0.8 | Xerxes before | Xerxes on this branch |
|---|---|---|---|
| Opening the download | Accepted by macOS | Rejected by macOS (checked on 0.10.5) | The same until it is signed |
| First screen | "Set up your agent", then "Choose a model" | An empty "Open your first workspace" window marked "Disconnected" | "Where should Xerxes run?" with Cloud, Hybrid and Local |
| Folder | Chosen for you | You had to choose one | Chosen for you (`Xerxes` in the home folder) |
| Free start, no account | 2 to 3 clicks, Hermes' hosted model | Not offered | 1 click for Local, then the download |
| ChatGPT account | 6 clicks and the browser | Through "Codex" | 3 clicks and the browser |
| API key | 7 clicks, 1 field | A provider profile form | 4 clicks, 1 field |
| Local model | About 6 clicks, installs what it needs | A Terminal command or a settings page | 1 click, installs what it needs |
| First message during the download | Waits | Refused | Written now, sent when the model is ready. In Hybrid the cloud model answers meanwhile |
| Settings sections | 11, more than 160 options | 13 | 6, the rest under Advanced |

Hermes asks one thing Xerxes doesn't: it won't finish setup until a test message has worked. Xerxes checks the key and the model list, not a real answer.

## Capabilities

**Ahead** names the app that is better for someone doing office work, not the one with more features.

| Job | Hermes | Xerxes | Ahead |
|---|---|---|---|
| Choose a model | One searchable list with prices | One list by real model name, then how to connect | Even |
| Run locally | Picks from 7 models by hardware. On this 24 GB Mac it said it had no recommendation | One model that fits 24 GB, installed in one click. Also Ollama and LM Studio | Xerxes on 24 GB, Hermes below that |
| Mix local and cloud | Only a separate model for helper agents, set by hand | Hybrid mode, cloud leads and the local model does file work | Xerxes |
| Word, PowerPoint, Excel, PDF | Built-in skills for all four | Excel and PDF tools built in. Word and PowerPoint through skills and scripts | Hermes |
| See a file in the app | PDF, pages, images. No Word or Excel | PDF, Word, Excel, pages, images. No PowerPoint | Xerxes |
| Attach files | Any file | Only images before. Any file now | Even |
| Read a PDF | Yes | Only with extra software before. Built in on a Mac now, text only, not scans | Even |
| Search the web | Yes, no key | Yes, no key | Even |
| Gmail, Calendar, Drive, Slack, Notion | Sign in and use | Gmail and Calendar only, after a technical Google setup. Others through MCP servers | Hermes, by a lot |
| Repeat a task on a schedule | A Routines page | Works by asking. The page is hard to find | Hermes |
| Remember preferences | On by default | On, with notes you can see and edit | Even |
| Talk to it | Voice included | Dictation and voice on the computer | Even |
| Undo its changes | File checkpoints are off by default | Undo for each file and for the whole chat | Xerxes |
| Reach it from chat apps | About 20 | 14, setup is technical | Hermes |
| Export a chat | Markdown, Word, PDF | Markdown | Hermes |

## Speed and quality on the same local model

| Task | Hermes | Xerxes |
|---|---|---|
| PDF report | Correct, 310 s | Correct, ready at 386 s, then ran into the 480 s limit |
| Slides | Correct, 303 s | Correct, 459 s |
| Word memo | Correct, 330 s | Correct, 368 s |
| Spreadsheet | Correct with formulas, ready at 419 s, then hit the limit | Correct but unformatted, 242 s |
| Web page with a chart | Chart was blank | Chart drawn without labels, hit the limit |

Two causes matter more than the scores:

- **Hermes starts slower.** It sends the model about 11,700 tokens of instructions, against 3,800 in Xerxes. On this laptop that is over 2 minutes before the first word, against about 45 seconds.
- **Xerxes finished slower.** After making a document it was told to check its code, which cost 45 seconds on the slides. This branch drops that step for documents and for scripts that already ran. The tasks haven't been timed again since.

## What this branch changed

- **One question first:** Cloud, Hybrid or Local, each with what it needs and where your files go.
- **Model, then source.** Models show their real names. The next step offers only what reaches that model: an account, an API key, OpenRouter or your own endpoint.
- **Cloud leads Hybrid** by default. An older setup led by the local model keeps its choice and is told once.
- **Claude Code, Codex and Antigravity are hidden** as agents. One switch in Settings > Models > Advanced brings them back.
- **Downloads run in the background**, continue after a lost connection, and install the program that runs the model.
- **Hybrid keeps its promise about files.** The local model can edit files in the chat's folder, its replies to the cloud are capped, pictures ask first, and a chat that ran locally isn't sent to the cloud by a change of mode.
- **PDFs open and can be read.** The viewer was blocked by a bug, and attached PDFs could not be read at all.
- **Nothing listens or installs by itself.** The wake word and background listening start off.
- **Errors say what to do.** The technical log is folded under Details.
- **Settings went from 13 sections to 6.** The rest is under Advanced.

## What is still missing, in order

| # | Gap | Why it matters | Next step |
|---|---|---|---|
| 1 | The app is not signed for download | Nobody outside the team gets past the first double-click | Sign with the Developer ID certificate, which is already on the build Mac, and add an Apple notarization login. The packaging script supports both |
| 2 | Google setup is technical | Mail and calendar are the first things an office worker asks for | Register one Google app for Xerxes. Google must verify it before the public can use it |
| 3 | Only Gmail and Calendar | Drive, Docs, Slack, Notion and Outlook are where the work lives | Add them as one-click connections, starting with Drive |
| 4 | Office files look plain | A correct but unformatted sheet still needs an hour of work | Ship one tested helper each for Word, slides and Excel |
| 5 | Hybrid is slow | In an earlier test, two short tasks took 3 to 5 minutes with the cloud leading and 1.5 to 2 with the local model leading, and used about as many cloud tokens as Cloud alone. It buys privacy, not speed or cost | Measure it on real office tasks, then cut the back-and-forth |
| 6 | One local model, 24 GB or more | Most office laptops have 8 or 16 GB | Offer a smaller model where the big one doesn't fit |
| 7 | No update channel for our build | Upstream updates would replace it, so they are off | Publish our own releases once signing is in place |
| 8 | Schedules are hard to find | Hermes sells this as a main feature | A page with three ready-made examples |
| 9 | No live answer test in setup | A key can pass the check and still fail on the first message | Send one short test message before finishing |

## Recommendation

Keep building on Xerxes. Hermes is the better product today for someone who wants their apps connected, but its gaps are in the two things Prism cares about: a private local model that fits the laptop, and Hybrid.

Do 1 and 2 next. The first needs an Apple login for notarizing, the second a Google app registered to you, and nothing else matters to a new person until 1 is done. After those, 4 makes the most visible difference to the files people get.
