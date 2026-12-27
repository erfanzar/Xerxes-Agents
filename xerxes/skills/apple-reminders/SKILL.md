---
name: apple-reminders
description: Read, add and complete Apple Reminders on this Mac, which sync to the user's iPhone. Use for personal to-dos and "remind me".
version: 2.0.0
author: Xerxes Agent
platforms: [macos]
tags: [Reminders, tasks, todo, macOS, Apple, productivity]
---

# Apple Reminders

- License: MIT
- Nothing to install. The first call makes macOS ask the user to allow control of Reminders; tell them before you run it.

Run each one with `exec_command`: `osascript` is the command and every quoted part is one entry of `args`. Set `unsandboxed: true`, because the sandbox keeps commands away from other apps. Pass values after the script, as below. Never paste the user's words into the script itself.

```bash
# Open reminders in one list
osascript -l JavaScript -e 'function run(a){const r=Application("Reminders").lists.byName(a[0]).reminders.whose({completed:false});const n=r.name(),d=r.dueDate(),i=r.id();return n.map((x,k)=>i[k]+"\t"+(d[k]?d[k].toLocaleString():"no date")+"\t"+x).join("\n")}' "Work"

# Names of the lists
osascript -l JavaScript -e 'function run(){return Application("Reminders").lists.name().join("\n")}'

# Add one: list, text, due time (local)
osascript -l JavaScript -e 'function run(a){const R=Application("Reminders");const r=R.Reminder(a[2]?{name:a[1],dueDate:new Date(a[2]),remindMeDate:new Date(a[2])}:{name:a[1]});R.lists.byName(a[0]).reminders.push(r);return r.id()}' "Work" "Send the proposal" "2027-01-15T09:00:00"

# Complete one by its id
osascript -l JavaScript -e 'function run(a){Application("Reminders").reminders.byId(a[0]).completed=true;return "done"}' "x-apple-reminder://ID"
```

If the user already has the `remindctl` command, it is faster: `remindctl today --json`, `remindctl add --title "Call Ana" --list Work --due "2027-01-15 09:00"`, `remindctl complete ID`.

## Rules

1. "Remind me" usually means Reminders. Use `manage_schedule` only when the user wants Xerxes itself to do something later.
2. Repeat the text, the list and the day and time before you add it, unless the user gave all three.
3. Ask before you complete or delete anything the user did not name.
4. If macOS refuses, ask the user to open System Settings, Privacy & Security, Automation, and allow Xerxes to control Reminders.
