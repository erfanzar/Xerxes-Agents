---
name: apple-notes
description: Find, read and write notes in Apple Notes on this Mac. Use when the user mentions Notes, a note they made, or wants something saved to their notes.
version: 1.0.0
author: Xerxes Agent
platforms: [macos]
tags: [Notes, writing, macOS, Apple, productivity]
---

# Apple Notes

Nothing to install. The first call makes macOS ask the user to allow control of Notes; tell them before you run it. Run each one with `exec_command`: `osascript` is the command and every quoted part is one entry of `args`. Set `unsandboxed: true`, because the sandbox keeps commands away from other apps. Pass values after the script, as below. Never paste the user's words into the script itself.

```bash
# Find notes by title
osascript -l JavaScript -e 'function run(a){const n=Application("Notes").notes,t=n.name(),i=n.id(),d=n.modificationDate(),q=a[0].toLowerCase();return t.map((x,k)=>[d[k].toISOString().slice(0,10),i[k],x]).filter(r=>r[2].toLowerCase().includes(q)).sort().reverse().slice(0,20).map(r=>r.join("\t")).join("\n")}' "budget"

# Read one by its id
osascript -l JavaScript -e 'function run(a){return Application("Notes").notes.byId(a[0]).plaintext()}' "x-coredata://ID"

# Make one: title, then simple HTML
osascript -e 'on run {t, b}' -e 'tell application "Notes" to return id of (make new note with properties {name:t, body:b})' -e 'end run' "Call with Ana" "<p>Agreed on March.</p><ul><li>Send terms</li></ul>"

# Add to the end of one: id, then simple HTML
osascript -l JavaScript -e 'function run(a){const n=Application("Notes").notes.byId(a[0]);n.body=n.body()+a[1];return n.name()}' "x-coredata://ID" "<p>Follow-up on Friday.</p>"
```

## Rules

1. Search titles first. To search inside notes, read only the few that look right; do not read every note.
2. A locked note cannot be read. Say so; never ask for its password.
3. Adding to a note rewrites it. Pictures, drawings and tables in it can be lost, so make a new note instead when the old one has any.
4. Ask before you change or delete a note the user did not name.
5. If macOS refuses, ask the user to open System Settings, Privacy & Security, Automation, and allow Xerxes to control Notes.
