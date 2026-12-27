---
name: status-report
description: Write a weekly update, project status or board report from real activity. Use for "what did we do this week" and stakeholder updates.
version: 1.0.0
author: Xerxes Agent
tags: [status, reporting, updates, projects, stakeholders, productivity]
---

# Status report

## Collect

Ask who reads it and what they do with it, unless that is clear. Read the last report first: every promise in it needs an answer now. Then gather what happened in the period from the tracker, mail, calendar, documents and, for software, `git log`. Keep the link or file for each item.

## Choose

Report results, not effort: "Two of three regions are live", not "Worked on the rollout". Leave out anything the reader would neither act on nor remember. Group small things into one line.

Judge each project against its plan:

| State | Means |
| --- | --- |
| On track | Date and scope will hold |
| At risk | They will slip unless something changes; say what |
| Off track | They have slipped; give the new date and the plan |

Do not turn bad news into soft words. Say it in the first lines, with what you are doing and what you need. If the facts do not support "on track", ask the user before you write it.

## Write

1. **In short:** two sentences and the overall state.
2. **Done** since the last report.
3. **Numbers** that matter, with the last value and the target.
4. **Risks and problems:** owner, next step, date.
5. **Decisions needed,** from whom and by when.
6. **Next:** three to five results, not a task list.

Under a page. Keep the order and the wording of states the same each time, so readers can compare.

Use `DocxWriter` for a document, `SlidesWriter` for a board or steering group, or plain text for mail or chat. Every number needs a source the user can open. Mark what you could not confirm. Offer to prepare it regularly with `manage_schedule`, and send nothing without a yes.
