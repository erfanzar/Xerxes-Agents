---
name: action-items
description: Turn meeting notes, transcripts or documents into decisions, owners, deadlines and tasks. Use for minutes, follow-ups, obligations and to-do lists.
version: 2.0.0
author: Xerxes Agent
tags: [meetings, documents, action-items, deadlines, follow-up, productivity]
---

# Action items

## Steps

1. **Read everything.** Use `ReadFile` for documents, scans included, and `transcribe_audio` for a recording. Note the title, the date, who took part, and any part that is missing or unclear.
2. **Sort what was said.** Keep decisions, commitments, open questions, risks and background apart. An idea that nobody agreed to is not a decision. In a document, keep "may", "should" and "must" apart.
3. **Write each task** with these columns: what will be done, who owns it, when it is due, what it waits for, and where it was said (the quote, time, page or section).
4. **Leave gaps visible.** Write "not agreed" for a missing owner or date. Never invent one, and never write "the team" as an owner.
5. **Check for doubles** in the user's tracker before you propose new tasks. Recurring meetings repeat themselves.
6. **Show the result** and ask before anything leaves this chat: tasks in a tracker, calendar events, reminders or mail.

## Answer

Start with the decisions, then the task table, then the open questions. For minutes, stay under a page. When the user wants a file, use `DocxWriter` for minutes and `XlsxWriter` for a task tracker with a `date` column and a status column.

After an approved change, read the record back and say what was created, with its link. If a call timed out, look for the record before you try again.

Say so when a document needs a professional: legal, tax, medical or safety wording is yours to find, not to interpret.

---

Adapted from the `meeting-action-items` and `document-to-action-items` skills in [NousResearch/hermes-agent](https://github.com/NousResearch/hermes-agent) (MIT License), copyright Ben Barclay and Nous Research.
