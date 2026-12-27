---
name: contract-review
description: Review a contract, NDA or lease, rank the risks and mark it up in Word. Use before signing, for redlines, and to compare two versions.
version: 1.0.0
author: Xerxes Agent
tags: [contracts, legal, nda, redline, review, productivity]
---

# Contract review

You find and explain; you are not the user's lawyer. Say so once, and name the points a lawyer should see.

## 1. Set the ground

Find out which side the user is on, what they most need from the deal, whether they have a standard form or a playbook, and when they must answer. If you can tell from the file or the chat, do not ask.

Read every page with `ReadFile`, schedules and exhibits too. List anything the contract refers to that you were not given. For a scan, check each figure and date twice.

## 2. Read for these

| Topic | Look for |
| --- | --- |
| Term and ending | Automatic renewal, notice periods, fees for leaving early, what survives the end |
| Money | Price rises, payment terms, late fees, who pays taxes and costs |
| Liability | A missing or one-sided cap, what is outside the cap, indirect losses, insurance |
| Indemnity | Who protects whom, for what, and whether it is capped |
| Ownership | Who owns the work, the data and what existed before; licences that never end |
| Confidentiality | What counts, for how long, the usual exceptions, return or deletion |
| Data | Personal data, where it is kept, who else sees it, how fast a breach is reported |
| Control | Exclusivity, non-compete, non-solicit, change of control, assignment, one side changing the terms |
| Disputes | Governing law, courts or arbitration, who pays |

Also check that names, dates, amounts and defined terms agree throughout, and that every cross-reference points to the right clause.

## 3. Report

Start with the answer: sign, sign after changes, or do not sign yet. Then a table with the clause number, what it says in plain words, why it matters to this user, how serious it is (must fix, should fix, note), and the wording you propose. Quote the few words that matter. Put missing protections in the same table.

Say what is normal as well, so the user does not spend effort there. Do not claim that something is "market standard" without a source.

## 4. Mark it up

When the user wants changes, use `OfficeEditor` with `track_changes: true` and the user's name as `author`, and save under a new name.

- Change as few words as you can. Rewriting a whole clause makes the other side read it all again.
- Add a `comment` with a short, polite reason to each change that matters. The other side reads these: never put the user's fallback position, strategy or private notes in the file.
- Keep defined terms and numbering as they are.

For two versions, list what changed by clause, small words included: "may" to "shall", "and" to "or", "reasonable" removed.

Then draft the covering message, and send nothing without a yes.
