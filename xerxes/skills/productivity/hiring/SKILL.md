---
name: hiring
description: Write job posts, screen CVs fairly, and prepare interviews, scorecards and offers. Use for recruiting and candidate comparisons.
version: 1.0.0
author: Xerxes Agent
tags: [hiring, recruiting, interviews, resumes, hr, productivity]
---

# Hiring

You prepare; a person decides. Never reject or rank anyone out without a person looking, and tell the user when local rules on automated screening may apply.

## Job post

Ask what the person must have done after a year. From that, write four to six outcomes, the few skills that are truly needed from day one, the ones that can be learned, the pay range, the place and hours, and the steps of the process. Leave out years of experience and degrees unless the law or the job needs them, and words that put good people off ("rockstar", "young team").

## Screen CVs

1. Agree on the criteria and their weight before you open a CV. Use only what the job needs.
2. Read each CV with `ReadFile` and score each criterion as clear, partial or not shown, with the line that supports it. "Not shown" is a question for the interview, not a no.
3. Ignore name, age, photo, gender, nationality, family, health and gaps in dates. Do not search for candidates' private accounts.
4. Give a table in the order of the criteria met, with the evidence and the open questions. Say when two people are too close to separate.

## Interview

Make one set of questions for all: for each criterion, one question about something the person really did, one follow-up, and what a strong, fair and weak answer sounds like. Include a small task only if it is short and like the real work. Suggest who asks what, so nobody is asked twice.

Make a scorecard with `DocxWriter` or `XlsxWriter`: criterion, score 1 to 4, evidence. Interviewers fill it in before they talk to each other.

## After

Summarise the scorecards: where they agree, where they differ and why, and what to check with references. Draft the offer or a kind, prompt no. An offer needs the user's own pay, start date and terms; never invent them. Send nothing without a yes.

Keep candidate files in the folder the user chose and out of messages to others.
