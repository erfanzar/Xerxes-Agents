---
name: docx
description: Read, write, edit and redline Word documents with nothing to install. Use for any .docx file, letter, report, memo or contract that should open in Word.
version: 2.0.0
author: Xerxes Agent
tags: [word, docx, documents, office, redline, productivity]
---

# Word documents

Three built-in tools cover Word. Load a missing one with `ToolSearchTool`. Never install python-docx or LibreOffice, and never unzip the file and edit its XML.

| Need | Tool |
| --- | --- |
| Read the text, tables included | `ReadFile` |
| Make a new document | `DocxWriter` |
| Change an existing one | `OfficeEditor` |

## Make a document

Write the content as Markdown and pass it to `DocxWriter`. Headings, numbered and bulleted lists, tables, links, quotes and pictures become real Word features, so the user can restyle them.

- Start with one `# ` title; do not repeat it in `title`.
- Put a figure in a table only when people will compare rows. Otherwise write a sentence.
- `\pagebreak` on its own line starts a page. Set `header`, `footer`, `page_size` ("a4" outside North America) and `orientation` when they matter.
- For a letter, leave the title out and turn `page_numbers` off.

## Change a document

1. Read it with `ReadFile` and copy the words to change exactly.
2. Call `OfficeEditor` with a new `output_path`, unless the user asked to change the file itself.
3. Pass `track_changes: true` for contracts, for anything someone else wrote, and whenever the user will review the changes. Each change can then be accepted or rejected in Word. Add a `comment` where the reason is not obvious.
4. If the reply says a phrase is in several places, include more of the sentence. If it was not found, use the closest text the reply shows.

To fill a template, make one `replace` for each placeholder, with `all: true`. Then read the result and look for any placeholder left over.

## Check

Read the finished file once. Say in one or two sentences what it holds or what changed, and name anything you had to assume. A list of warnings in the reply means something was left out: fix it or tell the user.

Old `.doc` files cannot be opened. Ask the user to save the file as `.docx` in Word.
