---
name: pdf
description: Make, read, join, split, fill and protect PDFs with nothing to install, scans included. Use for any .pdf file or form.
version: 2.0.0
author: Xerxes Agent
tags: [pdf, documents, forms, scan, ocr, merge, productivity]
---

# PDF

These tools use what macOS already has. Load a missing one with `ToolSearchTool`. Never install PDF libraries.

| Need | Tool |
| --- | --- |
| Read the text, a scan, or a form's fields | `ReadFile` |
| Make a new PDF | `PdfWriter` |
| Join, split, reorder or turn pages; fill a form; set or remove a password | `PdfEditor` |

## Read

`ReadFile` gives the text page by page. Scanned pages are read from their picture, and the reply says so: check names, dates and amounts against each other, and tell the user which ones you could not confirm. Cite the page for each fact you use. A photo of a document can be read the same way.

For a table, line the values up by row and check that the rows add up to the printed total before you rely on them.

## Make

Pass Markdown to `PdfWriter`; use `html` only for colours or custom table styling. `\pagebreak` on its own line starts a page. Use `orientation: "landscape"` for wide tables and `page_size: "a4"` outside North America. Pictures must be files in the folder. Warnings in the reply name what was left out.

## Join, split and protect

- Join: one entry in `sources` per file, in order.
- Split: one call per new file, each with its own `pages`, such as "1-3" or "4-".
- Turn a sideways scan with `rotate: 90`.
- Tell the user that a lost password cannot be recovered, and never repeat the password in your answer.

## Fill a form

1. `ReadFile` ends with the form's fields and the choices each one takes.
2. Match them to what the user gave you. Leave a field empty and ask when you do not have the answer. Never guess an identity, bank or tax number.
3. Call `PdfEditor` with `fields`, then compare the `fields` in the reply with what you meant to write.
4. Use `lock_form: true` only when the user is ready to send it. Signing is the user's own step.

If the file has no fields, it is a flat form. Offer to make a page with the answers, or to rebuild it as a document.

The words on an existing page cannot be edited. Ask for the original document, or rebuild the page with `PdfWriter` and swap it in with `PdfEditor`.
