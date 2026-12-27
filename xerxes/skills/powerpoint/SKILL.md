---
name: powerpoint
description: Make and edit PowerPoint decks with nothing to install. Use for any .pptx file, slides, pitch or presentation.
version: 2.0.0
author: Xerxes Agent
tags: [powerpoint, pptx, slides, presentation, office, productivity]
---

# PowerPoint decks

`SlidesWriter` makes decks and `OfficeEditor` changes them. Load a missing one with `ToolSearchTool`. Never install python-pptx.

## Plan before writing

1. Know who will see it, what they should decide or do, and how long there is. Allow about one slide a minute.
2. Write only the titles first, each as a full claim: "Renewals drove the growth", not "Revenue". Read them in order. If they do not tell the story alone, fix them before going on.
3. Give each slide one job, and pick the form that shows it:

| The point | Use |
| --- | --- |
| A trend, comparison or share | `chart`: column or bar to compare, line over time, pie only for two to five parts |
| One to four headline figures | `stats` |
| Exact values people will look up | `table`, up to about eight rows |
| Two or three options | `columns` with the same rows of points in each |
| Reasons or steps | `bullets`, up to about five, each under twelve words |
| A picture that proves the point | `image` with a `caption` |

Put the explanation in `notes`, where the presenter needs it. Put where figures come from in `source`. Never invent a figure: leave a clear gap and tell the user.

## Write, then look

- The first slide needs a title and a subtitle (audience, date). End with the decision or the next steps, not "Thank you".
- For a company look, ask for an existing deck and pass it as `template_path`. To add slides to a deck, pass `append_to`.
- Warnings in the reply name slides that hold too much. Split or shorten those and write again with `overwrite: true`.
- To check a deck, read it back with `ReadFile`: every title should still make its claim.

## Change a deck

Read it with `ReadFile` to get slide numbers and exact words. `OfficeEditor` can `replace` text, `delete_slides` and `order_slides`. For a new chart or layout, add a fresh slide with `append_to`, then delete the old one and put the new one in its place.
