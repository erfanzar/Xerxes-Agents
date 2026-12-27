---
name: xlsx
description: Read, build and edit Excel workbooks with live formulas and charts, nothing to install. Use for any .xlsx or .csv file, tracker, budget or table that should open in Excel.
version: 2.0.0
author: Xerxes Agent
tags: [excel, spreadsheet, xlsx, csv, formulas, productivity]
---

# Excel workbooks

| Need | Tool |
| --- | --- |
| Read cells, or their formulas with `formulas: true` | `XlsxReader` |
| Make a workbook | `XlsxWriter` |
| Change one and keep its look | `OfficeEditor` |
| Work with CSV | `CSVProcessor`, `XlsxConvert` |

Never write `.xlsx` with `WriteFile`, and never install openpyxl.

## Build

- Start any text with "=" to make it a formula. Anything worked out from other cells must be a formula, so the user can change an input and see the result. Never type a total you worked out yourself.
- Keep inputs in cells of their own and list them in `inputs`; they show in blue. Do not bury a rate inside a formula.
- Use one table per sheet with one header row. Put notes and sources on a separate sheet or beside the inputs.
- Set `formats` for whole columns: `date`, `currency`, `currency_cents`, `percent`, `integer`. Write dates as 2027-01-31 so they are real dates.
- List total rows in `totals`. Add a chart in `charts` when the shape matters more than the numbers.

## Read the reply

`formula_problems` lists every formula that gives an error. Fix each one and write again: a workbook with #REF! or #DIV/0! is not finished. Where an empty input is normal, use IFERROR or IF.

## Change

1. Read the sheet twice: once for values and once with `formulas: true`.
2. `set_cells` changes single cells and keeps their look. `append_rows` adds rows above any total, copies the row's formulas down where you pass null, and widens the sums.
3. Save under a new name unless the user asked to change the file itself.

Read the changed area again before you answer, and give the figures that moved: before and after.
