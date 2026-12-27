---
name: data-analysis
description: Answer questions from a spreadsheet or CSV with checked figures, a table and a chart. Use for sales, survey, finance or operations data.
version: 1.0.0
author: Xerxes Agent
tags: [data, analysis, csv, excel, charts, statistics, productivity]
---

# Data analysis

## 1. Know the data first

Read the header and some rows with `XlsxReader` or `CSVProcessor`, then find out: how many rows, what one row stands for, the period covered, the unit of each number, and what is empty, repeated or impossible (negative quantities, dates in the future, two spellings of one client). Say in one sentence what you found and what you left out. Never change the original file.

If the question could be read two ways and the answer would differ, ask. Otherwise state how you read it.

## 2. Work it out

- Up to a few hundred rows: build a workbook with formulas (`SUMIFS`, `COUNTIFS`, `AVERAGEIFS`) on a sheet next to the data, so the user can follow each figure.
- More rows: use `CSVProcessor` or a short script run with `exec_command`. Save the script's result as a file. Never add up long columns in your head.
- Give the size of each group with its average. Use the median when a few large values pull the average.
- Compare equal periods: a part month is not a month.

## 3. Check

1. The groups add up to the total, and the total matches the source.
2. One figure worked out a second way gives the same result.
3. The largest and smallest rows are real, not typing errors.

If a check fails, fix it before you report anything.

## 4. Answer

Start with the answer in one sentence, with its number. Then show the smallest table that proves it, and one chart if the shape matters: a line for time, bars to compare, sorted by size. Say how sure you are. Two things that move together do not prove that one causes the other, and a difference between small groups may be chance.

Finish with what the data cannot tell. Offer the workbook, a `SlidesWriter` slide or a page only if it helps the user's next step.
