---
name: financial-model
description: Build a DCF, comps, budget, forecast or three-statement model in Excel with live formulas. Use for valuations, projections and scenarios.
version: 1.0.0
author: Xerxes Agent
tags: [finance, excel, dcf, valuation, forecast, budget, model, productivity]
---

# Financial models

A model is useful when someone else can open it, change an input and trust what moves. Build it in `XlsxWriter` with formulas only.

## Before you build

Agree on the question, the years, the currency and units, and where history comes from. Read the user's own files first. For a listed company, use its filings and note the page or link and the date. When a needed input is missing, choose a plain assumption, mark it "assumption", and list it in your answer. Never present a guess as data.

## Layout

| Sheet | Holds |
| --- | --- |
| Summary | The answer, a small table and one chart, all linked by formula |
| Inputs | Every assumption in its own cell, with its unit and source, listed in `inputs` |
| History | Actual figures as reported |
| Model | Formulas only: one row per line, one column per year, the same formula across |
| Checks | Tests that show 0 or OK |

No number is typed into a formula, apart from 0, 1 and 12. Do not leave a circular reference: work out interest on the opening balance.

## The usual models

- **DCF.** Revenue, margin, tax, investment and working capital give free cash flow. Discount it with `NPV`, add the terminal value (growth below the discount rate; check it against an exit multiple), subtract net debt, divide by shares. Say what share of the value is terminal: above about 75% the answer rests on the last year.
- **Comps.** Five to ten real peers, the same date and the same definitions. Show the median and the range, and leave out multiples that mean nothing, such as a P/E with a loss.
- **Three statements.** Income, balance sheet and cash flow, linked. Closing cash comes from the cash flow, and the balance check is 0 in every year.
- **Budget or cash forecast.** Months across, with actual, plan and difference. Show the month when cash is lowest.
- **Loan.** `PMT`, `IPMT` and `PPMT` with the balance after each payment, ending at 0.

## Scenarios

Put low, base and high side by side on Inputs, with one cell that picks the case and `CHOOSE` or `INDEX` to read it. For sensitivity, write out a grid of formulas for the two inputs that matter most.

## Check before you answer

1. `formula_problems` must be empty.
2. Read the sheet back. Do the signs, units and growth make sense? Does each check show 0?
3. Change one input with `OfficeEditor` in a copy and see that the answer moves the right way.
4. Work out one year by hand and compare it.

Give the answer first with its range, then the three assumptions that move it most. This is analysis for the user to judge, not investment advice.
