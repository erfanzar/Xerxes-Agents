---
name: invoices-and-expenses
description: Make invoices, read receipts and bills, and keep an expense or payment tracker. Use for billing, expense reports and overdue payments.
version: 1.0.0
author: Xerxes Agent
tags: [invoices, receipts, expenses, billing, bookkeeping, finance, productivity]
---

# Invoices and expenses

## Make an invoice

You need: the seller's name, address and tax number if they have one; the client; an invoice number; the date and due date; each line with quantity and price; the tax rate; and how to pay. Look for an earlier invoice in the folder first, then reuse its details and its next number. Ask for what is missing in one message. Never make up a tax rate, tax number or bank detail.

1. Work out the amounts in `XlsxWriter` with formulas: quantity times price, subtotal, tax, total. Keep that file as the record.
2. Make the invoice with `DocxWriter` or, to send it, `PdfWriter`. Copy the amounts from the workbook, rounded to cents.
3. Compare the two totals before you show them.

If earlier invoices exist as Word files, copy the last one with `OfficeEditor` instead, so the look stays the same.

## Read receipts and bills

Read each file with `ReadFile`; photos and scans work. For each one take the date, seller, amount before tax, tax, total, currency, how it was paid, and a category.

- Check that the lines and the tax add up to the printed total. When they do not, or a figure is hard to read, mark the row "check" and say why. Never fill in a likely figure.
- Look for doubles: the same seller, date and total.
- Keep the currency of the receipt. Convert only with a rate and a date the user gave or you can cite.

Put them in one workbook: a sheet with a row for each receipt and its file name, and a summary by category with SUMIF formulas. To add to a tracker the user already has, use `OfficeEditor` with `append_rows` and follow its columns and category names.

## Who still owes

From the tracker, list unpaid items past their due date, with the number of days late, the largest first. Draft a short, friendly reminder for each: invoice number, amount, due date and how to pay. Get firmer only when the user asks. Send nothing without a yes.

Do not pay, transfer or enter bank details. Tell the user when something needs an accountant, such as which expenses can be deducted.
