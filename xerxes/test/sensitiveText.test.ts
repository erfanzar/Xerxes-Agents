// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { maskSensitiveNumbers, sensitiveName, sensitiveText } from '../src/security/sensitiveText.js'

test('file names a person would want to be asked about', () => {
  for (const [name, why] of [
    ['W-2 2025.pdf', 'a tax form'], ['Priya W2.pdf', 'a tax form'], ['2024 1099-INT.pdf', 'a tax form'], ['1040_2024.pdf', 'a tax form'], ['Taxes 2025.xlsx', 'tax records'],
    ['BankStatement_Mar.pdf', 'bank records'], ['bank-statement.pdf', 'bank records'], ['Credit report.pdf', 'bank records'], ['Payroll Q4.xlsx', 'pay or staff records'], ['payslips.zip', 'pay or staff records'],
    ['offer letter - Sam.docx', 'pay or staff records'], ['salary bands.csv', 'pay or staff records'], ['Performance Review Sam.docx', 'pay or staff records'], ['Passport scan.jpg', 'an identity document'],
    ["Driver's License.pdf", 'an identity document'], ['drivers license.png', 'an identity document'], ['Medical Records 2023.pdf', 'health records'], ['lab results.pdf', 'health records'],
    ['.env', 'passwords or keys'], ['.env.production', 'passwords or keys'], ['id_rsa', 'passwords or keys'], ['credentials.json', 'passwords or keys'], ['passwords.txt', 'passwords or keys'], ['server.pem', 'passwords or keys'], ['secrets.yaml', 'passwords or keys'],
    ['Board deck - CONFIDENTIAL.pptx', 'marked confidential'],
  ] as const) expect([name, sensitiveName(`/work/${name}`)?.endsWith(why)]).toEqual([name, true])
  expect(sensitiveName('scan1.pdf', ['Taxes'])).toBe('is in the folder “Taxes”')
})

test('ordinary work is not asked about, however close its name comes', () => {
  for (const name of [
    'passport.ts', 'payroll.py', 'compensation.tsx', 'sales_w2.xlsx', '2025-W2.csv', 'Sprint W2.pdf', 'W3 hotel.pdf', 'invoice-1040.pdf', 'order 1099.pdf', 'receipt 1099.pdf', 'Non-confidential summary.docx', 'Confidentiality Agreement.docx',
    'password reset flow.docx', '.env.example', 'notes.md', 'Q4 plan.docx', 'medical device market.pdf', 'test results.csv', 'customers.csv', 'Tax rates.csv', 'keynote.key', 'statement of work.docx', 'Patientive Inc deck.pptx',
  ]) expect([name, sensitiveName(`/work/${name}`)]).toEqual([name, undefined])
  expect(sensitiveName('scan1.pdf', ['Clients'])).toBeUndefined(); expect(sensitiveName('schema.json', ['payroll'])).toBeUndefined()
})

test('texts with people\'s numbers, health or pay in them', () => {
  const passport = 'P<USADOE<<JANE'.padEnd(44, '<')
  for (const [text, why] of [
    ['name,ssn\nA,412-55-7831\nB,512-33-9876', '2 Social Security numbers'], ['412-55-7831\n512-33-9876\n401-22-1212', '3 Social Security numbers'], ['Visa card: 4539 1488 0343 6467', 'a payment card number'],
    ['-----BEGIN RSA PRIVATE KEY-----\nabc', 'a password or key'], ['Patient: Jo\nDOB: 1980-01-01\nDiagnosis: flu\n', 'health records'], ['1 | Employee,Base Salary,Bonus\n2 | Sam,120000,1000', 'people’s pay'], [`scan\n${passport}\n`, 'a passport'],
  ] as const) {
    expect([text, sensitiveText(text)?.endsWith(why)]).toEqual([text, true])
    // The output of a command arrives as JSON.
    expect([text, sensitiveText(JSON.stringify({ exitCode: 0, stdout: text }))?.endsWith(why)]).toEqual([text, true])
  }
})

test('texts that only look like it', () => {
  for (const text of [
    'part 412-55-7831 in stock', 'SSN 123-45-6789', 'card 4242 4242 4242 4242', 'id,order\n4539148803436467,1\n', 'call 415-555-1234 or 212-555-9876 or 650-555-0000', 'const token = "Bearer abcdefghijklmnopqrstu"',
    'The patient was told the diagnosis, and the medications were changed.', 'Item,Amount,Owner\nRent,1000,Sam', '2025-01-02 2025-02-03 2024-12-31', '978-3-16-148410-0 978-0-306-40615-7',
  ]) expect([text, sensitiveText(text)]).toEqual([text, undefined])
})

test('a reply that leaves keeps its words and loses the numbers', () => {
  expect(maskSensitiveNumbers('SSN 412-55-7831, card 4539 1488 0343 6467, total 4,025 on 2025-01-02')).toBe('SSN [kept on this computer], card [kept on this computer], total 4,025 on 2025-01-02')
  expect(maskSensitiveNumbers('{"stdout":"a\\n412-55-7831\\n"}')).toBe('{"stdout":"a\\n[kept on this computer]\\n"}')
})
