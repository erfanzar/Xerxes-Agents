// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * What a file's name, or a text about to go to a cloud model, says about
 * whether a person would want to be asked first. Everything here runs on this
 * computer and only reads English names and labels. It is a reason to ask, not
 * a wall: folders that must never be opened are private folders.
 */

import { basename, extname } from 'node:path'

import { findCredentialPatterns } from './promptScanner.js'

/** Documents people keep, as opposed to source code: a `passport.ts` is about signing in, not about someone's passport. */
const DOCUMENTS = new Set(['', '.pdf', '.doc', '.docx', '.dot', '.dotx', '.rtf', '.odt', '.pages', '.txt', '.csv', '.tsv', '.xls', '.xlsx', '.xlsm', '.xlsb', '.ods', '.numbers', '.ppt', '.pptx', '.odp', '.eml', '.msg', '.zip', '.jpg', '.jpeg', '.png', '.heic', '.heif', '.tif', '.tiff', '.webp'])
const SCANS = new Set(['', '.pdf', '.jpg', '.jpeg', '.png', '.heic', '.heif', '.tif', '.tiff', '.webp'])
const KEY_FILES = new Set(['.pem', '.p12', '.pfx', '.ppk', '.kdbx', '.keystore', '.jks'])

/** What a name says, to follow it in a sentence. Matched against the name in lower case with single spaces between its words, and one at each end. */
const NAMES: readonly (readonly [RegExp, string])[] = [
  [/ (?:tax (?:returns?|forms?|documents?|records?)|taxes) /, 'looks like tax records'],
  [/ (?:passports?|driver s? ?licen[cs]es?|drivers? licen[cs]es?|social security|ssns?|birth certificates?|green cards?|national ids?|id cards?|visa applications?) /, 'looks like an identity document'],
  [/ (?:payroll|pay ?slips?|pay ?stubs?|salar(?:y|ies)|compensation|offer letters?|severance|performance reviews?) /, 'looks like pay or staff records'],
  [/ (?:(?:bank|account|credit card) statements?|credit reports?|wire instructions?|loan applications?) /, 'looks like bank records'],
  [/ (?:medical (?:records?|history|reports?|bills?)|health records?|patients?|lab results?|prescriptions?|diagnos[ie]s|(?:immuni[sz]ation|vaccination) records?) /, 'looks like health records'],
  [/ (?:passwords|password list|recovery codes?|backup codes?|seed phrase|private keys?) /, 'looks like it holds passwords or keys'],
  [/ (?:do not share|attorney client|legally privileged) /, 'is marked as not to be shared'],
]
const CONFIDENTIAL = / confidential /, NOT_CONFIDENTIAL = / (?:non|not) confidential /
/** Form numbers mean a tax form only on a scan or PDF, and not beside words that make them a week, an invoice or an order. */
const TAX_FORM = / (?:w ?[249]s?|1099(?: ?(?:int|div|misc|nec|b|k|r|g))?|1040(?: ?(?:es|sr|x|nr))?|k 1) /
const NOT_A_FORM = / (?:weeks?|sprint|sales|reports?|plans?|schedule|roadmap|invoices?|inv|orders?|po|receipts?|tickets?|quotes?|items?|parts?|versions?|room|flight) /
const FOLDERS = / (?:taxes|tax|medical|health) /

const spaced = (name: string): string => ` ${name.replace(/([a-z])([A-Z])/g, '$1 $2').toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim()} `

/** Why to ask about a file of this name (`looks like tax records`), or undefined for a name that says nothing. `folders` are the ones it is in, inside the workspace. */
export function sensitiveName(path: string, folders: readonly string[] = []): string | undefined {
  const file = basename(path), lower = file.toLowerCase(), ext = extname(lower)
  if (/^\.env(?:\.|$)/.test(lower)) return /\.(?:example|sample|template|dist|defaults?)$/.test(lower) ? undefined : 'looks like it holds passwords or keys'
  if (/^id_(?:rsa|dsa|ecdsa|ed25519)$/.test(lower) || KEY_FILES.has(ext) || lower === '.netrc' || lower === '.pgpass'
    || /^(?:credentials?|secrets?)(?:\.(?:json|ya?ml|toml|ini|txt|csv|env))?$/.test(lower)) return 'looks like it holds passwords or keys'
  if (!DOCUMENTS.has(ext)) return undefined
  const name = spaced(ext ? file.slice(0, -ext.length) : file)
  const found = NAMES.find(([pattern]) => pattern.test(name))?.[1]
  if (found) return found
  if (SCANS.has(ext) && TAX_FORM.test(name) && !NOT_A_FORM.test(name)) return 'looks like a tax form'
  if (CONFIDENTIAL.test(name) && !NOT_CONFIDENTIAL.test(name)) return 'is marked confidential'
  if (!ext) return undefined
  for (const folder of folders) {
    const label = spaced(folder)
    if (FOLDERS.test(label) || NAMES.some(([pattern]) => pattern.test(label))) return `is in the folder “${folder}”`
  }
  return undefined
}

/** More of a text than this is not looked at; no tool result reaches a model that long. */
const MAX_TEXT = 1_000_000
/** A number starts after anything but a letter, digit or hyphen; `\n412…` in the JSON of a command's output is the start of a line. */
const SSN = /(?:(?<![\w-])|(?<=\\[nrt]))(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}(?![\w-])/g
const SAMPLE_SSNS = new Set(['123-45-6789', '078-05-1120', '219-09-9999'])
const CARD = /(?:(?<![\w.-])|(?<=\\[nrt]))(?:\d[ -]?){12,18}\d(?![\w-])/g
const SAMPLE_CARDS = /^(?:4242424242424242|4111111111111111|4012888888881881|4000056655665556|5555555555554444|5105105105105100|378282246310005|371449635398431|6011111111111117|(\d)\1+)$/
const PASSPORT_LINE = /(?<![A-Z0-9<])P[A-Z<][A-Z]{3}[A-Z<]{39}(?![A-Z0-9<])/
const PRIVATE_KEY = /-----BEGIN (?:[A-Z]+ )*PRIVATE KEY-----/
/** Written by people into code and logs, where they are mostly not secrets. */
const WEAK_CREDENTIALS = new Set(['jwt_token', 'bearer_token', 'credential_field'])

/** Labels of a form or the heads of a table's columns: at the start of a line or cell and followed by a separator. */
const labels = (words: string): RegExp => new RegExp(`(?:^|[\\n,;|\\t"])[ \\t]*(${words})[ \\t]*(?="?[ \\t]*(?:[:,;|\\t\\n\\r]|$))`, 'gi')
const HEALTH = labels('patient(?: name| id)?|diagnos[ie]s|date of birth|dob|medical record(?: number| no)?|mrn|medications?|allergies|insurance id|member id|blood pressure')
const PAY = labels('employee(?: name| id)?|gross pay|net pay|base salary|annual salary|salary|bonus|hourly rate|federal tax(?: withheld)?|withholding|bank account')

const distinct = (text: string, pattern: RegExp, accept: (match: string) => string | undefined): number => {
  const seen = new Set<string>()
  for (const [match] of text.matchAll(pattern)) { const value = accept(match); if (value !== undefined) seen.add(value) }
  return seen.size
}
const labelled = (text: string, pattern: RegExp, needed: RegExp): boolean => {
  const seen = new Set<string>()
  for (const [, label] of text.matchAll(pattern)) if (label) seen.add(label.toLowerCase().replace(/ (?:name|id|number|no|withheld)$/, ''))
  return seen.size >= 3 && [...seen].some(label => needed.test(label))
}
const ssn = (match: string): string | undefined => SAMPLE_SSNS.has(match) ? undefined : match
function card(match: string): string | undefined {
  const digits = match.replace(/\D/g, '')
  if (!/^(?:4\d{12}(?:\d{3}){0,2}|5[1-5]\d{14}|2[2-7]\d{14}|3[47]\d{13}|6(?:011|5\d\d)\d{12})$/.test(digits) || SAMPLE_CARDS.test(digits)) return undefined
  let sum = 0
  for (let i = 0; i < digits.length; i += 1) { let d = Number(digits[digits.length - 1 - i]); if (i % 2) { d *= 2; if (d > 9) d -= 9 } sum += d }
  return sum % 10 === 0 ? digits : undefined
}
const counted = (count: number, one: string, many: string): string => count === 1 ? `what looks like ${one}` : `what look like ${count} ${many}`

/** What in a text a person would want to be asked about (`what look like 12 Social Security numbers`), or undefined. */
export function sensitiveText(given: string): string | undefined {
  // The output of a command arrives as JSON, with its line ends and quotes escaped.
  const text = given.slice(0, MAX_TEXT).replace(/\\([nrt"])/g, (_, c: string) => c === '"' ? '"' : c === 't' ? '\t' : '\n')
  if (PRIVATE_KEY.test(text) || findCredentialPatterns(text).some(name => !WEAK_CREDENTIALS.has(name))) return 'what looks like a password or key'
  // One number alone could be a part number, so it takes a label beside it, or several of them.
  const ssns = distinct(text, SSN, ssn)
  if (ssns >= 3 || (ssns > 0 && /\b(?:ssns?|social security|tax ?id|taxpayer)\b/i.test(text))) return counted(ssns, 'a Social Security number', 'Social Security numbers')
  const cards = distinct(text, CARD, card)
  if (cards >= 3 || (cards > 0 && /\b(?:card|visa|mastercard|amex|cvv|cvc)\b/i.test(text))) return counted(cards, 'a payment card number', 'payment card numbers')
  if (PASSPORT_LINE.test(text)) return 'what looks like a passport'
  if (labelled(text, HEALTH, /^(?:patient|diagnos|medical record|mrn|medication)/)) return 'what look like health records'
  if (labelled(text, PAY, /^(?:gross pay|net pay|base salary|annual salary|salary|hourly rate)/)) return 'what looks like people’s pay'
  return undefined
}

/** The text with such numbers and keys taken out, for a reply that leaves this computer when the file it came from does not. */
export function maskSensitiveNumbers(text: string, mark = '[kept on this computer]'): string {
  return text
    .replace(SSN, match => ssn(match) === undefined ? match : mark)
    .replace(CARD, match => card(match) === undefined ? match : mark)
    .replace(/-----BEGIN (?:[A-Z]+ )*PRIVATE KEY-----[\s\S]*?(?:-----END (?:[A-Z]+ )*PRIVATE KEY-----|$)/g, mark)
    .replace(/\b(?:sk-(?:ant-)?[A-Za-z0-9_-]{16,}|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|xox[abprs]-[A-Za-z0-9-]{10,}|AIza[0-9A-Za-z_-]{35})\b/g, mark)
}
