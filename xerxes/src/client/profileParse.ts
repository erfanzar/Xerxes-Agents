// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { PROFILE_TEXT_LIMIT, type ProfileCategory, type ProfileDraft, type ProfileScope } from './personalization.js'
import { categoryFor, comparableText, PAYLOAD_TAG, profileTextProblem, PROFILE_TOKEN, searchable, splitLong } from './personalizationRecall.js'
import { announcesCredential, looksLikeValue, namesCredential, namesCredentialValue, sentences } from './profileSecrets.js'
import { redactString } from '../security/redact.js'

/** Copied by the owner into another AI. The headings and bullets below are what parseProfileText reads best. */
export const PROFILE_PROMPT = `I am moving to another assistant and want it to know me as well as you do. Write down everything you know about me, using your saved memory, my custom instructions and our past conversations.

Cover each of these, in this order, with these exact headings:

## Background
## Work and projects
## Goals
## Preferences
## Communication style
## Workflow and tools
## Experience and skills
## Recurring topics
## Recent conversations

Rules:
- Be complete. Include small details and everything I bring up often. Do not shorten or merge facts to save space. There is no length limit.
- Put one fact on each line, starting with "- ". Do not nest bullets.
- Write each fact as a full first-person sentence, such as "- I prefer short answers with code first."
- Make every line understandable by itself. Name the project, tool or person instead of writing "it" or "this".
- For projects, say what each one is, my role, its status, the tools it uses and the decisions I made.
- For recent conversations, say what I asked about, what was decided and what is still open. Add dates when you know them.
- Use only what I told you or what our conversations show. Do not guess or fill gaps. If something may be out of date, say so in the same line. Leave out headings you know nothing about.
- Leave out passwords, API keys, access tokens, account and card numbers, email addresses, phone numbers and street addresses.
- Reply with the headings and lines only. No introduction, no closing question, no tables, no code blocks, no citations.

If you run out of room, stop at the end of a line. I will reply "continue" so you can carry on from there.`

/** `sentence` counts within the line. Contact details are masked; text near a credential is left out. */
export interface ProfileRejection { readonly reason: string; readonly line?: number; readonly sentence?: number; readonly text?: string }

interface Context { readonly title: string; readonly label: string; readonly category: ProfileCategory | undefined; readonly line: number; used: boolean }
interface Unit { text: string; readonly line: number; readonly context: readonly Context[]; labelOnly: boolean }

// Ask the validator for its wording, so both always agree on what is private.
const PRIVATE = profileTextProblem('password: example')!
const NEARBY = 'Next to a possible password or key, so it was left out too.'
const NO_SENTENCES = `${PRIVATE} This line has no clear end of sentence, so all of it was left out.`
export const isPrivateProblem = (problem: string | undefined): boolean => problem === PRIVATE

const GENERIC = /\b(?:a|about|active|an|and|answers?|background|bio|career|chats?|common|communication|conversations?|current(?:ly)?|details?|dislikes|discussions?|education|environment|everything|experience|expertise|facts?|for|format(?:ting)?|frequent(?:ly)?|general|goals?|habits?|history|hobbies|how|i|identity|in|info|information|interests?|is|job|key|know|knowledge|likes?|long|me|memor(?:y|ies)|misc(?:ellaneous)?|my|notes?|of|on|ongoing|or|other|overview|past|personal|plans?|preferences?|priorities|process(?:es)?|professional|profile|projects?|recent|recurring|responses?|role|routines?|saved|setup|short|skills?|stack|style|summary|tech(?:nical|nology)?|term|the|themes?|to|tone|tool(?:s|ing)?|topics?|user|values|what|with|work(?:flows?|ing|s)?|writing|you|your|\d+)\b/gi
const CATEGORIES: readonly (readonly [ProfileCategory, RegExp])[] = [
  ['communication', /\b(?:communicat\w*|tone|writing|responses?|answers?|format\w*)\b/i],
  ['workflow', /\b(?:workflows?|tool(?:s|ing)?|habits?|routines?|process(?:es)?|setup|environment|stack)\b/i],
  ['experience', /\b(?:experience|skills?|expertise|knowledge|education)\b/i],
  ['preference', /\b(?:prefer\w*|likes|dislikes|values)\b/i],
  ['background', /\b(?:background|about|personal|identity|bio|work|job|career|role|projects?|goals?|plans?|priorities|topics?|themes?|interests?|hobbies|recent|conversations?|chats?)\b/i],
]
// Bold or "Label:" lines have no level. These are about the person, so they end a project's section.
const PERSON = /\b(?:about (?:me|you)|background|communication|experience|preferences?|recent|recurring|skills?|workflow)\b/i
const SECRET_LABEL = /\b(?:pass(?:word|phrase|code)|api[ _-]?key|(?:access|api|auth) token|secret|credential|private key)s?\b/i
const CHATTER = /^(?:here(?:'s| is| are)\b.{0,80}\b(?:know|summary|everything|profile|list|overview|memory|facts)\b|(?:sure|certainly|of course|absolutely|got it)\b[,.! ]|let me know\b|feel free\b|would you like\b|do you want\b|want me to\b|if you(?:'d| would)? (?:want|like)\b.{0,80}\bi (?:can|could|will)\b|i can also\b|that(?:'s| is) everything\b|continue[.!]?$)/i
const REFERS_BACK = /^(?:that|this|it|which|those|these)\b/i
const CODE_FENCE = /^(?!(?:text|txt|plain|plaintext|markdown|md)\b)\S/i
const BULLET = /^(\s*)(?:[-*+•◦▪‣–—]|\d{1,3}[.)])\s+(?:\[[ xX]\]\s+)?(.*)$/
const SENTENCE_END = /[.!?:;…。؟]["'”’)\]]*$/u

/** Show what a reader sees: no invisible characters, private-use citation marks or decoration. */
function visible(raw: string): string {
  return raw.replace(/(?<=\p{Script=Arabic})‌(?=\p{Script=Arabic})/gu, ' ').replace(/[\p{Cf}\p{Co}\p{Cs}]/gu, '').replace(/[\x00-\x08\x0b-\x1f\x7f-\x9f\p{Zl}\p{Zp}]/gu, ' ')
}

function inline(text: string): string {
  return text.replace(/!?\[([^\][]{1,300})\]\((https?:\/\/[^\s()]{1,1000})(?:\s+"[^"]*")?\)/g, (_, label: string, url: string) => label === url ? url : `${label} (${url})`)
    .replace(/(\*\*|__|~~)(?=\S)(.+?)(?<=\S)\1/g, '$2').replace(/(?<![\w*])\*(?=\S)([^*]+?)(?<=\S)\*(?![\w*])/g, '$1')
    .replace(/`([^`]+)`/g, '$1').replace(/\\([\\`*_{}[\]()#+.!|~>-])/g, '$1').replace(/\s+/g, ' ').trim()
}

/** Why each sentence of a line must be left out. A credential also takes its neighbours with it:
 * the value may be in another sentence, and losing a fact is better than saving a password. */
function privateParts(parts: readonly string[], full: (part: string) => string): (string | undefined)[] {
  const plain = parts.map(part => searchable(part))
  const isPrivate = (text: string) => profileTextProblem(text) === PRIVATE || namesCredentialValue(text)
  const reasons = parts.map((part, i) => isPrivate(searchable(full(part))) || announcesCredential(plain[i]!) ? PRIVATE : undefined)
  for (const [i, text] of plain.entries()) {
    // A phone number or assignment cut in two by a full stop.
    const next = plain[i + 1]
    if (next !== undefined && !reasons[i] && !reasons[i + 1] && isPrivate(`${text.replace(/[.!?…]+$/, '')} ${next}`)) reasons[i] = reasons[i + 1] = PRIVATE
  }
  for (const [i, text] of plain.entries()) {
    if (reasons[i] !== PRIVATE) continue
    const announced = announcesCredential(text)
    if (!announced && !namesCredential(text) && !namesCredentialValue(text)) continue
    if (REFERS_BACK.test(text) && i) reasons[i - 1] ??= NEARBY
    const end = announced ? plain.length : Math.min(plain.length, i + 2)
    for (let j = i + 1; j < end; j++) reasons[j] ??= NEARBY
  }
  return reasons
}

/** A contact detail can be masked exactly. Anything that may be a credential cannot be shown. */
function maskedContact(text: string): string | undefined {
  const normal = searchable(text), masked = redactString(normal).replace(/\+\d{1,3}[\s.-]*(?=\[redacted\])/g, '')
  if (masked === normal || PROFILE_TOKEN.test(normal) || namesCredential(normal) || namesCredentialValue(normal) || profileTextProblem(masked.slice(0, PROFILE_TEXT_LIMIT)) === PRIVATE) return undefined
  return masked
}

function context(title: string, line: number): Context {
  const rest = title.replace(GENERIC, '').replace(/[^\p{L}\p{N}]/gu, '')
  return { title, label: rest ? title : '', category: CATEGORIES.find(([, pattern]) => pattern.test(title))?.[0], line, used: false }
}

const cells = (row: string): string[] => row.trim().replace(/^\||\|$/g, '').split(/(?<!\\)\|/).map(inline)

/** Read headings, lists, paragraphs, tables and fenced text from any AI's answer. Every
 * non-blank line ends up in a draft, in a draft's leading label, or in `rejected`. */
export function parseProfileText(source: string, scope: ProfileScope): { drafts: ProfileDraft[]; rejected: ProfileRejection[] } {
  const units: Unit[] = [], rejected: ProfileRejection[] = []
  const fences: { mark: string; code: boolean; line: number }[] = []
  let headings: { level: number; context: Context }[] = []
  let items: { indent: number; unit: Unit; context: Context | undefined }[] = []
  let hidden: { until: RegExp; reason: string; line: number; text: string[] } | undefined
  let last: Unit | undefined, blank = true, header: string[] | undefined

  function reject(reason: string, line: number, text: string, sentence?: number) {
    const flat = text.replace(/\s+/g, ' ').trim(), at = { line, ...(sentence === undefined ? {} : { sentence }) }
    if (reason === NEARBY) { rejected.push({ reason, ...at }); return }
    const secret = reason === PRIVATE || reason === NO_SENTENCES || splitLong(flat, PROFILE_TEXT_LIMIT).some(part => profileTextProblem(part) === PRIVATE || namesCredentialValue(searchable(part)))
    const shown = secret ? maskedContact(flat) : flat
    rejected.push({ reason: secret && reason !== NO_SENTENCES ? PRIVATE : reason, ...at, ...(shown === undefined ? {} : { text: shown }) })
  }
  function heading(title: string, level: number, line: number) {
    for (const row of headings) if (row.level < level) row.context.used = true
    for (const row of headings) if (row.level >= level && !row.context.used) reject('Heading with nothing under it.', row.context.line, row.context.title)
    const next = context(title.replace(/^\d{1,3}[.)]\s+/, ''), line)
    const section = level > 6 && !next.label && PERSON.test(title)
    headings = [...headings.filter(row => row.level < level && !(section && row.context.label)), { level, context: next }]
    items = []
    last = undefined
  }
  function unit(text: string, line: number, parents: readonly Context[] = []): Unit {
    const all = [...headings.map(row => row.context), ...parents]
    for (const row of all) row.used = true
    last = { text, line, context: all, labelOnly: false }
    units.push(last)
    return last
  }

  const lines = source.split(/\r\n?|\n/)
  for (const [index, original] of lines.entries()) {
    const line = index + 1
    let raw = visible(original)
    if (hidden) {
      hidden.text.push(raw)
      if (hidden.until.test(raw)) { reject(hidden.reason, hidden.line, hidden.text.join(' ')); hidden = undefined }
      continue
    }
    const mark = /^\s*(?:>\s?)*(`{3,}|~{3,})\s*(.*)$/.exec(raw)
    const open = fences.at(-1)
    if (mark?.[1]) {
      const closes = open && !mark[2]?.trim() && mark[1][0] === open.mark[0] && mark[1].length >= open.mark.length
      if (closes) {
        fences.pop()
        if (open.code) { reject('Code block, not a note.', open.line, lines.slice(open.line, index).map(visible).join(' ') || original) }
        continue
      }
      if (!open?.code) { fences.push({ mark: mark[1], code: CODE_FENCE.test(mark[2] ?? ''), line }); last = undefined; continue }
    }
    if (open?.code) continue
    if (/-----BEGIN [^-]*PRIVATE KEY-----/i.test(raw) && !/-----END/i.test(raw)) { hidden = { until: /-----END [^-]*PRIVATE KEY-----/i, reason: PRIVATE, line, text: [raw] }; continue }
    if (raw.includes('<!--') && !raw.includes('-->')) { hidden = { until: /-->/, reason: 'Hidden comment.', line, text: [raw] }; continue }
    const tag = PAYLOAD_TAG.exec(raw)?.[0]
    if (tag && !tag.startsWith('</') && !tag.endsWith('/>') && !raw.includes('</')) {
      hidden = { until: new RegExp(`</${/\w[\w-]*/.exec(tag)![0]}\\s*>`, 'i'), reason: 'Prompt or code markup, not a note.', line, text: [raw] }
      continue
    }
    raw = raw.replace(/^\s*(?:>\s?)+/, '')
    if (!raw.trim()) { blank = true; header = undefined; continue }
    // Rules and table separators carry no content.
    if (/^\s*(?:(?:[-*_=]\s*){3,}|\|?(?:\s*:?-{2,}:?\s*\|)+(?:\s*:?-{2,}:?)?\s*)$/.test(raw)) { last = undefined; blank = true; continue }
    if (/^\s*\|.*\|\s*$/.test(raw)) {
      const row = cells(raw)
      if (/^\s*\|?[\s:|-]*-{2,}[\s:|-]*$/.test(lines[index + 1] ?? '')) { header = row; continue }
      const text = row.map((cell, i) => cell && header?.[i] ? `${header[i]}: ${cell}` : cell).filter(Boolean).join('; ')
      if (text) unit(text, line)
      last = undefined
      continue
    }
    const atx = /^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$/.exec(raw)
    if (atx?.[1]) { heading(inline(atx[2] ?? '').replace(/:$/, ''), atx[1].length, line); blank = false; continue }
    const bullet = BULLET.exec(raw)
    if (bullet) {
      const indent = bullet[1]!.replaceAll('\t', '    ').length, text = inline(bullet[2]!)
      items = items.filter(item => item.indent < indent)
      const parent = items.at(-1)
      if (parent && !parent.context) {
        // "Xerxes: an agent runtime" labels its children "Xerxes". A bare "Xerxes" is only a label.
        const label = /^(.{1,80}?):(?:\s|$)/.exec(parent.unit.text)?.[1] ?? (parent.unit.text.length <= 80 && !SENTENCE_END.test(parent.unit.text) ? parent.unit.text : '')
        parent.context = context(label, parent.unit.line)
        if (label && parent.unit.text.replace(/:$/, '') === label) parent.unit.labelOnly = true
      }
      if (text) items.push({ indent, unit: unit(text, line, items.flatMap(item => item.context ?? [])), context: undefined })
      blank = false
      continue
    }
    const text = inline(raw)
    const indented = /^\s{2,}/.test(raw) && items.length > 0
    const wrapped = !blank && last && !SENTENCE_END.test(last.text) && /^\p{Ll}/u.test(text)
    if (last && (wrapped || (indented && !blank))) { last.text += ` ${text}`; continue }
    if (!indented) items = []
    // "Projects:" introduces the lines below it until a separate paragraph starts.
    if (blank && headings.at(-1)?.level === 8 && headings.at(-1)!.context.used) headings.pop()
    blank = false
    if (CHATTER.test(text.replaceAll('’', "'"))) { reject('A comment from the AI, not a fact about you.', line, text); last = undefined; continue }
    if (/^\s*(\*\*|__)[^*]+\1:?\s*$/.test(raw)) { heading(text.replace(/:$/, ''), 7, line); continue }
    if (text.length <= 120 && text.endsWith(':')) { heading(text.slice(0, -1), 8, line); continue }
    unit(text, line, items.flatMap(item => item.context ?? []))
  }
  if (hidden) reject(hidden.reason, hidden.line, hidden.text.join(' '))
  const unclosed = fences.find(fence => fence.code)
  if (unclosed) reject('Code block, not a note.', unclosed.line, lines.slice(unclosed.line).map(visible).join(' ') || 'Empty code block')
  for (const row of headings) if (!row.context.used) reject('Heading with nothing under it.', row.context.line, row.context.title)

  const drafts: ProfileDraft[] = [], seen = new Set<string>()
  // Lines still watched after "My password is below." ended a line.
  let watch = 0
  for (const { text, line, context: parents, labelOnly } of units) {
    if (labelOnly) continue
    if (parents.some(row => SECRET_LABEL.test(row.title))) { rejected.push({ reason: PRIVATE, line }); continue }
    const category = parents.findLast(row => row.category)?.category ?? categoryFor(text, true) ?? 'background'
    const labels = parents.flatMap(row => row.label && !text.toLowerCase().startsWith(row.label.toLowerCase()) ? row.label : [])
    // A short item such as "JAX sharding" needs its section name to mean anything later.
    if (!labels.length && !text.includes(':') && text.split(' ').length < 4 && !SENTENCE_END.test(text) && parents.length) labels.push(parents.at(-1)!.title)
    let prefix = [...new Set(labels.filter(Boolean))].join(': ')
    if (prefix.length > 300) prefix = labels.at(-1)!.slice(0, 300)
    const full = (part: string) => prefix ? `${prefix}: ${part}` : part
    const keep = (part: string) => {
      const note = full(part), key = comparableText(note)
      if (seen.has(key)) { reject('Repeated in this text.', line, note); return }
      seen.add(key)
      drafts.push({ text: note, category, scope })
    }
    const parts = sentences(text), left = privateParts(parts, full)
    if (watch) {
      for (const [i, part] of parts.entries()) if ((watch === 3 && !i) || looksLikeValue(part)) left[i] ??= NEARBY
      watch--
    }
    if (announcesCredential(searchable(parts.at(-1)!))) watch = 3
    const unsafe = left.some(Boolean)
    if (!unsafe && !profileTextProblem(full(text))) { keep(text); continue }
    // Save the good sentences. Only an over-long one is also divided between notes.
    const max = PROFILE_TEXT_LIMIT - prefix.length - 2
    let run = ''
    const good: string[] = []
    // Checking a whole note at once keeps one enormous line fast. Only a refused note is built up slowly.
    const save = () => {
      for (const [i, part] of good.entries()) {
        const joined = run ? `${run} ${part}` : part
        if (!i && good.length > 1 && !profileTextProblem(full(good.join(' ')))) { keep(good.join(' ')); break }
        if (!profileTextProblem(full(joined))) { run = joined; continue }
        if (run) keep(run)
        run = part
      }
      if (run) keep(run)
      run = ''
      good.length = size = 0
    }
    let size = 0
    for (const [i, sentence] of parts.entries()) {
      const number = parts.length > 1 ? i + 1 : undefined
      if (left[i]) {
        reject(left[i] === PRIVATE && parts.length === 1 && sentence.length > 300 ? NO_SENTENCES : left[i]!, line, sentence, number)
        continue
      }
      for (const part of splitLong(sentence, max)) {
        const issue = profileTextProblem(full(part))
        if (issue) { save(); reject(issue, line, part, number); continue }
        if (size + part.length > max) save()
        good.push(part)
        size += part.length + 1
      }
    }
    save()
  }
  rejected.sort((a, b) => a.line! - b.line! || (a.sentence ?? 0) - (b.sentence ?? 0))
  return { drafts, rejected }
}
