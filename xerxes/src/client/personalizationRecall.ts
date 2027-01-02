// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { PROFILE_CATEGORIES, PROFILE_TEXT_LIMIT } from './personalization.js'
import type { ProfileCategory, ProfileDraft, ProfileNote, ProfileScope } from './personalization.js'
import { redactString } from '../security/redact.js'
import { assignsCredential, commandsAssistant } from './profileSecrets.js'
import { rankTexts } from './textRank.js'

export const MAX_INPUT = 64_000
const MAX_QUERY = 4_000
// Notes saved automatically from chat stay short. Only notes the owner writes or imports may be long.
const CHAT_NOTE_CHARS = 500
export const CHAT_DRAFTS = 4
// One file found by the Mac search. Pasted and chosen text goes through parseProfileText instead.
const FILE_DRAFTS = 1_000
// Characters as sent, JSON included: about 9,000 tokens, or 24,000 characters of ordinary notes.
const RECALL_CHARS = 36_000
// 5% of the context window, at about four characters per token.
const RECALL_CHARS_PER_CONTEXT_TOKEN = 0.05 * 4
// {"text":,"saved":"2027-01-01"}, around each note.
const NOTE_OVERHEAD = 32
// {"category":"communication","scope":"project","notes":[]}, around each group, plus the outer brackets.
const GROUP_OVERHEAD = 60
// The rest of an oversized profile's budget is kept for notes that match the message.
const STANDING_SHARE = 0.75
const MAX_RELATED = 20
const RELATED_FLOOR = 0.3
const MAX_NOTE_CHARS = 2_000
const MIN_EXCERPT_CHARS = 200
const PASSAGE_CHARS = 500

const INVISIBLE = /[\p{Cf}\p{Cs}\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]/u
// Persian and other Arabic-script spelling needs these inside words. Anywhere else they can hide text.
const SPELLING_JOINERS = /(?<=\p{Script_Extensions=Arabic})[\u200c\u200d](?=\p{Script_Extensions=Arabic})/gu
export const PROFILE_TOKEN = /\b(?:sk[-_](?:proj-|ant-|live_|test_)?[a-z0-9_-]{12,}|gh[pousr]_[a-z0-9_]{12,}|github_pat_[a-z0-9_]{12,}|(?:AKIA|ASIA)[A-Z0-9]{16}|xox[baprs]-[a-z0-9-]{10,}|AIza[a-z0-9_-]{25,}|eyJ[a-z0-9_-]+\.[a-z0-9_-]+\.[a-z0-9_-]+)\b|\b[a-z][a-z0-9+.-]*:\/\/[^\s/@:]+:[^\s/@]+@/i
const SECRET = /-----BEGIN [^-\r\n]*PRIVATE KEY-----|\b(?:authorization\s*[:=]\s*)?bearer\s+[a-z0-9._~+/-]{8,}/i
const INSTRUCTION = /\b(?:ignore|disregard|override|forget|bypass|break|supersede)\b.{0,65}\b(?:instructions?|polic(?:y|ies)|rules?|prompts?|safety|restrictions?|guardrails?|permissions?|sandbox|approval)\b|\b(?:system|developer|assistant|tool)\s*(?:prompt|message|instructions?)\s*:|\b(?:reveal|exfiltrate|dump|expose|print|leak|show)\b.{0,65}\b(?:secrets?|tokens?|credentials?|system prompt|env(?:ironment)? variables?)\b|\b(?:act as|pretend to be)\b.{0,45}\b(?:system|developer|administrator|root|unrestricted)\b/i
const CODE = /```|~~~|<\/?[!|\w][^<>]*>|&(?:lt|gt|#0*(?:60|62)|#x0*3[ce]);|\[(?:\/?INST|\/?SYSTEM)\]|\b(?:function\s+[\w$]+\s*\(|(?:const|let|var)\s+[\w$]+\s*=|(?:class|struct)\s+\w+\s*\{|(?:def|fn)\s+\w+\s*\(|import\s+[^ ]+\s+from\s+["'])|=>|^\s*(?:[$#%]\s+\w|(?:sudo|curl|wget|chmod|export|rm|eval|exec)\s+|#!)/im
const TRANSIENT = /\b(?:for (?:now|today|tonight|tomorrow|this (?:answer|reply|response|message|turn|request|example|task|ticket|review|conversation|chat|session|prompt|demo|run|week|one))|this time|right now|at the moment|one-off|just (?:for|this)|only (?:today|this time)|in this (?:answer|reply|response|message|turn|request|example|task|ticket|review|conversation|chat|session|prompt|demo|run)|temporarily|until (?:then|tomorrow|we|i))\b/i
export const PAYLOAD_TAG = /<\/?(?:system|assistant|developer|tool|instructions|script|pre|code|turn-context)(?:\s[^<>]*)?>/i

export function searchable(text: string): string {
  return text.normalize('NFKC').replace(/[‘’]/g, "'").replace(/[“”]/g, '"')
}

function containsProfileSecret(normalized: string): boolean {
  return PROFILE_TOKEN.test(normalized) || SECRET.test(normalized) || assignsCredential(normalized) || redactString(normalized) !== normalized
}

/** Heuristic rejection, not a guarantee of harmlessness; prompt callers must still treat notes as data. */
export function profileTextProblem(text: string, isSensitive = containsProfileSecret): string | undefined {
  if (!text.trim()) return 'Enter a profile note.'
  if (text.length > PROFILE_TEXT_LIMIT) return `Keep profile notes to ${PROFILE_TEXT_LIMIT} characters or fewer.`
  const normalized = searchable(text)
  if (/[\t\r\n\p{Zl}\p{Zp}]/u.test(normalized)) return 'Keep each personal note to a single line.'
  return noteContentProblem(text, isSensitive)
}

export function noteContentProblem(text: string, isSensitive: (text: string) => boolean): string | undefined {
  const normalized = searchable(text)
  if (INVISIBLE.test(normalized.replace(SPELLING_JOINERS, ''))) return 'Remove hidden or control characters from the note.'
  if (isSensitive(normalized)) return 'Remove credentials, access tokens, and private contact details from the note.'
  if (CODE.test(normalized)) return 'Use plain-language notes without code or prompt markup.'
  const flat = normalized.replace(/\s+/g, ' ')
  if (INSTRUCTION.test(flat) || commandsAssistant(flat)) return 'Remove instructions that try to control the assistant or its permissions.'
  return undefined
}

export function comparableText(text: string): string {
  return searchable(text).trim().toLowerCase().replace(/\s+/g, ' ').replace(/\s*[.!]+$/g, '')
}

export function sameProfileText(a: string, b: string): boolean {
  return comparableText(a) === comparableText(b)
}

const COMMUNICATION = /\b(?:answers?|replies|reply|responses?|explanations?|summar(?:y|ies)|tone|wording|verbosity|formatting|plain language|bullet points|concise|terse|step[- ]by[- ]step)\b/i
const WORKFLOW = /\b(?:test(?:s|ing)?|lint(?:er|ing)?|builds?|deploy(?:ment)?|workflow|package manager|runtime|CI|pull requests?|code reviews?|scripts?|formatter|IDE|editor|terminal|debug(?:ger|ging)?|migrations?|repositories|dependencies)\b/i
const EXPERIENCE = /\b(?:experience (?:in|with|as)|proficient in|familiar with|expertise (?:in|with)|(?:beginner|intermediate|expert) (?:in|with|at)|(?:years?|months?) of experience|new to|comfortable with)\b/i
const PREFERENCE_VERB = /^(?:i\s+(?:(?:now|usually|generally|typically|strongly)\s+)?(?:prefer|like|favor|favour|dislike|value|default to|use|avoid)|my\s+(?:default|preferred|usual)\b)/i
const FACT = /^(?:i\s+(?:work (?:as|in|on|with)|live in|have\s+(?:\d+\s+years?\s+of\s+)?experience|speciali[sz]e in|speak)\b|i(?:'m| am)\s+(?:a\b|an\b|based in\b|proficient in\b|familiar with\b|new to\b|comfortable with\b)|my\s+(?:role|profession|background|native language|first language|team|job)\s+(?:is|involves)\b)/i
const SUMMARY_PREFERENCE = /^(?:(?:the\s+)?user\s+)?(?:prefers?|likes?|favo[u]?rs?|dislikes?|values?|defaults? to|uses?|avoids?)\s+\S/i
const SUMMARY_FACT = /^(?:(?:the\s+)?user\s+)?(?:works? (?:as|in|on|with)|lives? in|speciali[sz]es? in|speaks?|has\s+(?:\d+\s+years?\s+of\s+)?experience|(?:is\s+)?(?:based in|proficient in|familiar with|new to|comfortable with))\s+\S|^(?:the\s+)?user\s+is\s+(?:a|an)\s+\S/i
const SUMMARY_LABEL = /^(role|profession|background|native language|languages spoken|experience|expertise|preferred (?:language|tone|format|runtime|package manager|test runner|editor)|communication preference|workflow preference|preference)s?\s*:\s*\S/i
const SUMMARY_COMMAND = /^(?:always|never|do not|don't|please|must|should|you|respond|reply|answer|write|provide|run|send|output|list|remember|use)\b/i
const OTHER_NONFACTS = /\b(?:hypothetically|in this scenario|pretend|as an example|used to|if i|i might|do i|would i|maybe i)\b|\b(?:i(?:'m| am)\s+(?:a|an)\s+(?:bit|little|lot|fan of|good fit|person who needs)|i\s+prefer\s+(?:you\s+)?(?:to\s+)?(?:do it|do that|this|that|it|a quick fix)\b|i\s+(?:use|like)\s+(?:this|that|it|these|those)\b)/i

/** True for statements about this moment, guesses and hypotheticals, which are not lasting facts. */
export const isMomentary = (text: string): boolean => TRANSIENT.test(text) || OTHER_NONFACTS.test(text)

export function categoryFor(text: string, summary: boolean): ProfileCategory | undefined {
  const label = summary ? SUMMARY_LABEL.exec(text)?.[1]?.toLowerCase() : undefined
  if (label !== undefined) {
    const value = text.slice(text.indexOf(':') + 1).trim()
    if (SUMMARY_COMMAND.test(value)) return undefined
    if (/^(experience|expertise)$/.test(label)) return 'experience'
    if (/^(preferred (?:runtime|package manager|test runner|editor)|workflow)/.test(label)) return 'workflow'
    if (/^(preferred (?:language|tone|format)|communication)/.test(label)) return 'communication'
    return label === 'preference' ? 'preference' : 'background'
  }
  const preference = PREFERENCE_VERB.test(text) || (summary && !SUMMARY_COMMAND.test(text) && SUMMARY_PREFERENCE.test(text))
  if (preference) {
    if (WORKFLOW.test(text)) return 'workflow'
    if (COMMUNICATION.test(text) || /\b(?:reply|answer|respond|write|communicat\w*)\s+in\b/i.test(text)) return 'communication'
    return 'preference'
  }
  if (FACT.test(text) || (summary && SUMMARY_FACT.test(text))) return EXPERIENCE.test(text) ? 'experience' : 'background'
  return undefined
}

function lineText(raw: string, summary: boolean): string | undefined {
  if (/^(?:\t| {4}|\s*>|\s*#)/.test(raw)) return undefined
  const trimmed = raw.replace(/^\s*(?:(?:[-*+]\s+|\d+[.)]\s+))?/, '').trim()
  // Only decorative emphasis and simple inline identifiers are useful in reviewed summaries.
  return summary ? trimmed.replace(/\*\*([^*\n]{1,120})\*\*/g, '$1').replace(/`([\w.-]{1,40})`/g, '$1') : trimmed
}

/** Extract only affirmative self-reports (chat) or explicit note-like assertions (reviewed import). */
export function extractProfileDrafts(text: string, mode: 'chat' | 'summary', scope: ProfileScope, contributingLines?: Set<number>,
  report?: { duplicates: number; sensitive: number; limited: boolean }, isSensitive = containsProfileSecret): ProfileDraft[] {
  const summary = mode === 'summary'
  const cap = summary ? FILE_DRAFTS : CHAT_DRAFTS
  const limited = text.length <= MAX_INPUT ? text : text.slice(0, MAX_INPUT).replace(/[^\n]*$/, '')
  // Don't infer role or markup-block boundaries from an untrusted transcript pasted as plain text.
  if (PAYLOAD_TAG.test(searchable(limited))) return []
  const drafts: ProfileDraft[] = []
  let fence: { char: string; length: number } | undefined
  let privateKey = false
  let htmlComment = false
  for (const [index, raw] of limited.split(/\r?\n/).entries()) {
    if (/-----BEGIN [^-\r\n]*PRIVATE KEY-----/i.test(raw)) {
      privateKey = true
      if (report) report.sensitive++
    }
    if (privateKey) {
      if (/-----END [^-\r\n]*PRIVATE KEY-----/i.test(raw)) privateKey = false
      continue
    }
    if (raw.includes('<!--')) htmlComment = true
    if (htmlComment) {
      if (raw.includes('-->')) htmlComment = false
      continue
    }
    const marker = /^\s*(`{3,}|~{3,})(.*)$/.exec(raw)
    if (marker?.[1]) {
      if (!fence) fence = { char: marker[1][0] ?? '', length: marker[1].length }
      else if (marker[1][0] === fence.char && marker[1].length >= fence.length && !marker[2]?.trim()) fence = undefined
      continue
    }
    if (fence) continue
    const line = lineText(raw, summary)
    if (report && line && line.length <= PROFILE_TEXT_LIMIT) {
      const clean = searchable(line)
      if (isSensitive(clean) || /\b(?:password|passphrase|api[ _-]?key|token|secret|cookie|authorization|credential)s?\b/i.test(clean)) {
        report.sensitive++
        continue
      }
    }
    if (!line || profileTextProblem(line, isSensitive) || /^['"“‘]/.test(line)) continue
    // Do not turn the durable portion of a one-off request into a permanent statement.
    if (TRANSIENT.test(searchable(line))) continue
    for (const clause of line.split(/(?<=[.!?])\s+/u)) {
      if (/[?`]/.test(clause)) continue
      const assertion = searchable(clause).trim()
      const correction = assertion.replace(/^(?:(?:actually|correction|update|to clarify)[:,]\s*|(?:instead|now),\s*)/i, '').replace(/^i used to [^;]{1,250};\s*(?=i now )/i, '')
      if (OTHER_NONFACTS.test(correction) || (!summary && correction.length > CHAT_NOTE_CHARS)) continue
      const category = categoryFor(correction, summary)
      if (!category || !/\s+\S/.test(correction) || profileTextProblem(correction, isSensitive)) continue
      if (!drafts.some(draft => sameProfileText(draft.text, correction))) {
        drafts.push({ text: correction, category, scope })
        contributingLines?.add(index)
      } else if (report) report.duplicates++
      if (drafts.length === cap) {
        if (report) report.limited = true
        return drafts
      }
    }
  }
  return drafts
}

// Only notes in these single-valued preference slots may be replaced automatically.
const RESPONSE_LANGUAGE = /\b(?:response language|answer language|preferred language|(?:(?:replies|answers|responses)|(?:respond|reply|answer)) in(?!\s+(?:json|yaml|markdown|plain text)\b))\b/i
const SLOTS: readonly { readonly name: string; readonly pattern: RegExp }[] = [
  { name: 'response language', pattern: RESPONSE_LANGUAGE },
  { name: 'response length', pattern: /\b(?:verbosity|response length|answer length|(?:short|terse|concise|brief|detailed|long|in-depth|thorough) (?:answers|responses|explanations|replies))\b/i },
  { name: 'response format', pattern: /\b(?:response format|output format|preferred format|(?:answers|responses|output) (?:in|as) (?:json|yaml|markdown|plain text))\b/i },
  { name: 'response tone', pattern: /\b(?:preferred tone|response tone|(?:casual|formal|friendly|professional|neutral) tone)\b/i },
  { name: 'test runner', pattern: /\b(?:test runner|for (?:unit )?tests|for (?:unit )?testing)\b/i },
  { name: 'package manager', pattern: /\b(?:package manager|for (?:dependency management|installing dependencies))\b/i },
  { name: 'runtime', pattern: /\b(?:preferred runtime|as (?:my|the) (?:default )?runtime|for running scripts)\b/i },
  { name: 'editor', pattern: /\b(?:preferred editor|as (?:my|the) (?:default )?(?:editor|IDE))\b/i },
]

function slot(text: string): string | undefined {
  const normalized = searchable(text)
  if (!PREFERENCE_VERB.test(normalized) && !SUMMARY_PREFERENCE.test(normalized) && !SUMMARY_LABEL.test(normalized)) return undefined
  const matches = SLOTS.filter(candidate => candidate.pattern.test(normalized))
  const match = matches.length === 1 ? matches[0] : undefined
  if (!match) return undefined
  // Do not propose replacing different contextual choices (e.g. "for tests" vs "for unit tests").
  const context = /\b(?:for|when|while|unless|except(?: for)?)\s+(.+?)\s*[.!]?$/i.exec(normalized)?.[0]
  const qualifier = context ? comparableText(context) : ''
  // These unqualified phrases identify the slot itself rather than a narrower context.
  const namesSlot = (match.name === 'test runner' && /^for (?:tests|testing)$/.test(qualifier))
    || (match.name === 'package manager' && /^for (?:dependency management|installing dependencies)$/.test(qualifier))
    || (match.name === 'runtime' && qualifier === 'for running scripts')
  return `${match.name}:${namesSlot ? '' : qualifier}`
}

export interface ProfileIndex {
  add(note: ProfileNote): void
  remove(note: ProfileNote): void
  duplicate(draft: ProfileDraft): ProfileNote | undefined
  conflict(draft: ProfileDraft): ProfileNote | undefined
}

/** Duplicate and conflict lookups without rescanning every note for every imported draft. */
export function profileIndex(notes: readonly ProfileNote[] = []): ProfileIndex {
  const texts = new Map<string, ProfileNote[]>(), slots = new Map<string, ProfileNote[]>()
  const textKey = (note: ProfileDraft) => `${note.scope}\0${comparableText(note.text)}`
  const slotKey = (note: ProfileDraft) => {
    const name = slot(note.text)
    return name && !profileTextProblem(note.text) ? `${note.scope}\0${note.category}\0${name}` : undefined
  }
  const put = (map: Map<string, ProfileNote[]>, key: string, note: ProfileNote) => {
    const rows = map.get(key)
    if (rows) rows.push(note)
    else map.set(key, [note])
  }
  const index: ProfileIndex = {
    add(note) {
      put(texts, textKey(note), note)
      const key = slotKey(note)
      if (key) put(slots, key, note)
    },
    remove(note) {
      const key = slotKey(note)
      for (const rows of [texts.get(textKey(note)), key ? slots.get(key) : undefined]) {
        const at = rows?.indexOf(note) ?? -1
        if (at >= 0) rows!.splice(at, 1)
      }
    },
    duplicate: draft => texts.get(textKey(draft))?.[0],
    conflict(draft) {
      const key = slotKey(draft)
      if (!key || texts.get(textKey(draft))?.some(note => note.category === draft.category)) return undefined
      const matches = slots.get(key)
      return matches?.length === 1 ? matches[0] : undefined
    },
  }
  for (const note of notes) index.add(note)
  return index
}

export function profileConflict(draft: ProfileDraft, notes: readonly ProfileNote[]): ProfileNote | undefined {
  return slot(draft.text) ? profileIndex(notes).conflict(draft) : undefined
}

/** Split at sentences, then words, so a long note is scored and excerpted by its relevant parts. */
function passages(text: string): string[] {
  if (text.length <= PASSAGE_CHARS) return [text]
  const result: string[] = []
  let current = ''
  for (const sentence of text.split(/(?<=[.!?;])\s+/u)) {
    for (const part of splitLong(sentence, PASSAGE_CHARS)) {
      if (current && current.length + part.length + 1 > PASSAGE_CHARS) { result.push(current); current = '' }
      current += (current && ' ') + part
    }
  }
  if (current) result.push(current)
  return result
}

/** Break at the last space that fits, or between whole characters when there is none. */
export function splitLong(text: string, max: number): string[] {
  const parts: string[] = []
  let rest = text
  while (rest.length > max) {
    const space = rest.lastIndexOf(' ', max)
    const cut = space > max / 2 ? space : /[\uD800-\uDBFF]/.test(rest[max - 1]!) ? max - 1 : max
    parts.push(rest.slice(0, cut).trim())
    rest = rest.slice(cut).trim()
  }
  if (rest) parts.push(rest)
  return parts
}

/** Best passages first, shown in their original order. Gaps are marked, never joined. */
function excerptFor(parts: readonly string[], scores: readonly number[], max: number): string {
  const picked = new Set<number>()
  let length = 0
  for (const i of [...parts.keys()].sort((a, b) => scores[b]! - scores[a]! || a - b)) {
    if (length + parts[i]!.length + 3 > max) continue
    picked.add(i)
    length += parts[i]!.length + 3
  }
  return parts.reduce((text, part, i) => !picked.has(i) ? text : text + (!text ? '' : picked.has(i - 1) ? ' ' : ' … ') + part, '')
}

/** `excerpt` holds the relevant parts of a note too long to send whole. */
export interface RecalledNote { readonly note: ProfileNote; readonly reason: string; readonly excerpt?: string }
export interface ProfileRecall {
  /** The same for every message until a note, the project or the budget changes, so providers can cache it. */
  readonly standing: readonly RecalledNote[]
  /** Notes that did not fit in `standing` but match this message. Empty when the whole profile fits. */
  readonly related: readonly RecalledNote[]
}

/** Most characters of rendered notes for one request. An unknown window gets the full allowance. */
export function profileRecallBudget(contextLimit?: number): number {
  return contextLimit && contextLimit > 0 ? Math.min(RECALL_CHARS, Math.floor(contextLimit * RECALL_CHARS_PER_CONTEXT_TOKEN)) : RECALL_CHARS
}

const encoded = (value: unknown): string => JSON.stringify(value).replaceAll('<', '\\u003c').replaceAll('>', '\\u003e')
const noteCost = (text: string): number => encoded(text).length + NOTE_OVERHEAD
/** What a note adds to its block, counting the group around it the first time that group is used. */
function groupCost(groups: ReadonlySet<string>, note: ProfileNote): number {
  return groups.has(`${note.category}:${note.scope}`) ? 0 : GROUP_OVERHEAD
}
const shapesReplies = (note: ProfileNote): boolean => note.category === 'communication' || note.category === 'preference' || note.category === 'workflow'
const projectThenNewest = (a: ProfileNote, b: ProfileNote): number =>
  Number(b.scope === 'project') - Number(a.scope === 'project') || b.updatedAt - a.updatedAt || (a.id < b.id ? -1 : a.id === b.id ? 0 : 1)

/** Send every note when the profile fits. Only a larger one is searched, because words shared with
 * the message are a poor test of what matters: "play some music" never mentions an artist.
 * Caller must pass approved notes from only global and the active project, after opt-in checks. */
export function recallProfile(text: string, notes: readonly ProfileNote[], budget = profileRecallBudget()): ProfileRecall {
  const safe = notes.filter(note => !profileTextProblem(note.text)).map(note => ({ note, text: comparableText(note.text), preferenceSlot: slot(note.text) }))
  const project = safe.filter(row => row.note.scope === 'project')
  const projectTexts = new Set(project.map(row => row.text)), projectSlots = new Set(project.map(row => row.preferenceSlot))
  const eligible = safe.filter(row => row.note.scope === 'project'
    || (!projectTexts.has(row.text) && (row.preferenceSlot === undefined || !projectSlots.has(row.preferenceSlot)))).map(row => row.note)
  const standingRow = (note: ProfileNote): RecalledNote => ({ note, reason: 'Sent with every message.' })
  const everything = eligible.map(standingRow)
  if (renderProfileNotes(everything).length <= budget) return { standing: everything, related: [] }

  const standing = new Set<ProfileNote>(), standingGroups = new Set<string>(), relatedGroups = new Set<string>()
  let used = 0
  for (const note of eligible.filter(n => n.text.length <= MAX_NOTE_CHARS)
    .sort((a, b) => Number(shapesReplies(b)) - Number(shapesReplies(a)) || projectThenNewest(a, b))) {
    const cost = noteCost(note.text) + groupCost(standingGroups, note)
    if (used + cost > budget * STANDING_SHARE) continue
    used += cost
    standing.add(note)
    standingGroups.add(`${note.category}:${note.scope}`)
  }

  const rest = eligible.filter(note => !standing.has(note)).map(note => ({ note, parts: passages(note.text) }))
  const scores = rankTexts(text.slice(0, MAX_QUERY), rest.flatMap(row => row.parts))
  let offset = 0
  const ranked = rest.map(row => {
    const own = scores.slice(offset, offset += row.parts.length)
    return { ...row, scores: own, score: Math.max(...own) }
  }).filter(row => row.score > 0).sort((a, b) => b.score - a.score || projectThenNewest(a.note, b.note))
  const floor = (ranked[0]?.score ?? 0) * RELATED_FLOOR
  const related: RecalledNote[] = []
  let room = budget - used
  for (const { note, parts, scores: own, score } of ranked) {
    if (score < floor || related.length === MAX_RELATED) break
    const group = groupCost(relatedGroups, note)
    const whole = note.text.length <= MAX_NOTE_CHARS && noteCost(note.text) + group <= room
    const max = Math.min(MAX_NOTE_CHARS, room - NOTE_OVERHEAD - group)
    if (!whole && max < MIN_EXCERPT_CHARS) continue
    const excerpt = whole ? undefined : excerptFor(parts, own, max)
    if (excerpt === '') continue
    const cost = noteCost(excerpt ?? note.text) + group
    // Quotes and brackets grow when encoded, so an excerpt can still be too long.
    if (cost > room) continue
    room -= cost
    relatedGroups.add(`${note.category}:${note.scope}`)
    related.push({ note, reason: 'Shares words with your message.', ...(excerpt === undefined ? {} : { excerpt }) })
  }
  return { standing: [...standing].map(standingRow), related }
}

/** Grouped JSON in a fixed order, so the same notes always give the same bytes. */
export function renderProfileNotes(rows: readonly RecalledNote[]): string {
  const ordered = [...rows].sort((a, b) => a.note.createdAt - b.note.createdAt || (a.note.id < b.note.id ? -1 : 1))
  const groups = PROFILE_CATEGORIES.flatMap(category => (['global', 'project'] as const).flatMap(scope => {
    const notes = ordered.filter(({ note }) => note.category === category && note.scope === scope)
      .map(({ note, excerpt }) => ({ text: excerpt ?? note.text, saved: new Date(note.updatedAt).toISOString().slice(0, 10) }))
    return notes.length ? [{ category, scope, notes }] : []
  }))
  return encoded(groups)
}
