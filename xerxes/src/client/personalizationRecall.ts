// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { PROFILE_RECALL_LIMIT, PROFILE_TEXT_LIMIT } from './personalization.js'
import type { ProfileCategory, ProfileDraft, ProfileMatch, ProfileNote, ProfileScope } from './personalization.js'
import { redactString } from '../security/redact.js'
import { assignsCredential, commandsAssistant } from './profileSecrets.js'

export const MAX_INPUT = 64_000
const MAX_QUERY = 4_000
// Automatic chat suggestions stay short. Only notes the owner writes or imports may be long.
const CHAT_NOTE_CHARS = 500
export const CHAT_DRAFTS = 4
// One file found by the Mac search. Pasted and chosen text goes through parseProfileText instead.
const FILE_DRAFTS = 1_000
// Note text only: about 1,500 tokens for an ordinary request and 6,000 for "what do you know about me?".
// Each note adds roughly 15 more tokens of JSON around it.
const RECALL = { results: 20, chars: 6_000 }
const RECALL_ALL = { results: PROFILE_RECALL_LIMIT, chars: 24_000 }
const MAX_NOTE_CHARS = 2_000
const MIN_EXCERPT_CHARS = 200
const PASSAGE_CHARS = 500
const MAX_WEAK_MATCHES = 5

const INVISIBLE = /[\p{Cf}\p{Cs}\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]/u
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
  if (INVISIBLE.test(normalized)) return 'Remove hidden or control characters from the note.'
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

// Only these single-valued preference slots may be automatically proposed as replacements.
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

const STOPWORDS = new Set(`about across after again also always and another are before both can could default do does don for from generally have help how into it its just like make many may me more my most must need never not now often one only our out over prefer preferred please really same shall should some style such take than that the their them then there these they thing this those through time too under use used usually very want was were what when where which who will with would write you your user statement role preference work project repository code set file tool`.split(' '))

function tokens(text: string): Set<string> {
  const words = searchable(text).toLowerCase().match(/[\p{L}\p{N}][\p{L}\p{N}_+-]{2,}/gu) ?? []
  return new Set(words.filter(word => !STOPWORDS.has(word)))
}

function directProfileQuestion(query: string): 'overview' | 'preferences' | 'profession' | undefined {
  const form = comparableText(query).replace(/\?$/, '').trimEnd()
  if (/^(?:what (?:do you|have you) (?:remember|know|remembered|learned|saved) about me|(?:please )?tell me (?:everything |what )?you (?:remember|know) about me|who am i|what is saved about me|what's in my personal memory)$/.test(form)) return 'overview'
  if (/^(?:what are my (?:saved )?preferences|what preferences do you remember about me)$/.test(form)) return 'preferences'
  if (/^(?:what do i do for (?:work|a living)|what is my (?:role|job|profession)|what's my (?:role|job|profession))$/.test(form)) return 'profession'
  return undefined
}

const WORK_ROLE = /^(?:(?:my\s+)?(?:role|profession|job)(?:\s*[:=]|\s+is\b)|(?:(?:the\s+)?user\s+|i\s+)?works? (?:as|in)\b)/i
function directReason(question: ReturnType<typeof directProfileQuestion>, note: ProfileNote): string | undefined {
  if (question === 'overview') return 'You asked what is saved about you.'
  if (question === 'preferences' && (note.category === 'communication' || note.category === 'workflow' || note.category === 'preference')) return 'You asked about your saved preferences.'
  if (question === 'profession' && note.category === 'background' && WORK_ROLE.test(searchable(note.text))) return 'You asked about your work.'
  return undefined
}

const TOPICS: readonly { readonly note: RegExp; readonly query: RegExp; readonly reason: string }[] = [
  { note: /\b(?:test runner|for (?:unit )?(?:tests|testing))\b/i, query: /\b(?:tests?|testing|test runner|test suite|specs)\b/i, reason: 'Matches the testing task.' },
  { note: /\b(?:package manager|for (?:dependency management|installing dependencies))\b/i, query: /\b(?:dependencies|dependency|lockfile|install packages|package manager)\b/i, reason: 'Matches the dependency task.' },
  { note: /\b(?:as (?:my|the) (?:default )?runtime|preferred runtime|for running scripts)\b/i, query: /\b(?:runtime|run(?:ning)? (?:this |the )?scripts?)\b/i, reason: 'Matches the runtime task.' },
  { note: /\b(?:verbosity|(?:short|terse|concise|brief|detailed|in-depth|thorough|long) (?:answers|responses|explanations|replies))\b/i, query: /\b(?:explain|summari[sz]e|overview|walk me through|draft (?:a |an )?(?:reply|email|response))\b/i, reason: 'Matches the requested explanation or summary.' },
  { note: /\b(?:response format|output format|preferred format|(?:answers|responses|output) (?:in|as) (?:json|yaml|markdown|plain text))\b/i, query: /\b(?:format|seriali[sz]e|structured output|machine-readable)\b/i, reason: 'Matches the requested output format.' },
  { note: RESPONSE_LANGUAGE, query: /\b(?:repl(?:y|ies)|respond|draft (?:a |an )?(?:message|email)|translate|translation)\b/i, reason: 'Matches the reply or translation task.' },
]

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

// Names such as "Krita" or "TPU" identify a topic on their own. A capital that only starts a sentence does not.
function names(text: string): Set<string> {
  const found = new Set<string>()
  let starts = true
  for (const word of text.split(/\s+/)) {
    const bare = /[\p{L}\p{N}][\p{L}\p{N}_+-]{2,}/u.exec(word)?.[0]
    if (bare && /\p{Lu}/u.test(bare) && (!starts || word.endsWith(':') || /\p{Lu}.*\p{Lu}/u.test(bare))) found.add(bare.toLowerCase())
    starts = /[.!?:]$/.test(word)
  }
  return found
}

/** Caller must pass approved notes from only global and the active project, after opt-in checks. */
export function selectProfileMatches(text: string, notes: readonly ProfileNote[]): ProfileMatch[] {
  const query = searchable(text.slice(0, MAX_QUERY))
  const question = text.length <= MAX_QUERY ? directProfileQuestion(query) : undefined
  const queryWords = tokens(query)
  const eligible = notes.filter(note => !profileTextProblem(note.text)).map(note => ({ note, preferenceSlot: slot(note.text) }))
  const projectSlots = new Set(eligible.flatMap(({ note, preferenceSlot }) => note.scope === 'project' ? preferenceSlot ?? [] : []))
  const candidates = eligible.map(({ note, preferenceSlot }) => {
    const parts = passages(note.text)
    return { note, preferenceSlot, parts, shared: question ? [] : parts.map(part => [...tokens(part)].filter(word => queryWords.has(word))) }
  })
  // How many notes mention each word of the request, to tell a specific term from a common one.
  const frequency = new Map<string, number>()
  for (const { shared } of candidates) for (const word of new Set(shared.flat())) frequency.set(word, (frequency.get(word) ?? 0) + 1)
  const rare = Math.max(2, eligible.length * 0.02)
  const scored = candidates.flatMap(({ note, preferenceSlot, parts, shared: words }) => {
    if (note.scope === 'global' && preferenceSlot !== undefined && projectSlots.has(preferenceSlot)) return []
    if (question) {
      const reason = directReason(question, note)
      return reason ? [{ note, preferenceSlot, parts, scores: parts.map(() => 0), score: 10, reason }] : []
    }
    const normalizedNote = searchable(note.text)
    const topic = TOPICS.find(item => item.note.test(normalizedNote) && item.query.test(query))
    const scores = words.map(list => list.length), shared = Math.max(...scores)
    const specific = () => words.flat().some(word => names(normalizedNote).has(word) || (word.length >= 8 && frequency.get(word)! <= rare))
    if (!topic && shared < 2 && !specific()) return []
    return [{ note, preferenceSlot, parts, scores, score: (topic ? 5 : 0) + Math.min(shared, 4), reason: topic?.reason ?? 'Shares specific terms with this request.' }]
  }).sort((a, b) => b.score - a.score || Number(b.note.scope === 'project') - Number(a.note.scope === 'project') || b.note.updatedAt - a.note.updatedAt || (a.note.id < b.note.id ? -1 : a.note.id === b.note.id ? 0 : 1))
  const limits = question ? RECALL_ALL : RECALL
  let total = 0, weak = 0
  const usedSlots = new Set<string>()
  const usedTexts = new Set<string>()
  const result: ProfileMatch[] = []
  for (const { note, reason, preferenceSlot, parts, scores, score } of scored) {
    const key = comparableText(note.text)
    if (usedTexts.has(key) || (preferenceSlot !== undefined && usedSlots.has(preferenceSlot))) continue
    if (score === 1 && weak === MAX_WEAK_MATCHES) break
    const room = Math.min(limits.chars - total, MAX_NOTE_CHARS)
    if (note.text.length > room && room < MIN_EXCERPT_CHARS) continue
    const excerpt = note.text.length > room ? excerptFor(parts, scores, room) : undefined
    if (excerpt === '') continue
    if (score === 1) weak++
    total += (excerpt ?? note.text).length
    usedTexts.add(key)
    if (preferenceSlot !== undefined) usedSlots.add(preferenceSlot)
    result.push({ id: note.id, reason, ...(excerpt === undefined ? {} : { excerpt }) })
    if (result.length === limits.results) break
  }
  return result
}
