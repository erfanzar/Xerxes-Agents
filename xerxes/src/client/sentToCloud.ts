// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * What a cloud model got from files the person keeps on this computer, word for word, as shown under the reply.
 * Read from the results that were really handed to it. Pure: no Node, Bun or DOM.
 */

export interface SentToCloud {
  /** The step it came from, or the name of a file the person let the cloud model read. */
  readonly title: string
  /** The exact text. Empty for a whole file. */
  readonly text: string
  readonly bytes: number
  /** How much of the same answer stayed here. */
  readonly kept: number
  readonly file: boolean
}

const MOST = 12, MOST_TEXT = 20_000

/** The line the runtime puts above a local agent's answer: how much of it went to the cloud model. */
export const SENT_NOTE = /^\[(?:Reply of local agent (\S+), which read private data: (?:the first )?(\d+)(?: of (\d+))? bytes go to the cloud model[^\]]*|Local agent (\S+) read private data and has sent all it may[^\]]*)\]\n?/
const NOTE_START = /\[(?:Reply of local agent \S+, which read|Local agent \S+ read) private data/g
const LENT = /^The person did not want to wait and lets you read ((?:"(?:[^"\\]|\\.)*"(?:, )?)+) yourself/

const READERS = new Set(['ReadFile', 'XlsxReader']), REFUSED = /^(?:Tool execution failed|Tool error|Permission|Denied|Data boundary|Not run|Cancelled|The person keeps)/i

const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)
const parsed = (text: string): unknown => { if (!/^\s*[[{]/.test(text)) return undefined; try { return JSON.parse(text) } catch { return undefined } }

interface Message { readonly role?: unknown; readonly content?: unknown; readonly tool_calls?: unknown; readonly tool_call_id?: unknown }

/** The names of the files that a call by the cloud model itself really opened. */
function opened(messages: readonly Message[]): Set<string> {
  const asked = new Map<string, string>(), names = new Set<string>()
  for (const m of messages) {
    if (Array.isArray(m.tool_calls)) for (const call of m.tool_calls) {
      const fn = isRecord(call) && isRecord(call.function) ? call.function : undefined
      if (fn === undefined || !READERS.has(String(fn.name))) continue
      const args = typeof fn.arguments === 'string' ? parsed(fn.arguments) : fn.arguments, path = isRecord(args) ? args.file_path ?? args.path : undefined
      if (typeof path === 'string') asked.set(String((call as Record<string, unknown>).id), path.split(/[\\/]/).pop()!)
    }
    const name = m.role === 'tool' ? asked.get(String(m.tool_call_id)) : undefined
    if (name !== undefined && !(typeof m.content === 'string' && REFUSED.test(m.content))) names.add(name)
  }
  return names
}

/** Everything the results of one reply carried from private files to the cloud model. */
export function sentToCloud(messages: readonly Message[]): SentToCloud[] {
  const answers = new Map<string, SentToCloud[]>(), files = new Map<string, SentToCloud>(), read = opened(messages)
  const add = (title: string, text: string): void => {
    const lent = LENT.exec(text)
    if (lent) for (const [name] of lent[1]!.matchAll(/"(?:[^"\\]|\\.)*"/g)) { const file = String(JSON.parse(name)).split('/').pop()!; if (read.has(file)) files.set(file, { title: file, text: '', bytes: 0, kept: 0, file: true }) }
    const starts = [...text.matchAll(NOTE_START)].map(m => m.index)
    starts.forEach((start, i) => {
      const part = text.slice(start, starts[i + 1]).trimEnd(), note = SENT_NOTE.exec(part)
      if (!note?.[1]) return
      const body = part.slice(note[0].length), bytes = Number(note[2]), kept = note[3] === undefined ? 0 : Number(note[3]) - bytes, known = answers.get(note[1]) ?? []
      // An agent is read more than once: its answer grows, and a shorter copy of it stands beside it.
      const same = known.findIndex(k => k.text.startsWith(body) || body.startsWith(k.text)), next = { title, text: body.slice(0, MOST_TEXT), bytes, kept, file: false }
      if (same < 0) known.push(next)
      else if (body.length >= known[same]!.text.length) known[same] = { ...next, title: title || known[same]!.title }
      answers.set(note[1], known)
    })
  }
  const walk = (value: unknown, title: string): void => {
    if (typeof value === 'string') { const inner = parsed(value); if (inner === undefined) add(title, value); else walk(inner, title) }
    else if (Array.isArray(value)) for (const item of value) walk(item, title)
    else if (isRecord(value)) { const own = typeof value.title === 'string' ? value.title : title; for (const [key, item] of Object.entries(value)) if (key !== 'last_input' && key !== 'title') walk(item, own) }
  }
  for (const m of messages) if (m.role === 'tool' || m.role === 'user') walk(m.content, '')
  return [...files.values(), ...[...answers.values()].flat()].slice(0, MOST)
}

export function readSentToCloud(value: unknown): SentToCloud[] {
  if (!Array.isArray(value)) return []
  return value.slice(0, MOST).flatMap((raw): SentToCloud[] => {
    if (!isRecord(raw) || typeof raw.title !== 'string' || typeof raw.text !== 'string') return []
    const size = (v: unknown): number => (typeof v === 'number' && Number.isFinite(v) && v >= 0 ? v : 0)
    return [{ title: raw.title.slice(0, 200), text: raw.text.slice(0, MOST_TEXT), bytes: size(raw.bytes), kept: size(raw.kept), file: raw.file === true }]
  })
}

const listed = (names: readonly string[]): string => (names.length > 2 ? `${names[0]} and ${names.length - 1} more files` : names.join(' and '))

/** One line for under the reply. */
export function sentSummary(sent: readonly SentToCloud[]): string {
  const files = sent.filter(s => s.file).map(s => s.title), answers = sent.filter(s => !s.file && s.text), characters = answers.reduce((n, s) => n + [...s.text].length, 0)
  const got = answers.length ? `${answers.length === 1 ? 'one short answer' : `${answers.length} short answers`}, ${characters.toLocaleString('en-US')} characters` : ''
  if (files.length) return `You let the cloud model read ${listed(files)}${got ? `. It also got ${got} from your private files` : ''}`
  return got ? `The cloud model got ${got}, from your private files` : 'Nothing from your private files went to the cloud model'
}
