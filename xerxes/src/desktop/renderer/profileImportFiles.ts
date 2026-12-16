// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { PROFILE_CATEGORIES, PROFILE_NOTES_LIMIT, type ProfileDraft } from '../../client/personalization.js'
import { MAX_INPUT } from '../../client/personalizationRecall.js'
import { conversationParts, JSON_BYTES, MAX_PARTS, ProfileImportError, yieldImport } from './profileImportZip.js'

export interface ImportThread { title: string; turns: string[] }
export interface ImportInput {
  threads: ImportThread[]
  drafts: ProfileDraft[]
  skipped: number
  summary?: string
}

const decoder = new TextDecoder('utf-8', { fatal: true })
const object = (value: unknown): value is Record<string, unknown> => !!value && typeof value === 'object' && !Array.isArray(value)
function invalid(): never {
  throw new ProfileImportError('Expected ChatGPT conversations or a Xerxes profile export. Check the format and try again.')
}
function tooLarge(): never {
  throw new ProfileImportError('Too many or overly complex chats. Import smaller batches or paste a short summary instead.')
}

// Split large arrays at top-level object boundaries, not on braces inside
// strings. Bound structure *before* JSON.parse, and yield between scans.
async function parseJSON(bytes: Uint8Array, signal: AbortSignal, visit: (record: Record<string, unknown>) => void) {
  let array = false, started = false, done = false, comma = false, allowEnd = false
  let depth = 0, quoted = false, escape = false, start = 0, structure = 0, next = performance.now() + 10
  const bom = bytes[0] === 239 && bytes[1] === 187 && bytes[2] === 191 ? 3 : 0
  for (let i = bom; i < bytes.length; i++) {
    if ((i & 65535) === 0 && performance.now() >= next) {
      await yieldImport(signal)
      next = performance.now() + 10
    }
    const c = bytes[i]
    if (!depth) {
      if (c === 32 || c === 10 || c === 13 || c === 9) continue
      if (done) invalid()
      if (!started && c === 91) { array = started = allowEnd = true; continue }
      if (array && allowEnd && c === 93) { done = true; continue }
      if (comma) {
        if (c !== 44) invalid()
        comma = allowEnd = false
        continue
      }
      if (c !== 123) invalid()
      started = true
      start = i
      structure = 0
    }
    // Keep above PROFILE_BYTES_LIMIT, so any profile Xerxes exports can be imported again.
    if (i - start >= 16 * 1024 * 1024) tooLarge()
    if (quoted) {
      if (escape) escape = false
      else if (c === 92) escape = true
      else if (c === 34) quoted = false
      continue
    }
    if (c === 34) quoted = true
    if ((c === 44 || c === 123 || c === 91) && ++structure > 120_000) tooLarge()
    if ((c === 123 || c === 91) && ++depth > 64) tooLarge()
    if ((c === 125 || c === 93) && --depth === 0) {
      const record: unknown = JSON.parse(decoder.decode(bytes.subarray(start, i + 1)))
      if (!object(record)) invalid()
      visit(record)
      done = !array
      comma = allowEnd = array
      if (performance.now() >= next) {
        await yieldImport(signal)
        next = performance.now() + 10
      }
    }
  }
  if (!done) invalid()
}

// Follow the displayed branch when available, excluding discarded edits and
// regenerated branches. Do not treat system, assistant, tool or context data as user text.
function messages(record: Record<string, unknown>): unknown[] {
  const map = record.mapping
  if (!object(map)) return Array.isArray(record.messages) ? record.messages : invalid()
  if (record.current_node == null) return Object.values(map).map(node => object(node) ? node.message : null)
  const seen = new Set<string>(), result: unknown[] = []
  let id: unknown = record.current_node
  while (id != null) {
    if (typeof id !== 'string' || seen.has(id) || !Object.hasOwn(map, id)) invalid()
    const node: unknown = map[id]
    if (!object(node)) invalid()
    seen.add(id)
    result.push(node.message)
    id = node.parent
  }
  return result.reverse()
}

function userTurn(msg: unknown) {
  if (!object(msg)) return ''
  if ('author' in msg && (!object(msg.author) || msg.author.role !== 'user')) return ''
  if ((!('author' in msg) || 'role' in msg) && msg.role !== 'user') return ''
  if (object(msg.metadata) && msg.metadata.is_visually_hidden_from_conversation) return ''
  const content = msg.content
  if (typeof content === 'string') return content.trim()
  if (!object(content) || !Array.isArray(content.parts)) return ''
  if (content.content_type != null && content.content_type !== 'text' && content.content_type !== 'multimodal_text') return ''
  return content.parts.filter(part => typeof part === 'string').join('\n').trim()
}

export async function readImportFiles(files: readonly File[], signal: AbortSignal): Promise<ImportInput> {
  const input: ImportInput = { threads: [], drafts: [], skipped: 0 }
  let turns = 0, chars = 0, records = 0, profile = false
  const visit = (record: Record<string, unknown>) => {
    if (++records > 50_000) tooLarge()
    if (profile) invalid()
    if (record.format === 'xerxes-profile-v1') {
      if (records !== 1 || files.length !== 1 || !Array.isArray(record.notes)) invalid()
      if (record.notes.length > PROFILE_NOTES_LIMIT) tooLarge()
      profile = true
      for (const note of record.notes) {
        if (!object(note) || typeof note.text !== 'string' || (note.scope !== 'global' && note.scope !== 'project')) invalid()
        const category = PROFILE_CATEGORIES.find(c => c === note.category)
        if (!category) invalid()
        input.drafts.push({ text: note.text, scope: note.scope, category })
      }
      return
    }
    const thread: ImportThread = {
      title: typeof record.title === 'string' ? record.title.slice(0, 100).replace(/[\p{Cc}\p{Cf}]/gu, '').trim() : '',
      turns: [],
    }
    for (const msg of messages(record)) {
      const text = userTurn(msg)
      if (!text || text.length > MAX_INPUT) { input.skipped++; continue }
      chars += text.length
      if (++turns > 500_000 || chars > JSON_BYTES) tooLarge()
      thread.turns.push(text)
    }
    if (thread.turns.length) input.threads.push(thread)
  }
  await yieldImport(signal)
  const file = files[0]
  if (!file || files.length > MAX_PARTS) throw new ProfileImportError('Choose up to 64 JSON files, one ZIP or one text file.')
  if (files.length === 1 && /\.(txt|md)$/i.test(file.name)) {
    if (file.size > 8 * 1024 * 1024) throw new ProfileImportError('This text file is over the 8 MiB safety limit. Split it into smaller files.')
    input.summary = decoder.decode(await file.arrayBuffer())
  } else if (files.length === 1 && /\.zip$/i.test(file.name)) {
    for await (const part of conversationParts(file, signal)) await parseJSON(part, signal, visit)
  } else {
    if (files.some(f => !/\.json$/i.test(f.name)) || files.reduce((total, f) => total + f.size, 0) > JSON_BYTES) {
      throw new ProfileImportError('Choose JSON files totaling up to 64 MiB, one ZIP or one .txt / .md file.')
    }
    for (const item of files) {
      // Only a bounded slice can remain in flight when the user cancels.
      const bytes = new Uint8Array(item.size)
      const chunk = 1024 * 1024
      for (let offset = 0; offset < item.size; offset += chunk) {
        signal.throwIfAborted()
        bytes.set(new Uint8Array(await item.slice(offset, offset + chunk).arrayBuffer()), offset)
        signal.throwIfAborted()
      }
      await parseJSON(bytes, signal, visit)
    }
  }
  signal.throwIfAborted()
  return input
}
