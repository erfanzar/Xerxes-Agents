// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { open } from 'node:fs/promises'

const ZSTD_SKIPPABLE_MAGIC = 0x184d2a50
const ZSTD_FRAME_MAGIC = 0xfd2fb528
const MAX_SKIPPABLE_HEADER_BYTES = 256 * 1024
const DEDUP_REF_INPUTS = '_dedup_in'
const DEDUP_REF_RESULT = '_dedup_res'
const DEDUP_THINKING_FLAG = '_dedup_thinking'

export interface ZstdTranscriptHeader {
  readonly v: number
  readonly session_id: string
  readonly key: string
  readonly agent_id: string
  readonly cwd: string
  readonly workspace: string
  readonly updated_at: string
  readonly generation: number
  readonly event_log_offset: number
  readonly turn_count: number
  readonly message_count: number
  readonly context_controls?: unknown
  readonly metadata: Readonly<Record<string, unknown>>
  /** Byte length of each zstd frame that follows; absent in files written as one frame. */
  readonly frames?: readonly number[]
}

const isRecord = (v: unknown): v is Record<string, unknown> => v !== null && typeof v === 'object' && !Array.isArray(v)
const execCallId = (e: Record<string, unknown>): string =>
  typeof e.tool_call_id === 'string' ? e.tool_call_id : typeof e.toolCallId === 'string' ? e.toolCallId : ''

export function isZstdFramedBytes(bytes: Uint8Array): boolean {
  if (bytes.byteLength < 4) return false
  const magic = ((bytes[0]! | (bytes[1]! << 8) | (bytes[2]! << 16) | (bytes[3]! << 24)) >>> 0)
  return magic === ZSTD_FRAME_MAGIC || (magic >= 0x184d2a50 && magic <= 0x184d2a5f)
}

/** Longest stretch of serialization allowed between two turns of the event loop. */
const ENCODE_SLICE_MS = 5
/** Text per zstd frame. A chat is written and read one frame at a time, so this bounds the working memory. */
const FRAME_BYTES = 2 * 1024 * 1024
/**
 * A chat this long leaves more garbage per save or load than the chat itself, and the collector lets
 * several rounds pile up. A full pass costs a few milliseconds next to the hundreds spent here; the
 * asynchronous hint (`gc(false)`) made no measurable difference.
 */
const LARGE_TRANSCRIPT_BYTES = 32 * 1024 * 1024
const collectAfterLarge = (bytes: number): void => { if (bytes >= LARGE_TRANSCRIPT_BYTES) Bun.gc(true) }
const yieldToEventLoop = (): Promise<void> => new Promise(resume => { setImmediate(resume) })
const asBuffer = (bytes: Uint8Array): Buffer => Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength)

/**
 * The record as JSON with every message on a line of its own, in pieces that end between messages.
 * JSON escapes newlines inside strings, so a raw one only ever separates messages. Every piece is
 * a view of one reused buffer: finish with it before asking for the next.
 */
function* transcriptPieces(record: Record<string, unknown>): Generator<Buffer | undefined> {
  const deduplicated = deduplicateTranscriptRecord(record)
  const messages: readonly unknown[] | undefined = Array.isArray(deduplicated.messages) ? deduplicated.messages.slice() : undefined
  let buffer = Buffer.allocUnsafeSlow(64 * 1024), used = 0, first = true
  const write = (text: string): void => {
    // UTF-8 needs at most three bytes per UTF-16 unit.
    if (used + text.length * 3 > buffer.byteLength) {
      const needed = used + Buffer.byteLength(text, 'utf8')
      if (needed > buffer.byteLength) { const grown = Buffer.allocUnsafeSlow(Math.max(needed, buffer.byteLength * 2)); buffer.copy(grown, 0, 0, used); buffer = grown }
    }
    used += buffer.write(text, used, 'utf8')
  }
  write('{')
  for (const [key, value] of Object.entries(deduplicated)) {
    const rows = key === 'messages' ? messages : undefined, whole = rows ? '[' : JSON.stringify(value)
    if (whole === undefined) continue
    write(`${first ? '' : ','}${JSON.stringify(key)}:`); write(whole)
    first = false
    if (!rows) continue
    for (let i = 0; i < rows.length; i += 1) {
      write('\n'); write(JSON.stringify(rows[i]) ?? 'null')
      if (i + 1 < rows.length) write(',')
      if (used >= FRAME_BYTES) { yield buffer.subarray(0, used); used = 0 } else yield undefined
    }
    write('\n]')
  }
  write('}')
  yield buffer.subarray(0, used)
}

/**
 * Same bytes as `encodeZstdTranscript`, without holding the event loop: a long
 * chat takes hundreds of milliseconds to serialize and compress, and terminal
 * echo waits for the same thread. Messages are serialized in short slices from
 * a snapshot of the list, and compression runs on Bun's thread pool.
 */
export async function encodeZstdTranscriptInSlices(record: Record<string, unknown>, header: ZstdTranscriptHeader, level = 3): Promise<Uint8Array> {
  const frames: Uint8Array[] = []
  let until = performance.now() + ENCODE_SLICE_MS, bytes = 0
  for (const piece of transcriptPieces(record)) {
    if (piece !== undefined) { bytes += piece.byteLength; frames.push(await Bun.zstdCompress(piece, { level })) }
    else if (performance.now() < until) continue
    else await yieldToEventLoop()
    until = performance.now() + ENCODE_SLICE_MS
  }
  collectAfterLarge(bytes)
  return frameTranscript(header, frames)
}

export function encodeZstdTranscript(record: Record<string, unknown>, header: ZstdTranscriptHeader, level = 3): Uint8Array {
  const frames: Uint8Array[] = []
  for (const piece of transcriptPieces(record)) if (piece !== undefined) frames.push(Bun.zstdCompressSync(piece, { level }))
  return frameTranscript(header, frames)
}

function frameTranscript(header: ZstdTranscriptHeader, frames: readonly Uint8Array[]): Uint8Array {
  const headerBytes = Buffer.from(JSON.stringify({ ...header, frames: frames.map(f => f.byteLength) }), 'utf8'), prefix = Buffer.allocUnsafe(8)
  prefix.writeUInt32LE(ZSTD_SKIPPABLE_MAGIC, 0)
  prefix.writeUInt32LE(headerBytes.byteLength, 4)
  return Buffer.concat([prefix, headerBytes, ...frames])
}

export function decodeMaybeZstdUtf8(bytes: Uint8Array): string {
  return isZstdFramedBytes(bytes)
    ? asBuffer(Bun.zstdDecompressSync(bytes)).toString('utf8')
    : asBuffer(bytes).toString('utf8')
}

const QUOTE = 0x22, COMMA = 0x2c, COLON = 0x3a, BACKSLASH = 0x5c, NEWLINE = 0x0a

/** Index of the quote that closes the JSON string opened at `open`. */
function stringEnd(json: Buffer, open: number): number {
  for (let at = json.indexOf(QUOTE, open + 1); at >= 0; at = json.indexOf(QUOTE, at + 1)) {
    let slashes = 0
    while (json[at - 1 - slashes] === BACKSLASH) slashes += 1
    if (slashes % 2 === 0) return at
  }
  throw new SyntaxError('Unterminated string in transcript JSON')
}

const isSpace = (byte: number | undefined): boolean => byte === 0x20 || byte === NEWLINE || byte === 0x0d || byte === 0x09
const opens = (byte: number): boolean => byte === 0x7b || byte === 0x5b
const closes = (byte: number): boolean => byte === 0x7d || byte === 0x5d

/** Where the elements of the record's own `messages` array start, just past its bracket. */
function messagesStart(json: Buffer): number | undefined {
  for (let at = 0, depth = 0; at < json.byteLength; at += 1) {
    const byte = json[at]!
    if (byte === QUOTE) {
      const end = stringEnd(json, at), isKey = depth === 1 && json.toString('latin1', at + 1, end) === 'messages'
      at = end
      if (!isKey) continue
      let next = end + 1
      while (isSpace(json[next])) next += 1
      if (json[next] !== COLON) continue
      next += 1
      while (isSpace(json[next])) next += 1
      return json[next] === 0x5b ? next + 1 : undefined
    }
    if (opens(byte)) depth += 1
    else if (closes(byte)) depth -= 1
  }
  return undefined
}

/**
 * JSON.parse for `{ …, "messages": [ … ], … }` that decodes one message at a time.
 * A single string for the whole chat doubles in size as soon as one character
 * needs 16 bits, and so does every string parsed out of it.
 */
export function parseTranscriptJson(json: Buffer): unknown {
  const start = messagesStart(json)
  if (start === undefined) return JSON.parse(json.toString('utf8'))
  const messages: unknown[] = []
  let from = start, end = -1
  for (let at = start, depth = 0; at < json.byteLength; at += 1) {
    const byte = json[at]!
    if (byte === QUOTE) at = stringEnd(json, at)
    else if (opens(byte)) depth += 1
    else if (depth > 0) { if (closes(byte)) depth -= 1 }
    else if (byte === COMMA) { messages.push(JSON.parse(json.toString('utf8', from, at))); from = at + 1 }
    else if (closes(byte)) { end = at; break }
  }
  if (end < 0) throw new SyntaxError('Unterminated messages in transcript JSON')
  const last = json.toString('utf8', from, end)
  if (messages.length > 0 || last.trim()) messages.push(JSON.parse(last))
  return withMessages(JSON.parse(json.toString('utf8', 0, start) + json.toString('utf8', end)), messages)
}

function withMessages(record: unknown, messages: unknown[]): unknown {
  // A later duplicate key wins in JSON.parse; keep that result.
  if (isRecord(record) && Array.isArray(record.messages) && record.messages.length === 0) record.messages = messages
  return record
}

/** The frames listed by the header, or undefined for a file written as one frame. */
function transcriptFrames(bytes: Uint8Array): readonly Uint8Array[] | undefined {
  const file = asBuffer(bytes)
  if (file.byteLength < 8 || file.readUInt32LE(0) !== ZSTD_SKIPPABLE_MAGIC) return undefined
  let at = 8 + file.readUInt32LE(4), header: unknown
  try { header = JSON.parse(file.toString('utf8', 8, at)) } catch { return undefined }
  if (!isRecord(header) || !Array.isArray(header.frames) || header.frames.length === 0) return undefined
  const frames: Uint8Array[] = []
  for (const size of header.frames as unknown[]) {
    if (typeof size !== 'number' || !Number.isSafeInteger(size) || size <= 0 || at + size > file.byteLength) return undefined
    frames.push(file.subarray(at, at + size)); at += size
  }
  return at === file.byteLength ? frames : undefined
}

/** Collects a framed record line by line: everything before the messages, the messages, everything after. */
class TranscriptLines {
  private readonly messages: unknown[] = []
  private readonly outer: string[] = []
  add(text: Buffer): void {
    for (let from = 0; from < text.byteLength;) {
      const nl = text.indexOf(NEWLINE, from), end = nl < 0 ? text.byteLength : nl
      const isMessage = this.outer.length === 1 && text[from] !== 0x5d
      if (end > from) {
        if (isMessage) this.messages.push(JSON.parse(text.toString('utf8', from, text[end - 1] === COMMA ? end - 1 : end)))
        else this.outer.push(text.toString('utf8', from, end))
      }
      from = end + 1
    }
  }
  record(): unknown { return withMessages(JSON.parse(this.outer.join('')), this.messages) }
}

/** `decodeTranscriptBuffer` with decompression off the main thread. */
export async function decodeTranscriptBufferAsync(bytes: Uint8Array): Promise<unknown> {
  if (!isZstdFramedBytes(bytes)) return decodeTranscriptBuffer(bytes)
  const frames = transcriptFrames(bytes)
  if (!frames) return rehydrateTranscriptRecord(parseTranscriptJson(asBuffer(await Bun.zstdDecompress(bytes))))
  const lines = new TranscriptLines()
  let size = 0
  for (const frame of frames) { const text = asBuffer(await Bun.zstdDecompress(frame)); size += text.byteLength; lines.add(text) }
  const record = rehydrateTranscriptRecord(lines.record())
  collectAfterLarge(size)
  return record
}

export function decodeTranscriptBuffer(bytes: Uint8Array): unknown {
  if (!isZstdFramedBytes(bytes)) return rehydrateTranscriptRecord(parseTranscriptJson(asBuffer(bytes)))
  const frames = transcriptFrames(bytes)
  if (!frames) return rehydrateTranscriptRecord(parseTranscriptJson(asBuffer(Bun.zstdDecompressSync(bytes))))
  const lines = new TranscriptLines()
  for (const frame of frames) lines.add(asBuffer(Bun.zstdDecompressSync(frame)))
  return rehydrateTranscriptRecord(lines.record())
}

export async function readZstdSkippableHeader(path: string): Promise<ZstdTranscriptHeader | undefined> {
  let handle: Awaited<ReturnType<typeof open>> | undefined
  try {
    handle = await open(path, 'r')
    const prefix = Buffer.allocUnsafe(8)
    if ((await handle.read(prefix, 0, 8, 0)).bytesRead < 8 || prefix.readUInt32LE(0) !== ZSTD_SKIPPABLE_MAGIC) return undefined
    const headerLen = prefix.readUInt32LE(4)
    if (headerLen === 0 || headerLen > MAX_SKIPPABLE_HEADER_BYTES) return undefined
    const buf = Buffer.allocUnsafe(headerLen)
    let total = 0
    while (total < headerLen) {
      const { bytesRead } = await handle.read(buf, total, headerLen - total, 8 + total)
      if (bytesRead === 0) break
      total += bytesRead
    }
    if (total !== headerLen) return undefined
    const parsed: unknown = JSON.parse(buf.toString('utf8'))
    return isRecord(parsed) ? parsed as unknown as ZstdTranscriptHeader : undefined
  } catch {
    return undefined
  } finally {
    await handle?.close()
  }
}

function toolMessagesIndex(messages: readonly unknown[]) {
  const argsByCallId = new Map<string, string>(), resultByCallId = new Map<string, string>(), assistantThinking: string[] = []
  for (const item of messages) {
    if (!isRecord(item)) continue
    if (item.role === 'assistant') {
      if (typeof item.thinking === 'string' && item.thinking.length > 0) assistantThinking.push(item.thinking)
      if (Array.isArray(item.tool_calls)) {
        for (const call of item.tool_calls) {
          if (!isRecord(call) || typeof call.id !== 'string' || !call.id) continue
          const fn = isRecord(call.function) ? call.function : undefined
          if (typeof fn?.arguments === 'string') argsByCallId.set(call.id, fn.arguments)
        }
      }
    } else if (item.role === 'tool' && typeof item.tool_call_id === 'string' && item.tool_call_id && typeof item.content === 'string') {
      resultByCallId.set(item.tool_call_id, item.content)
    }
  }
  return { argsByCallId, resultByCallId, assistantThinking }
}

export function deduplicateTranscriptRecord(record: Record<string, unknown>): Record<string, unknown> {
  const messages = Array.isArray(record.messages) ? record.messages : []
  if (messages.length === 0) return record
  const { argsByCallId, resultByCallId, assistantThinking } = toolMessagesIndex(messages)
  let changed = false, nextExecs = record.tool_executions, nextThinking = record.thinking_content, dedupedThinking = false
  if (Array.isArray(record.tool_executions) && record.tool_executions.length > 0) {
    const mapped = record.tool_executions.map(entry => {
      if (!isRecord(entry)) return entry
      const id = execCallId(entry)
      if (!id) return entry
      let cloned: Record<string, unknown> | undefined
      if (typeof entry.result === 'string' && resultByCallId.get(id) === entry.result) {
        cloned ??= { ...entry }; delete cloned.result; cloned[DEDUP_REF_RESULT] = 1; changed = true
      }
      const msgArgs = argsByCallId.get(id)
      if (msgArgs !== undefined && entry.inputs !== undefined && (typeof entry.inputs === 'string' ? entry.inputs : JSON.stringify(entry.inputs)) === msgArgs) {
        cloned ??= { ...entry }; delete cloned.inputs; cloned[DEDUP_REF_INPUTS] = 1; changed = true
      }
      return cloned ?? entry
    })
    if (changed) nextExecs = mapped
  }
  if (Array.isArray(record.thinking_content) && record.thinking_content.length > 0 && assistantThinking.length > 0) {
    const tail = assistantThinking.slice(-32)
    if (tail.length === record.thinking_content.length && tail.every((t, i) => (record.thinking_content as unknown[])[i] === t)) {
      nextThinking = []; dedupedThinking = true; changed = true
    }
  }
  return changed
    ? { ...record, tool_executions: nextExecs, thinking_content: nextThinking, ...(dedupedThinking ? { [DEDUP_THINKING_FLAG]: 1 } : {}) }
    : record
}

export function rehydrateTranscriptRecord(raw: unknown): unknown {
  if (!isRecord(raw)) return raw
  const hasThinking = raw[DEDUP_THINKING_FLAG] === 1
  const execs = Array.isArray(raw.tool_executions) ? raw.tool_executions : []
  const hasExec = execs.some(e => isRecord(e) && (e[DEDUP_REF_INPUTS] === 1 || e[DEDUP_REF_RESULT] === 1))
  if (!hasThinking && !hasExec) return raw
  const { argsByCallId, resultByCallId, assistantThinking } = toolMessagesIndex(Array.isArray(raw.messages) ? raw.messages : [])
  const out: Record<string, unknown> = { ...raw }
  delete out[DEDUP_THINKING_FLAG]
  if (hasThinking) out.thinking_content = assistantThinking.slice(-32)
  if (hasExec) {
    out.tool_executions = execs.map(entry => {
      if (!isRecord(entry) || (entry[DEDUP_REF_INPUTS] !== 1 && entry[DEDUP_REF_RESULT] !== 1)) return entry
      const id = execCallId(entry), restored: Record<string, unknown> = { ...entry }
      if (restored[DEDUP_REF_RESULT] === 1) {
        delete restored[DEDUP_REF_RESULT]
        const r = id ? resultByCallId.get(id) : undefined
        if (r !== undefined) restored.result = r
      }
      if (restored[DEDUP_REF_INPUTS] === 1) {
        delete restored[DEDUP_REF_INPUTS]
        const a = id ? argsByCallId.get(id) : undefined
        if (a !== undefined) { try { restored.inputs = JSON.parse(a) as unknown } catch { restored.inputs = a } }
      }
      return restored
    })
  }
  return out
}
