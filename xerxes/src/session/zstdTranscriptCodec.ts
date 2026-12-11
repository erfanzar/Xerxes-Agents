// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Fast Zstd-3 framed transcript codec with an RFC 8878 skippable header frame
 * plus lossless in-transcript deduplication.
 *
 * Wire layout of `<sessionId>.json.zst`:
 *   [4B: 0x184D2A50 LE (RFC 8878 Skippable Frame Magic)]
 *   [4B: uint32 LE headerByteLength]
 *   [headerByteLength B: Compact UTF-8 JSON header (~400-800 B)]
 *   [Remainder: Standard Zstd level-3 frame of compact deduped transcript JSON]
 *
 * Because RFC 8878 defines 0x184D2A50..0x184D2A5F as skippable frames:
 *   1. Listing & CAS generation checks read ONLY the first 8 + headerByteLength
 *      bytes with ZERO decompression.
 *   2. Full loads pass the entire buffer straight into `Bun.zstdDecompressSync`
 *      (and standard `zstd -d` CLI also decodes it transparently).
 */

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
}

/** True when bytes start with a standard Zstd frame or RFC 8878 skippable frame. */
export function isZstdFramedBytes(bytes: Uint8Array): boolean {
  if (bytes.byteLength < 4) return false
  const magic = (
    (bytes[0]! | (bytes[1]! << 8) | (bytes[2]! << 16) | (bytes[3]! << 24)) >>> 0
  )
  return magic === ZSTD_FRAME_MAGIC || (magic >= 0x184d2a50 && magic <= 0x184d2a5f)
}

/** Encode a transcript record into RFC 8878 skippable header + Zstd-3 payload. */
export function encodeZstdTranscript(
  record: Record<string, unknown>,
  header: ZstdTranscriptHeader,
  level = 3,
): Uint8Array {
  const deduped = deduplicateTranscriptRecord(record)
  const headerBytes = Buffer.from(JSON.stringify(header), 'utf8')
  const bodyJson = Buffer.from(JSON.stringify(deduped), 'utf8')
  const compressed = Bun.zstdCompressSync(bodyJson, { level })

  const out = Buffer.allocUnsafe(8 + headerBytes.byteLength + compressed.byteLength)
  out.writeUInt32LE(ZSTD_SKIPPABLE_MAGIC, 0)
  out.writeUInt32LE(headerBytes.byteLength, 4)
  headerBytes.copy(out, 8)
  Buffer.from(compressed.buffer, compressed.byteOffset, compressed.byteLength).copy(
    out,
    8 + headerBytes.byteLength,
  )
  return out
}

/** Decode either a Zstd-framed buffer (with or without skippable header) or plain UTF-8 JSON. */
export function decodeTranscriptBuffer(bytes: Uint8Array): unknown {
  const text = isZstdFramedBytes(bytes)
    ? Buffer.from(Bun.zstdDecompressSync(bytes)).toString('utf8')
    : Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength).toString('utf8')
  const parsed: unknown = JSON.parse(text)
  return rehydrateTranscriptRecord(parsed)
}

/** Decode a buffer that may be Zstd-compressed text or plain UTF-8 text. */
export function decodeMaybeZstdUtf8(bytes: Uint8Array): string {
  if (isZstdFramedBytes(bytes)) {
    return Buffer.from(Bun.zstdDecompressSync(bytes)).toString('utf8')
  }
  return Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength).toString('utf8')
}

/**
 * Read only the uncompressed RFC 8878 skippable header from a `.json.zst` file
 * in a single bounded read — zero decompression, zero message parsing.
 */
export async function readZstdSkippableHeader(
  path: string,
): Promise<ZstdTranscriptHeader | undefined> {
  let handle: Awaited<ReturnType<typeof open>> | undefined
  try {
    handle = await open(path, 'r')
    const prefix = Buffer.allocUnsafe(8)
    const firstRead = await handle.read(prefix, 0, 8, 0)
    if (firstRead.bytesRead < 8) return undefined
    const magic = prefix.readUInt32LE(0)
    if (magic !== ZSTD_SKIPPABLE_MAGIC) return undefined
    const headerLen = prefix.readUInt32LE(4)
    if (headerLen === 0 || headerLen > MAX_SKIPPABLE_HEADER_BYTES) return undefined
    const headerBuf = Buffer.allocUnsafe(headerLen)
    let totalRead = 0
    while (totalRead < headerLen) {
      const { bytesRead } = await handle.read(headerBuf, totalRead, headerLen - totalRead, 8 + totalRead)
      if (bytesRead === 0) break
      totalRead += bytesRead
    }
    if (totalRead !== headerLen) return undefined
    const parsed: unknown = JSON.parse(headerBuf.toString('utf8'))
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return undefined
    return parsed as ZstdTranscriptHeader
  } catch {
    return undefined
  } finally {
    await handle?.close()
  }
}

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
}

function toolMessagesIndex(messages: readonly unknown[]): {
  readonly argsByCallId: Map<string, string>
  readonly resultByCallId: Map<string, string>
  readonly assistantThinking: string[]
} {
  const argsByCallId = new Map<string, string>()
  const resultByCallId = new Map<string, string>()
  const assistantThinking: string[] = []

  for (const item of messages) {
    if (!isPlainRecord(item)) continue
    const role = item.role
    if (role === 'assistant') {
      if (typeof item.thinking === 'string' && item.thinking.length > 0) {
        assistantThinking.push(item.thinking)
      }
      const toolCalls = item.tool_calls
      if (Array.isArray(toolCalls)) {
        for (const call of toolCalls) {
          if (!isPlainRecord(call)) continue
          const id = typeof call.id === 'string' ? call.id : ''
          const fn = isPlainRecord(call.function) ? call.function : undefined
          if (id && typeof fn?.arguments === 'string') {
            argsByCallId.set(id, fn.arguments)
          }
        }
      }
    } else if (role === 'tool') {
      const id = typeof item.tool_call_id === 'string' ? item.tool_call_id : ''
      if (id && typeof item.content === 'string') {
        resultByCallId.set(id, item.content)
      }
    }
  }
  return { argsByCallId, resultByCallId, assistantThinking }
}

/**
 * Losslessly omit duplicated `tool_executions` inputs/results and `thinking_content`
 * that are already stored verbatim inside `messages`. Reconstructed identically by
 * `rehydrateTranscriptRecord()`.
 */
export function deduplicateTranscriptRecord(record: Record<string, unknown>): Record<string, unknown> {
  const messages = Array.isArray(record.messages) ? record.messages : []
  if (messages.length === 0) return record

  const { argsByCallId, resultByCallId, assistantThinking } = toolMessagesIndex(messages)
  let changed = false
  let nextToolExecutions = record.tool_executions

  if (Array.isArray(record.tool_executions) && record.tool_executions.length > 0) {
    const mapped = record.tool_executions.map(entry => {
      if (!isPlainRecord(entry)) return entry
      const callId = typeof entry.tool_call_id === 'string'
        ? entry.tool_call_id
        : typeof entry.toolCallId === 'string'
          ? entry.toolCallId
          : ''
      if (!callId) return entry
      let cloned: Record<string, unknown> | undefined
      const msgResult = resultByCallId.get(callId)
      if (msgResult !== undefined && typeof entry.result === 'string' && entry.result === msgResult) {
        cloned ??= { ...entry }
        delete cloned.result
        cloned[DEDUP_REF_RESULT] = 1
        changed = true
      }
      const msgArgs = argsByCallId.get(callId)
      if (msgArgs !== undefined && entry.inputs !== undefined) {
        const serializedInputs = typeof entry.inputs === 'string' ? entry.inputs : JSON.stringify(entry.inputs)
        if (serializedInputs === msgArgs) {
          cloned ??= { ...entry }
          delete cloned.inputs
          cloned[DEDUP_REF_INPUTS] = 1
          changed = true
        }
      }
      return cloned ?? entry
    })
    if (changed) nextToolExecutions = mapped
  }

  let nextThinking = record.thinking_content
  let dedupedThinking = false
  if (Array.isArray(record.thinking_content) && record.thinking_content.length > 0 && assistantThinking.length > 0) {
    const expectedTail = assistantThinking.slice(-32)
    if (
      expectedTail.length === record.thinking_content.length
      && expectedTail.every((text, index) => record.thinking_content && (record.thinking_content as unknown[])[index] === text)
    ) {
      nextThinking = []
      dedupedThinking = true
      changed = true
    }
  }

  if (!changed) return record
  return {
    ...record,
    tool_executions: nextToolExecutions,
    thinking_content: nextThinking,
    ...(dedupedThinking ? { [DEDUP_THINKING_FLAG]: 1 } : {}),
  }
}

/** Reconstruct any deduplicated `tool_executions` and `thinking_content` fields transparently. */
export function rehydrateTranscriptRecord(raw: unknown): unknown {
  if (!isPlainRecord(raw)) return raw
  const messages = Array.isArray(raw.messages) ? raw.messages : []
  const hasDedupThinking = raw[DEDUP_THINKING_FLAG] === 1
  const toolExecs = Array.isArray(raw.tool_executions) ? raw.tool_executions : []
  const hasDedupExec = toolExecs.some(
    entry => isPlainRecord(entry) && (entry[DEDUP_REF_INPUTS] === 1 || entry[DEDUP_REF_RESULT] === 1),
  )
  if (!hasDedupThinking && !hasDedupExec) return raw

  const { argsByCallId, resultByCallId, assistantThinking } = toolMessagesIndex(messages)
  const out: Record<string, unknown> = { ...raw }
  delete out[DEDUP_THINKING_FLAG]

  if (hasDedupThinking) {
    out.thinking_content = assistantThinking.slice(-32)
  }
  if (hasDedupExec) {
    out.tool_executions = toolExecs.map(entry => {
      if (!isPlainRecord(entry)) return entry
      if (entry[DEDUP_REF_INPUTS] !== 1 && entry[DEDUP_REF_RESULT] !== 1) return entry
      const callId = typeof entry.tool_call_id === 'string'
        ? entry.tool_call_id
        : typeof entry.toolCallId === 'string'
          ? entry.toolCallId
          : ''
      const restored: Record<string, unknown> = { ...entry }
      if (restored[DEDUP_REF_RESULT] === 1) {
        delete restored[DEDUP_REF_RESULT]
        const msgResult = callId ? resultByCallId.get(callId) : undefined
        if (msgResult !== undefined) restored.result = msgResult
      }
      if (restored[DEDUP_REF_INPUTS] === 1) {
        delete restored[DEDUP_REF_INPUTS]
        const msgArgs = callId ? argsByCallId.get(callId) : undefined
        if (msgArgs !== undefined) {
          try {
            restored.inputs = JSON.parse(msgArgs) as unknown
          } catch {
            restored.inputs = msgArgs
          }
        }
      }
      return restored
    })
  }
  return out
}
