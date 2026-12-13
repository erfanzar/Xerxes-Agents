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
}

const isRecord = (v: unknown): v is Record<string, unknown> => v !== null && typeof v === 'object' && !Array.isArray(v)
const execCallId = (e: Record<string, unknown>): string =>
  typeof e.tool_call_id === 'string' ? e.tool_call_id : typeof e.toolCallId === 'string' ? e.toolCallId : ''

export function isZstdFramedBytes(bytes: Uint8Array): boolean {
  if (bytes.byteLength < 4) return false
  const magic = ((bytes[0]! | (bytes[1]! << 8) | (bytes[2]! << 16) | (bytes[3]! << 24)) >>> 0)
  return magic === ZSTD_FRAME_MAGIC || (magic >= 0x184d2a50 && magic <= 0x184d2a5f)
}

export function encodeZstdTranscript(record: Record<string, unknown>, header: ZstdTranscriptHeader, level = 3): Uint8Array {
  const headerBytes = Buffer.from(JSON.stringify(header), 'utf8')
  const compressed = Bun.zstdCompressSync(Buffer.from(JSON.stringify(deduplicateTranscriptRecord(record)), 'utf8'), { level })
  const out = Buffer.allocUnsafe(8 + headerBytes.byteLength + compressed.byteLength)
  out.writeUInt32LE(ZSTD_SKIPPABLE_MAGIC, 0)
  out.writeUInt32LE(headerBytes.byteLength, 4)
  headerBytes.copy(out, 8)
  Buffer.from(compressed.buffer, compressed.byteOffset, compressed.byteLength).copy(out, 8 + headerBytes.byteLength)
  return out
}

export function decodeMaybeZstdUtf8(bytes: Uint8Array): string {
  return isZstdFramedBytes(bytes)
    ? Buffer.from(Bun.zstdDecompressSync(bytes)).toString('utf8')
    : Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength).toString('utf8')
}

export function decodeTranscriptBuffer(bytes: Uint8Array): unknown {
  return rehydrateTranscriptRecord(JSON.parse(decodeMaybeZstdUtf8(bytes)))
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
