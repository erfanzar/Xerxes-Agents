// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'
import { mkdirSync, mkdtempSync, rmSync, utimesSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

import { estimateTextTokens, ProviderTokenCounter } from '../src/context/tokenCounter.js'
import { estimateContextTokens, requestScaffoldingMessages } from '../src/context/windowUsage.js'
import { ConnectionLeases } from '../src/daemon/connectionLease.js'
import type { DaemonTransportConnection } from '../src/daemon/transport.js'
import { DaemonRpc } from '../src/desktop/main/daemon.js'
import { BlockBuilder, MAX_TOOL_DETAIL_CHARS } from '../src/desktop/renderer/blocks.js'
import { highlightLines } from '../src/desktop/renderer/codeHighlight.js'
import { Markdown, clearMarkdownCache, hasOpenStreamingBlock, markdownBlocks, markdownCacheSize, splitStableMarkdownPrefix } from '../src/desktop/renderer/markdown.js'
import { formatBedrockError } from '../src/llms/bedrock.js'
import { SessionRecord } from '../src/session/models.js'
import { FileSessionStore } from '../src/session/store.js'

interface Rng {
  next(): number
  int(min: number, maxInclusive: number): number
  bool(probability?: number): boolean
  pick<T>(items: readonly T[]): T
  stringFrom(alphabet: string, minLen: number, maxLen: number): string
}

function createRng(seed: number): Rng {
  let state = seed >>> 0
  const next = (): number => {
    state = (state + 0x6d2b79f5) >>> 0
    let t = Math.imul(state ^ (state >>> 15), 1 | state)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
  const int = (min: number, max: number) => min + Math.floor(next() * (max - min + 1))
  const bool = (p = 0.5) => next() < p
  const pick = <T,>(items: readonly T[]) => items[Math.floor(next() * items.length)]!
  const stringFrom = (alphabet: string, minLen: number, maxLen: number): string => {
    const len = int(minLen, maxLen)
    let out = ''
    for (let i = 0; i < len; i += 1) out += alphabet[Math.floor(next() * alphabet.length)]!
    return out
  }
  return { next, int, bool, pick, stringFrom }
}

const REF_CJK = /[\u3000-\u303f\u3040-\u309f\u30a0-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff\uff00-\uffef]/gu
const REF_LEX = /\p{L}+[\p{L}\p{N}_-]*|\p{N}+|[^\s\p{L}\p{N}]+/gu
const refHeuristic = (t: string): number => (t ? Math.max(1, t.match(REF_LEX)?.length ?? 0, Math.ceil(t.length / 4)) : 0)
function referenceEstimateTokens(text: string): number {
  if (!text) return 0
  const baseline = refHeuristic(text), cjk = text.match(REF_CJK)
  return cjk ? Math.max(baseline, Math.ceil(cjk.length * 0.75) + refHeuristic(text.replace(REF_CJK, ''))) : baseline
}

describe('Property 1: zero-allocation estimateTextTokens equivalence & speed', () => {
  test('matches the legacy regex oracle bit-for-bit across 450 randomized strings', () => {
    const rng = createRng(0x5eed1001)
    const ascii = 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_- \t\n\r\f\v.,;:!?()[]{}<>=+-*/\\"\'`~@#$%^&|'
    const cjk = '中文日本語한국어あいうえおアイウエオ。、「」　ＡＢＣ１２３！＠＃'
    const uni = 'éèêëñüößΩλΣπЖЯ🚀✨🔥💡\u00a0\u200b\u2028'
    const codeTokens = ['const ', 'function ', 'return ', '{ "', '": ', ', ', '\n  ', 'foo_bar-1', '42', '===', '&&', '/* comment */']

    for (const s of ['', ' ', '\t\n\r\v\f', 'a', '0', '!', 'a_b-c123', '123abc', '---___', 'foo-bar_baz!@#123', '你好', 'hello 世界 123', 'café naïve résumé', '🚀🔥👨‍👩‍👧‍👦', '\x00\x01\x08\x0e\x1f\x7f', 'a\u007fb\u0080c']) {
      expect(estimateTextTokens(s)).toBe(referenceEstimateTokens(s))
    }

    for (let trial = 0; trial < 450; trial += 1) {
      const m = trial % 5
      const sample = m === 0 ? rng.stringFrom(ascii, 0, 400)
        : m === 1 ? Array.from({ length: rng.int(1, 30) }, () => rng.pick(codeTokens)).join('')
        : m === 2 ? rng.stringFrom(cjk, 1, 160)
        : m === 3 ? rng.stringFrom(ascii + cjk, 1, 240)
        : rng.stringFrom(ascii + uni + cjk, 1, 240)
      const got = estimateTextTokens(sample)
      expect(got).toBe(referenceEstimateTokens(sample))
      if (sample.length === 0) expect(got).toBe(0)
      else {
        expect(got).toBeGreaterThanOrEqual(Math.max(1, Math.ceil(sample.length / 4)))
        expect(ProviderTokenCounter.countTokensForProvider(sample, 'openai')).toBe(got)
        expect(ProviderTokenCounter.countTokensForProvider(sample, 'google')).toBe(Math.ceil(got * 1.1))
      }
    }
  })

  test('runs substantially faster than the array-allocating regex oracle on large ASCII inputs', () => {
    const largeAscii = 'export function computeScore(items: readonly number[], bias = 0.25): number { return items.reduce((a, b) => a + b * 1.5, bias) }\n'.repeat(1_500)
    expect(estimateTextTokens(largeAscii)).toBe(referenceEstimateTokens(largeAscii))
    const tRef = performance.now()
    for (let i = 0; i < 6; i += 1) referenceEstimateTokens(largeAscii)
    const refMs = performance.now() - tRef
    const tOpt = performance.now()
    for (let i = 0; i < 6; i += 1) estimateTextTokens(largeAscii)
    expect(performance.now() - tOpt).toBeLessThan(refMs)
  })
})

function referenceStableJson(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(referenceStableJson).join(',')}]`
  if (value && typeof value === 'object') {
    const entries = Object.entries(value as Record<string, unknown>).filter(([, v]) => v !== undefined).sort(([a], [b]) => a.localeCompare(b))
    return `{${entries.map(([k, v]) => `${JSON.stringify(k)}:${referenceStableJson(v)}`).join(',')}}`
  }
  return JSON.stringify(value)
}

function randomJsonObject(rng: Rng, depth = 0): Record<string, unknown> {
  const keys = ['name', 'type', 'description', 'properties', 'required', 'enum', 'items', 'default', 'additionalProperties']
  const out: Record<string, unknown> = {}
  for (let i = 0, count = rng.int(1, 5); i < count; i += 1) {
    const key = `${rng.pick(keys)}_${rng.int(0, 9)}`, kind = rng.int(0, 4)
    out[key] = kind === 0 ? rng.stringFrom('abcdef012345_- ', 1, 24)
      : kind === 1 ? rng.int(-100, 100)
      : kind === 2 ? rng.bool()
      : kind === 3 && depth < 2 ? [rng.int(1, 9), rng.stringFrom('xyz', 1, 8)]
      : depth < 2 ? randomJsonObject(rng, depth + 1) : null
  }
  return out
}

describe('Property 2: WeakMap tool-schema serialization cache equivalence & speedup', () => {
  test('matches uncached stable serialization across 80 randomized schema sets', () => {
    const rng = createRng(0x5eed2002)
    for (let trial = 0; trial < 80; trial += 1) {
      const schemas = Array.from({ length: rng.int(0, 20) }, () => randomJsonObject(rng))
      const systemPrompt = rng.bool(0.7) ? rng.stringFrom('abc def\n', 0, 80) : undefined
      const opts = { ...(systemPrompt !== undefined ? { systemPrompt } : {}), toolSchemas: schemas }
      const expected: Array<Record<string, unknown>> = []
      if (systemPrompt) expected.push({ role: 'system', content: systemPrompt })
      if (schemas.length) expected.push({ role: 'system', content: `[available tool schemas]\n${referenceStableJson(schemas)}` })
      expect(requestScaffoldingMessages(opts)).toEqual(expected)
      expect(requestScaffoldingMessages(opts)).toEqual(expected)
      const messages = [{ role: 'user', content: rng.stringFrom('hello world 123 ', 5, 60) }]
      expect(estimateContextTokens(messages, { model: 'openai/gpt-5', ...opts })).toBe(estimateContextTokens(messages, { model: 'openai/gpt-5', ...opts }))
    }
  })

  test('cached tool-schema calls avoid repeated stable JSON sorting on large toolsets', () => {
    const rng = createRng(0x5eed2003)
    const largeSchemas = Array.from({ length: 65 }, () => randomJsonObject(rng))
    expect(requestScaffoldingMessages({ toolSchemas: largeSchemas })).toHaveLength(1)
    const tUncached = performance.now()
    for (let i = 0; i < 40; i += 1) requestScaffoldingMessages({ toolSchemas: [...largeSchemas] })
    const uncachedMs = performance.now() - tUncached
    const tCached = performance.now()
    for (let i = 0; i < 40; i += 1) requestScaffoldingMessages({ toolSchemas: largeSchemas })
    expect(performance.now() - tCached).toBeLessThan(uncachedMs)
  })
})

describe('Property 3: FileSessionStore O(N) mtime resolution matches naive comparator', () => {
  test('resolves exact newest workspace copy across 25 randomized multi-workspace trials', () => {
    const rng = createRng(0x5eed3003)
    const baseDir = mkdtempSync(join(tmpdir(), 'xerxes-prop-session-'))
    try {
      for (let trial = 0; trial < 25; trial += 1) {
        const trialDir = join(baseDir, `trial-${trial}`), store = new FileSessionStore(trialDir), sessionId = `sess_${trial}`
        const candidates: Array<{ workspaceId: string; mtimeSec: number; title: string }> = []
        const baseEpoch = 1_700_000_000 + trial * 1000, usedMtimes = new Set<number>()
        for (let w = 0, wc = rng.int(1, 7); w < wc; w += 1) {
          let offset = rng.int(1, 500)
          while (usedMtimes.has(offset)) offset += 1
          usedMtimes.add(offset)
          const workspaceId = `ws-${w}`, mtimeSec = baseEpoch + offset, title = `title-${trial}-${w}-t${offset}`, iso = new Date(mtimeSec * 1000).toISOString()
          const rec = new SessionRecord({ sessionId, workspaceId, createdAt: iso, updatedAt: iso, metadata: { title } })
          const wsDir = join(trialDir, workspaceId), filePath = join(wsDir, `${sessionId}.json`)
          mkdirSync(wsDir, { recursive: true })
          writeFileSync(filePath, JSON.stringify(rec.toRecord(), null, 2), 'utf8')
          utimesSync(filePath, mtimeSec, mtimeSec)
          candidates.push({ workspaceId, mtimeSec, title })
        }
        const expectedNewest = [...candidates].sort((a, b) => b.mtimeSec - a.mtimeSec)[0]!
        const loaded = store.loadSession(sessionId)
        expect(loaded).not.toBeNull()
        expect(loaded!.workspaceId).toBe(expectedNewest.workspaceId)
        expect(loaded!.metadata?.title).toBe(expectedNewest.title)
      }
    } finally { rmSync(baseDir, { recursive: true, force: true }) }
  })
})

const fakeTransport = (sessionKey = 'sk-1'): { transport: DaemonTransportConnection; sent: object[] } => {
  const sent: object[] = []
  return { sent, transport: { activeSessionKey: sessionKey, send(frame: object) { sent.push(frame) } } }
}

describe('Property 4: ConnectionLeases compact string-frame buffering & lazy replay', () => {
  test('preserves exact FIFO deep-equality, mutation isolation, and 1 MiB overflow boundary across 120 trials', () => {
    const rng = createRng(0x5eed4004)
    for (let trial = 0; trial < 120; trial += 1) {
      const expired: DaemonTransportConnection[] = []
      const leases = new ConnectionLeases(owner => { expired.push(owner) }, 60_000)
      const first = fakeTransport(`sk-${trial}`), token = leases.enable(first.transport), owner = leases.owner(first.transport)
      expect(leases.disconnect(first.transport)).toBe(true)

      const expectedFrames: object[] = []
      let expectedBytes = 0, overflowed = false
      for (let i = 0, frameCount = rng.int(1, 30); i < frameCount; i += 1) {
        const payload: Record<string, unknown> = trial % 10 === 0 && i === frameCount - 1
          ? { seq: i, blob: 'x'.repeat(1024 * 1024 + 32) }
          : { seq: i, text: rng.stringFrom('abc你好🚀"\n\\', 0, 80), nested: { flag: rng.bool(), num: rng.int(-999, 999), list: [i, rng.bool()] } }
        const snapshot = JSON.parse(JSON.stringify(payload)) as object
        const frameBytes = Buffer.byteLength(JSON.stringify(payload))
        owner.send(payload)
        payload.seq = -9999; payload.mutated = true
        if (!overflowed && expectedBytes + frameBytes > 1024 * 1024) overflowed = true
        else if (!overflowed) { expectedBytes += frameBytes; expectedFrames.push(snapshot) }
      }

      if (overflowed) {
        expect(leases.has(token)).toBe(false)
        expect(expired).toHaveLength(1)
      } else {
        expect(leases.has(token)).toBe(true)
        const resumedOwner = leases.resume(fakeTransport(`sk-${trial}`).transport, token)
        expect(resumedOwner).toBe(owner)
        expect(leases.takeReplay(resumedOwner)).toEqual(expectedFrames)
        expect(leases.takeReplay(resumedOwner)).toBeUndefined()
      }
      leases.close()
    }
  })
})

describe('Property 5: DaemonRpc O(N) chunked NDJSON framing matches naive line split', () => {
  test('reconstructs exact JSON-RPC frames across 160 arbitrary chunk-boundary splits', () => {
    const rng = createRng(0x5eed5005)
    for (let trial = 0; trial < 160; trial += 1) {
      const rpc = new DaemonRpc({ socketPath: '/tmp/nonexistent-prop.sock' })
      const receivedEvents: Array<{ type: string; payload: Record<string, unknown> }> = [], protocolErrors: string[] = []
      rpc.on('event', (type: string, payload: Record<string, unknown>) => receivedEvents.push({ type, payload }))
      rpc.on('protocol_error', err => protocolErrors.push((err as { message: string }).message))

      const expected: Array<{ type: string; payload: Record<string, unknown> }> = [], lines: string[] = []
      for (let i = 0, count = rng.int(1, 25); i < count; i += 1) {
        const type = rng.pick(['text_part', 'think_part', 'tool_call', 'notification'])
        const payload = { idx: i, text: rng.stringFrom('hello 世界 🚀 \\" \t {} []', 0, 120), ok: rng.bool() }
        expected.push({ type, payload })
        lines.push(JSON.stringify({ jsonrpc: '2.0', method: 'event', params: { type, payload } }))
        if (rng.bool(0.25)) lines.push('   ')
      }
      const wire = `${lines.join('\n')}\n`
      const onData = (rpc as unknown as { onData(chunk: string): void }).onData.bind(rpc)
      for (let pos = 0; pos < wire.length;) {
        let end = Math.min(wire.length, pos + (rng.bool(0.2) ? 1 : rng.int(1, 64)))
        if (end < wire.length) { const c = wire.charCodeAt(end - 1); if (c >= 0xd800 && c <= 0xdbff) end += 1 }
        onData(wire.slice(pos, end))
        pos = end
      }
      expect(protocolErrors).toEqual([])
      expect(receivedEvents).toEqual(expected)
      rpc.dispose()
    }
  })

  test('detects oversized frames cleanly without O(N^2) blowup on multi-chunk streams', () => {
    const rpc = new DaemonRpc({ socketPath: '/tmp/nonexistent-prop-big.sock' })
    const errors: string[] = []
    rpc.on('protocol_error', err => errors.push((err as { message: string }).message))
    const onData = (rpc as unknown as { onData(chunk: string): void }).onData.bind(rpc)
    const chunk = 'a'.repeat(16 * 1024)
    for (let i = 0; i < 1088 && errors.length === 0; i += 1) onData(chunk)
    expect(errors.length).toBeGreaterThanOrEqual(1)
    expect(errors[0]).toContain('exceeds maximum size')
    rpc.dispose()
  })
})

describe('Property 6: lazy Bedrock adapter preserves error formatting across 100 shapes', () => {
  test('formats AWS-shaped ($fault/$metadata) and plain errors identically', () => {
    const rng = createRng(0x5eed6006)
    const knownPrefixes: ReadonlyArray<readonly [string, string]> = [
      ['InternalServerException', 'Internal server error'], ['ModelStreamErrorException', 'Model stream error'],
      ['ValidationException', 'Validation error'], ['ThrottlingException', 'Throttling error'], ['ServiceUnavailableException', 'Service unavailable'],
    ]
    for (let trial = 0; trial < 100; trial += 1) {
      const msg = rng.stringFrom('abc def 12345', 3, 40)
      if (trial % 4 === 0) {
        const [name, prefix] = rng.pick(knownPrefixes)
        expect(formatBedrockError(Object.assign(new Error(msg), { name, $fault: 'client', $metadata: { httpStatusCode: 400 } }))).toBe(`${prefix}: ${msg}`)
      } else if (trial % 4 === 1) {
        expect(formatBedrockError(Object.assign(new Error(msg), { name: 'CustomAwsException', $fault: 'server', $metadata: { httpStatusCode: 500 } }))).toBe(`CustomAwsException: ${msg}`)
      } else if (trial % 4 === 2) {
        expect(formatBedrockError(new Error(msg))).toBe(msg)
      } else {
        expect(formatBedrockError(msg)).toBe(msg)
      }
    }
  })
})

function randomMarkdownBlock(rng: Rng): string {
  const kind = rng.int(0, 8), word = () => rng.stringFrom('abcdefghijklm ', 3, 18).trim() || 'text'
  switch (kind) {
    case 0: return `${'#'.repeat(rng.int(1, 3))} ${word()} **${word()}**`
    case 1: return `${word()} \`${word()}\` and *${word()}*.\n${word()} line two.`
    case 2: return `- ${word()}\n- ${word()}\n  - ${word()}`
    case 3: return `1. ${word()}\n2. ${word()}`
    case 4: return `| Col A | Col B |\n| :--- | ---: |\n| ${word()} | ${rng.int(1, 99)} |\n| ${word()} | ${rng.int(1, 99)} |`
    case 5: return `> ${word()}\n> ${word()}`
    case 6: { const m = rng.bool() ? '```' : '~~~'; return `${m}${rng.pick(['ts', 'json', 'bash', ''])}\nconst x = ${rng.int(1, 99)}\n\nconst y = "${word()}"\n${m}` }
    case 7: return rng.bool() ? `$$\nx + ${rng.int(1, 9)} = y\n$$` : `$$a + b = ${rng.int(1, 9)}$$`
    default: return '---'
  }
}

describe('Property 7: splitStableMarkdownPrefix invariants, exact HTML equivalence & O(1) speedup', () => {
  test('satisfies lossless split, boundary safety, and exact streaming HTML equivalence across 240 docs', () => {
    const rng = createRng(0x5eed7007)
    const tails = ['', '```ts\nfunction partial() {\n\n  return 42', '$$\n\\sum_{i=1}^{n} i', '- streaming item one\n- streaming item two', '| H1 | H2 |\n| --- | --- |\n| partial | row']
    for (let trial = 0; trial < 240; trial += 1) {
      const blocks = Array.from({ length: rng.int(1, 7) }, () => randomMarkdownBlock(rng))
      const tailKind = rng.int(0, 4)
      if (tailKind > 0) blocks.push(tails[tailKind]!)
      const doc = blocks.join('\n\n')
      const [settled, tail] = splitStableMarkdownPrefix(doc)
      if (settled === '') expect(tail).toBe(doc)
      else {
        expect(`${settled}\n\n${tail}`).toBe(doc)
        expect(hasOpenStreamingBlock(settled.split('\n'))).toBe(false)
      }
      const splitHtml = renderToStaticMarkup(createElement('div', { className: 'md' }, settled ? markdownBlocks(settled, 'md', true, false) : null, tail ? markdownBlocks(tail, 'md-t', false, true) : null))
      expect(splitHtml).toBe(renderToStaticMarkup(createElement('div', { className: 'md' }, markdownBlocks(doc, 'md', false, true))))
    }
  })

  test('caches settled prefix during streaming code-block frames for dramatic speedup', () => {
    clearMarkdownCache()
    const prefix = Array.from({ length: 16 }, (_, i) => `## Section ${i}\n\nParagraph with **bold**, \`code_${i}\`, and $x_${i} + 1$.\n\n\`\`\`ts\nexport function fn${i}(x: number): number {\n  return x * ${i + 1}\n}\n\`\`\``).join('\n\n')
    const caret = createElement('span', { className: 'caret' })
    const frames: string[] = []
    for (let f = 0, liveCode = '```ts\n'; f < 40; f += 1) { liveCode += `const line_${f} = ${f}\n`; frames.push(`${prefix}\n\n${liveCode}`) }
    markdownBlocks(frames[0]!, 'md', false, true)
    clearMarkdownCache()
    const tUnsplit = performance.now()
    for (const frame of frames) markdownBlocks(frame, 'md', false, true)
    const unsplitMs = performance.now() - tUnsplit
    const tSplit = performance.now()
    for (const frame of frames) {
      const [settled, liveTail] = splitStableMarkdownPrefix(frame)
      if (settled) markdownBlocks(settled, 'md', true, false)
      if (liveTail) markdownBlocks(liveTail, 'md-t', false, true)
    }
    const splitMs = performance.now() - tSplit
    expect(markdownCacheSize()).toBeGreaterThanOrEqual(1)
    expect(renderToStaticMarkup(createElement(Markdown, { text: frames.at(-1)!, tail: caret }))).toBe(renderToStaticMarkup(createElement('div', { className: 'md' }, markdownBlocks(frames.at(-1)!, 'md', false, true), caret)))
    expect(splitMs).toBeLessThan(unsplitMs)
  })
})

function referenceDetailOf(value: unknown): string {
  if (typeof value === 'string') {
    const trimmed = value.trim()
    if (!trimmed) return ''
    if (value.length > MAX_TOOL_DETAIL_CHARS) return `${value.slice(0, MAX_TOOL_DETAIL_CHARS)}\n… (truncated, ${Math.max(1, Math.round(value.length / 1024))} KB total)`
    const first = trimmed.charCodeAt(0)
    if (first === 123 || first === 91) {
      try {
        const pretty = JSON.stringify(JSON.parse(trimmed) as unknown, null, 2)
        return pretty.length > MAX_TOOL_DETAIL_CHARS ? `${pretty.slice(0, MAX_TOOL_DETAIL_CHARS)}\n… (truncated, ${Math.max(1, Math.round(pretty.length / 1024))} KB total)` : pretty
      } catch { return value }
    }
    return value
  }
  return value === undefined || value === null ? '' : JSON.stringify(value, null, 2)
}

describe('Property 8: BlockBuilder O(1) tool indexing & detailOf guard invariants', () => {
  test('preserves dedup, state transitions, steering updates, and detail formatting across 180 event streams', () => {
    const rng = createRng(0x5eed8008)
    for (let trial = 0; trial < 180; trial += 1) {
      const builder = new BlockBuilder(), knownIds: string[] = [], expectedOutputs = new Map<string, string>()
      for (let s = 0, steps = rng.int(5, 35); s < steps; s += 1) {
        const op = rng.int(0, 6)
        if (op === 0) {
          const reuse = knownIds.length > 0 && rng.bool(0.25)
          const id = reuse ? rng.pick(knownIds) : `tool-${trial}-${s}`
          if (!reuse) knownIds.push(id)
          const ac = rng.int(0, 3)
          const rawArgs = ac === 0 ? JSON.stringify({ path: `src/f${s}.ts`, count: s }) : ac === 1 ? `[1, 2, ${s}]` : ac === 2 ? '{ malformed json' : `plain command output line ${s}`
          builder.push('tool_call', { id, name: 'bash', arguments: rawArgs })
          expectedOutputs.set(id, '')
        } else if (op === 1 && knownIds.length > 0) {
          const id = rng.pick(knownIds), ok = rng.int(0, 4)
          const rawOut = ok === 0 ? JSON.stringify({ ok: true, step: s }) : ok === 1 ? `["a","b",${s}]` : ok === 2 ? `{broken:${s}` : ok === 3 ? `shell stdout ${s}\nsecond line` : 'Z'.repeat(MAX_TOOL_DETAIL_CHARS + 500)
          builder.push('tool_result', { tool_call_id: id, name: 'bash', return_value: rawOut, duration_ms: rng.int(1, 5000) })
          expectedOutputs.set(id, referenceDetailOf(rawOut))
        } else if (op === 2 && knownIds.length > 0) {
          const id = rng.pick(knownIds), partial = `partial ${s}`
          builder.push('tool_update', { tool_call_id: id, name: 'bash', status: 'running', output: partial })
          expectedOutputs.set(id, partial)
        } else if (op === 3) builder.push('text_part', { text: `chunk-${s} ` })
        else if (op === 4) builder.push('think_part', { think: `thought-${s} ` })
        else if (op === 5) builder.pushUser(`steer message ${s}`)
        else builder.snapshot(true)
      }
      const finalBlocks = builder.all(), finalToolById = new Map<string, string>()
      for (const block of finalBlocks) {
        if (block.kind === 'tools') {
          const seen = new Set<string>()
          for (const item of block.items) {
            expect(seen.has(item.id)).toBe(false)
            seen.add(item.id)
            expect(item.state).not.toBe('working')
            finalToolById.set(item.id, item.output)
          }
          expect(block.running).toBe(false)
        }
      }
      for (const [id, expectedOut] of expectedOutputs) {
        if (finalToolById.has(id) && expectedOut) expect(finalToolById.get(id)).toBe(expectedOut)
      }
    }
  })

  test('scales linearly across 600 tool calls + committed history without quadratic slowdown', () => {
    const builder = new BlockBuilder()
    for (let h = 0; h < 100; h += 1) {
      builder.push('tool_call', { id: `hist-${h}`, name: 'read', arguments: { path: `a/${h}.ts` } })
      builder.push('tool_result', { tool_call_id: `hist-${h}`, name: 'read', return_value: `file content ${h}` })
      builder.finalize()
    }
    const start = performance.now()
    for (let i = 0; i < 600; i += 1) {
      const id = `live-${i}`
      builder.push('tool_call', { id, name: 'bash', arguments: { cmd: `echo ${i}` } })
      builder.push('tool_result', { tool_call_id: id, name: 'bash', return_value: `plain shell line ${i}\nexit 0` })
    }
    expect(builder.all().length).toBe(101)
    expect(performance.now() - start).toBeLessThan(1_000)
  })
})

describe('Property 9: highlightLines lossless line invariant & LRU cache stability', () => {
  test('reconstructs every source line character-for-character across 80 randomized snippets', () => {
    const rng = createRng(0x5eed9009)
    const langs = ['ts', 'js', 'json', 'python', 'bash', 'css']
    for (let trial = 0; trial < 80; trial += 1) {
      const lang = rng.pick(langs)
      const lines = Array.from({ length: rng.int(1, 14) }, (_, i) => lang === 'json' ? `{"k${i}": ${rng.int(0, 99)}, "v": "val_${i}"}` : `const v_${i} = ${rng.int(0, 999)} // note ${rng.stringFrom('abcdef ', 2, 12)}`)
      const code = lines.join('\n'), highlighted = highlightLines(code, lang)
      expect(highlighted).not.toBeNull()
      expect(highlighted!.length).toBe(lines.length)
      for (let i = 0; i < lines.length; i += 1) expect(highlighted![i]!.map(s => s.text).join('')).toBe(lines[i])
      expect(highlightLines(code, lang)).toBe(highlighted)
    }
    expect(highlightLines('hello', 'definitely-not-a-language')).toBeNull()
  })
})
