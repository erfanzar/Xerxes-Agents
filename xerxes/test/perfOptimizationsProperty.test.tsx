// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Property-based equivalence, invariant, and scaling tests for runtime, daemon,
 * and Desktop performance/memory optimizations.
 *
 * Every property uses a deterministic seeded PRNG (`mulberry32`) so failures are
 * 100% reproducible across CI and local runs, comparing each optimized fast path
 * against an independent reference oracle over hundreds of randomized inputs.
 */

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
import {
  clearMarkdownCache,
  hasOpenStreamingBlock,
  Markdown,
  markdownBlocks,
  markdownCacheSize,
  splitStableMarkdownPrefix,
} from '../src/desktop/renderer/markdown.js'
import { formatBedrockError } from '../src/llms/bedrock.js'
import { SessionRecord } from '../src/session/models.js'
import { FileSessionStore } from '../src/session/store.js'

// ── Deterministic Seeded PRNG (mulberry32) ─────────────────────────────────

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
  const int = (min: number, maxInclusive: number): number =>
    min + Math.floor(next() * (maxInclusive - min + 1))
  const bool = (probability = 0.5): boolean => next() < probability
  const pick = <T,>(items: readonly T[]): T => items[Math.floor(next() * items.length)]!
  const stringFrom = (alphabet: string, minLen: number, maxLen: number): string => {
    const len = int(minLen, maxLen)
    let out = ''
    for (let i = 0; i < len; i += 1) out += alphabet[Math.floor(next() * alphabet.length)]!
    return out
  }
  return { next, int, bool, pick, stringFrom }
}

// ── Property 1: Token Estimator (`estimateTextTokens`) ─────────────────────

const REF_CJK_PATTERN =
  /[\u3000-\u303f\u3040-\u309f\u30a0-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff\uff00-\uffef]/gu
const REF_LEXICAL_PATTERN = /\p{L}+[\p{L}\p{N}_-]*|\p{N}+|[^\s\p{L}\p{N}]+/gu

function referenceHeuristicEstimate(text: string): number {
  if (!text) return 0
  const lexical = text.match(REF_LEXICAL_PATTERN)?.length ?? 0
  return Math.max(1, lexical, Math.ceil(text.length / 4))
}

function referenceEstimateTokens(text: string): number {
  if (!text) return 0
  const baseline = referenceHeuristicEstimate(text)
  const cjkMatches = text.match(REF_CJK_PATTERN)
  if (!cjkMatches) return baseline
  const cjkContribution = Math.ceil(cjkMatches.length * 0.75)
  const nonCjkText = text.replace(REF_CJK_PATTERN, '')
  return Math.max(baseline, cjkContribution + referenceHeuristicEstimate(nonCjkText))
}

describe('Property 1: zero-allocation estimateTextTokens equivalence & speed', () => {
  test('matches the legacy regex oracle bit-for-bit across 450 randomized strings', () => {
    const rng = createRng(0x5eed1001)
    const asciiAlphabet = 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_- \t\n\r\f\v.,;:!?()[]{}<>=+-*/\\"\'`~@#$%^&|'
    const cjkAlphabet = '中文日本語한국어あいうえおアイウエオ。、「」　ＡＢＣ１２３！＠＃'
    const unicodeAlphabet = 'éèêëñüößΩλΣπЖЯ🚀✨🔥💡\u00a0\u200b\u2028'

    const edgeCases = [
      '',
      ' ',
      '\t\n\r\v\f',
      'a',
      '0',
      '!',
      'a_b-c123',
      '123abc',
      '---___',
      'foo-bar_baz!@#123',
      '你好',
      'hello 世界 123',
      'café naïve résumé',
      '🚀🔥👨‍👩‍👧‍👦',
      '\x00\x01\x08\x0e\x1f\x7f',
      'a\u007fb\u0080c',
    ]
    for (const sample of edgeCases) {
      expect(estimateTextTokens(sample)).toBe(referenceEstimateTokens(sample))
    }

    for (let trial = 0; trial < 450; trial += 1) {
      const mode = trial % 5
      let sample: string
      if (mode === 0) {
        sample = rng.stringFrom(asciiAlphabet, 0, 400)
      } else if (mode === 1) {
        // Code/JSON-like pure ASCII
        const pieces: string[] = []
        const n = rng.int(1, 30)
        for (let i = 0; i < n; i += 1) {
          pieces.push(rng.pick(['const ', 'function ', 'return ', '{ "', '": ', ', ', '\n  ', 'foo_bar-1', '42', '===', '&&', '/* comment */']))
        }
        sample = pieces.join('')
      } else if (mode === 2) {
        sample = rng.stringFrom(cjkAlphabet, 1, 160)
      } else if (mode === 3) {
        sample = rng.stringFrom(asciiAlphabet + cjkAlphabet, 1, 240)
      } else {
        sample = rng.stringFrom(asciiAlphabet + unicodeAlphabet + cjkAlphabet, 1, 240)
      }

      const got = estimateTextTokens(sample)
      const expected = referenceEstimateTokens(sample)
      expect(got).toBe(expected)

      // Algebraic invariants
      if (sample.length === 0) {
        expect(got).toBe(0)
      } else {
        expect(got).toBeGreaterThanOrEqual(Math.max(1, Math.ceil(sample.length / 4)))
        expect(ProviderTokenCounter.countTokensForProvider(sample, 'openai')).toBe(got)
        expect(ProviderTokenCounter.countTokensForProvider(sample, 'google')).toBe(Math.ceil(got * 1.1))
      }
    }
  })

  test('runs substantially faster than the array-allocating regex oracle on large ASCII inputs', () => {
    const chunk = 'export function computeScore(items: readonly number[], bias = 0.25): number { return items.reduce((a, b) => a + b * 1.5, bias) }\n'
    const largeAscii = chunk.repeat(1_500) // ~200 KB

    // Warm up JIT
    expect(estimateTextTokens(largeAscii)).toBe(referenceEstimateTokens(largeAscii))

    const tRefStart = performance.now()
    for (let i = 0; i < 6; i += 1) referenceEstimateTokens(largeAscii)
    const refMs = performance.now() - tRefStart

    const tOptStart = performance.now()
    for (let i = 0; i < 6; i += 1) estimateTextTokens(largeAscii)
    const optMs = performance.now() - tOptStart

    expect(optMs).toBeLessThan(refMs)
  })
})

// ── Property 2: Tool Schema WeakMap Cache (`windowUsage.ts`) ───────────────

function referenceStableJson(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(referenceStableJson).join(',')}]`
  if (value && typeof value === 'object') {
    const entries = Object.entries(value as Record<string, unknown>)
      .filter(([, item]) => item !== undefined)
      .sort(([a], [b]) => a.localeCompare(b))
    return `{${entries.map(([k, v]) => `${JSON.stringify(k)}:${referenceStableJson(v)}`).join(',')}}`
  }
  return JSON.stringify(value)
}

function randomJsonObject(rng: Rng, depth = 0): Record<string, unknown> {
  const keys = ['name', 'type', 'description', 'properties', 'required', 'enum', 'items', 'default', 'additionalProperties']
  const count = rng.int(1, 5)
  const out: Record<string, unknown> = {}
  for (let i = 0; i < count; i += 1) {
    const key = `${rng.pick(keys)}_${rng.int(0, 9)}`
    const kind = rng.int(0, 4)
    if (kind === 0) out[key] = rng.stringFrom('abcdef012345_- ', 1, 24)
    else if (kind === 1) out[key] = rng.int(-100, 100)
    else if (kind === 2) out[key] = rng.bool()
    else if (kind === 3 && depth < 2) out[key] = [rng.int(1, 9), rng.stringFrom('xyz', 1, 8)]
    else if (depth < 2) out[key] = randomJsonObject(rng, depth + 1)
    else out[key] = null
  }
  return out
}

describe('Property 2: WeakMap tool-schema serialization cache equivalence & speedup', () => {
  test('matches uncached stable serialization across 80 randomized schema sets', () => {
    const rng = createRng(0x5eed2002)
    for (let trial = 0; trial < 80; trial += 1) {
      const schemaCount = rng.int(0, 20)
      const schemas: Array<Readonly<Record<string, unknown>>> = []
      for (let i = 0; i < schemaCount; i += 1) schemas.push(randomJsonObject(rng))
      const systemPrompt = rng.bool(0.7) ? rng.stringFrom('abc def\n', 0, 80) : undefined

      const first = requestScaffoldingMessages({
        ...(systemPrompt !== undefined ? { systemPrompt } : {}),
        toolSchemas: schemas,
      })
      const second = requestScaffoldingMessages({
        ...(systemPrompt !== undefined ? { systemPrompt } : {}),
        toolSchemas: schemas,
      })

      const expected: Array<Record<string, unknown>> = []
      if (systemPrompt) expected.push({ role: 'system', content: systemPrompt })
      if (schemas.length) expected.push({ role: 'system', content: `[available tool schemas]\n${referenceStableJson(schemas)}` })

      expect(first).toEqual(expected)
      expect(second).toEqual(expected)

      // Context estimation consistency across repeated calls
      const messages = [{ role: 'user', content: rng.stringFrom('hello world 123 ', 5, 60) }]
      const tokensA = estimateContextTokens(messages, {
        model: 'openai/gpt-5',
        ...(systemPrompt !== undefined ? { systemPrompt } : {}),
        toolSchemas: schemas,
      })
      const tokensB = estimateContextTokens(messages, {
        model: 'openai/gpt-5',
        ...(systemPrompt !== undefined ? { systemPrompt } : {}),
        toolSchemas: schemas,
      })
      expect(tokensA).toBe(tokensB)
    }
  })

  test('cached tool-schema calls avoid repeated stable JSON sorting on large toolsets', () => {
    const rng = createRng(0x5eed2003)
    const largeSchemas: Array<Readonly<Record<string, unknown>>> = []
    for (let i = 0; i < 65; i += 1) largeSchemas.push(randomJsonObject(rng))

    // Prime WeakMap cache
    const primed = requestScaffoldingMessages({ toolSchemas: largeSchemas })
    expect(primed).toHaveLength(1)

    const tUncachedStart = performance.now()
    for (let i = 0; i < 40; i += 1) {
      requestScaffoldingMessages({ toolSchemas: [...largeSchemas] })
    }
    const uncachedMs = performance.now() - tUncachedStart

    const tCachedStart = performance.now()
    for (let i = 0; i < 40; i += 1) {
      requestScaffoldingMessages({ toolSchemas: largeSchemas })
    }
    const cachedMs = performance.now() - tCachedStart

    expect(cachedMs).toBeLessThan(uncachedMs)
  })
})

// ── Property 3: FileSessionStore Schwartzian mtime sort (`session/store.ts`) ──

function makeSessionRecord(sessionId: string, workspaceId: string, title: string, updatedAt: string): SessionRecord {
  return new SessionRecord({
    sessionId,
    workspaceId,
    createdAt: updatedAt,
    updatedAt,
    metadata: { title },
  })
}

describe('Property 3: FileSessionStore O(N) mtime resolution matches naive comparator', () => {
  test('resolves exact newest workspace copy across 25 randomized multi-workspace trials', () => {
    const rng = createRng(0x5eed3003)
    const baseDir = mkdtempSync(join(tmpdir(), 'xerxes-prop-session-'))
    try {
      for (let trial = 0; trial < 25; trial += 1) {
        const trialDir = join(baseDir, `trial-${trial}`)
        const store = new FileSessionStore(trialDir)
        const sessionId = `sess_${trial}`
        const workspaceCount = rng.int(1, 7)
        const candidates: Array<{ workspaceId: string; mtimeSec: number; title: string }> = []

        // Pick strictly unique mtimes (plus occasional single-workspace fast path)
        const baseEpoch = 1_700_000_000 + trial * 1000
        const usedMtimes = new Set<number>()
        for (let w = 0; w < workspaceCount; w += 1) {
          const workspaceId = `ws-${w}`
          let offset = rng.int(1, 500)
          while (usedMtimes.has(offset)) offset += 1
          usedMtimes.add(offset)
          const mtimeSec = baseEpoch + offset
          const title = `title-${trial}-${w}-t${offset}`
          const rec = makeSessionRecord(sessionId, workspaceId, title, new Date(mtimeSec * 1000).toISOString())
          const wsDir = join(trialDir, workspaceId)
          mkdirSync(wsDir, { recursive: true })
          const filePath = join(wsDir, `${sessionId}.json`)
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
    } finally {
      rmSync(baseDir, { recursive: true, force: true })
    }
  })
})

// ── Property 4: ConnectionLeases Lazy JSON Replay & Isolation ──────────────

function fakeTransport(sessionKey = 'sk-1'): { transport: DaemonTransportConnection; sent: object[] } {
  const sent: object[] = []
  return {
    sent,
    transport: {
      activeSessionKey: sessionKey,
      send(frame: object) { sent.push(frame) },
    },
  }
}

describe('Property 4: ConnectionLeases compact string-frame buffering & lazy replay', () => {
  test('preserves exact FIFO deep-equality, mutation isolation, and 1 MiB overflow boundary across 120 trials', () => {
    const rng = createRng(0x5eed4004)
    for (let trial = 0; trial < 120; trial += 1) {
      const expired: DaemonTransportConnection[] = []
      const leases = new ConnectionLeases(owner => { expired.push(owner) }, 60_000)
      const first = fakeTransport(`sk-${trial}`)
      const token = leases.enable(first.transport)
      const owner = leases.owner(first.transport)

      // Disconnect first transport to enter buffered string-frame mode
      expect(leases.disconnect(first.transport)).toBe(true)

      const expectedFrames: object[] = []
      let expectedBytes = 0
      let overflowed = false
      const frameCount = rng.int(1, 30)

      for (let i = 0; i < frameCount; i += 1) {
        const makeHuge = trial % 10 === 0 && i === frameCount - 1
        const payload: Record<string, unknown> = makeHuge
          ? { seq: i, blob: 'x'.repeat(1024 * 1024 + 32) }
          : {
              seq: i,
              text: rng.stringFrom('abc你好🚀"\n\\', 0, 80),
              nested: { flag: rng.bool(), num: rng.int(-999, 999), list: [i, rng.bool()] },
            }
        const snapshot = JSON.parse(JSON.stringify(payload)) as object
        const frameBytes = Buffer.byteLength(JSON.stringify(payload))
        owner.send(payload)
        // Mutate original payload AFTER send to verify snapshot isolation
        payload.seq = -9999
        payload.mutated = true

        if (!overflowed && expectedBytes + frameBytes > 1024 * 1024) {
          overflowed = true
        } else if (!overflowed) {
          expectedBytes += frameBytes
          expectedFrames.push(snapshot)
        }
      }

      if (overflowed) {
        expect(leases.has(token)).toBe(false)
        expect(expired).toHaveLength(1)
      } else {
        expect(leases.has(token)).toBe(true)
        const second = fakeTransport(`sk-${trial}`)
        const resumedOwner = leases.resume(second.transport, token)
        expect(resumedOwner).toBe(owner)
        const replayed = leases.takeReplay(resumedOwner)
        expect(replayed).toEqual(expectedFrames)
        // Taking replay a second time returns undefined (consumed once)
        expect(leases.takeReplay(resumedOwner)).toBeUndefined()
      }
      leases.close()
    }
  })
})

// ── Property 5: DaemonRpc O(N) Chunked NDJSON Framing ──────────────────────

describe('Property 5: DaemonRpc O(N) chunked NDJSON framing matches naive line split', () => {
  test('reconstructs exact JSON-RPC frames across 160 arbitrary chunk-boundary splits', () => {
    const rng = createRng(0x5eed5005)
    for (let trial = 0; trial < 160; trial += 1) {
      const rpc = new DaemonRpc({ socketPath: '/tmp/nonexistent-prop.sock' })
      const receivedEvents: Array<{ type: string; payload: Record<string, unknown> }> = []
      const protocolErrors: string[] = []
      rpc.on('event', (type: string, payload: Record<string, unknown>) => receivedEvents.push({ type, payload }))
      rpc.on('protocol_error', err => protocolErrors.push((err as { message: string }).message))

      const count = rng.int(1, 25)
      const expected: Array<{ type: string; payload: Record<string, unknown> }> = []
      const lines: string[] = []
      for (let i = 0; i < count; i += 1) {
        const type = rng.pick(['text_part', 'think_part', 'tool_call', 'notification'])
        const payload = {
          idx: i,
          text: rng.stringFrom('hello 世界 🚀 \\" \t {} []', 0, 120),
          ok: rng.bool(),
        }
        expected.push({ type, payload })
        lines.push(JSON.stringify({ jsonrpc: '2.0', method: 'event', params: { type, payload } }))
        if (rng.bool(0.25)) lines.push('   ') // blank/whitespace line ignored
      }
      const wire = `${lines.join('\n')}\n`

      // Slice wire stream at arbitrary random boundaries (including 1-char splits)
      const onData = (rpc as unknown as { onData(chunk: string): void }).onData.bind(rpc)
      let pos = 0
      while (pos < wire.length) {
        const step = rng.bool(0.2) ? 1 : rng.int(1, 64)
        let end = Math.min(wire.length, pos + step)
        // Avoid splitting a UTF-16 surrogate pair in the middle (Node socket setEncoding('utf8') never does)
        if (end < wire.length) {
          const code = wire.charCodeAt(end - 1)
          if (code >= 0xd800 && code <= 0xdbff) end += 1
        }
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

    // Send 17 MiB across 1,088 chunks of 16 KiB with no newline
    const chunk = 'a'.repeat(16 * 1024)
    for (let i = 0; i < 1088 && errors.length === 0; i += 1) {
      onData(chunk)
    }
    expect(errors.length).toBeGreaterThanOrEqual(1)
    expect(errors[0]).toContain('exceeds maximum size')
    rpc.dispose()
  })
})

// ── Property 6: Lazy Bedrock Error Formatting (`llms/bedrock.ts`) ──────────

describe('Property 6: lazy Bedrock adapter preserves error formatting across 100 shapes', () => {
  test('formats AWS-shaped ($fault/$metadata) and plain errors identically', () => {
    const rng = createRng(0x5eed6006)
    const knownPrefixes: ReadonlyArray<readonly [string, string]> = [
      ['InternalServerException', 'Internal server error'],
      ['ModelStreamErrorException', 'Model stream error'],
      ['ValidationException', 'Validation error'],
      ['ThrottlingException', 'Throttling error'],
      ['ServiceUnavailableException', 'Service unavailable'],
    ]

    for (let trial = 0; trial < 100; trial += 1) {
      const msg = rng.stringFrom('abc def 12345', 3, 40)
      if (trial % 4 === 0) {
        const [name, prefix] = rng.pick(knownPrefixes)
        const err = Object.assign(new Error(msg), { name, $fault: 'client', $metadata: { httpStatusCode: 400 } })
        expect(formatBedrockError(err)).toBe(`${prefix}: ${msg}`)
      } else if (trial % 4 === 1) {
        const err = Object.assign(new Error(msg), { name: 'CustomAwsException', $fault: 'server', $metadata: { httpStatusCode: 500 } })
        expect(formatBedrockError(err)).toBe(`CustomAwsException: ${msg}`)
      } else if (trial % 4 === 2) {
        const err = new Error(msg)
        expect(formatBedrockError(err)).toBe(msg)
      } else {
        expect(formatBedrockError(msg)).toBe(msg)
      }
    }
  })
})

// ── Property 7: Streaming Markdown Prefix Split (`markdown.tsx`) ───────────

function randomMarkdownBlock(rng: Rng): string {
  const kind = rng.int(0, 8)
  const word = (): string => rng.stringFrom('abcdefghijklm ', 3, 18).trim() || 'text'
  switch (kind) {
    case 0:
      return `${'#'.repeat(rng.int(1, 3))} ${word()} **${word()}**`
    case 1:
      return `${word()} \`${word()}\` and *${word()}*.\n${word()} line two.`
    case 2:
      return `- ${word()}\n- ${word()}\n  - ${word()}`
    case 3:
      return `1. ${word()}\n2. ${word()}`
    case 4:
      return `| Col A | Col B |\n| :--- | ---: |\n| ${word()} | ${rng.int(1, 99)} |\n| ${word()} | ${rng.int(1, 99)} |`
    case 5:
      return `> ${word()}\n> ${word()}`
    case 6: {
      const marker = rng.bool() ? '```' : '~~~'
      const lang = rng.pick(['ts', 'json', 'bash', ''])
      // Include internal blank lines inside fences to prove splitter never cuts inside a fence
      return `${marker}${lang}\nconst x = ${rng.int(1, 99)}\n\nconst y = "${word()}"\n${marker}`
    }
    case 7:
      return rng.bool()
        ? `$$\nx + ${rng.int(1, 9)} = y\n$$`
        : `$$a + b = ${rng.int(1, 9)}$$`
    default:
      return '---'
  }
}

describe('Property 7: splitStableMarkdownPrefix invariants, exact HTML equivalence & O(1) speedup', () => {
  test('satisfies lossless split, boundary safety, and exact streaming HTML equivalence across 240 docs', () => {
    const rng = createRng(0x5eed7007)
    for (let trial = 0; trial < 240; trial += 1) {
      const blockCount = rng.int(1, 7)
      const blocks: string[] = []
      for (let b = 0; b < blockCount; b += 1) blocks.push(randomMarkdownBlock(rng))
      // Optionally append an unclosed streaming fence, unclosed math block, or structural tail
      const tailKind = rng.int(0, 4)
      if (tailKind === 1) {
        blocks.push('```ts\nfunction partial() {\n\n  return 42')
      } else if (tailKind === 2) {
        blocks.push('$$\n\\sum_{i=1}^{n} i')
      } else if (tailKind === 3) {
        blocks.push('- streaming item one\n- streaming item two')
      } else if (tailKind === 4) {
        blocks.push('| H1 | H2 |\n| --- | --- |\n| partial | row')
      }
      const doc = blocks.join('\n\n')
      const [settled, tail] = splitStableMarkdownPrefix(doc)

      // Invariant 1: lossless reconstruction around the blank split line
      if (settled === '') {
        expect(tail).toBe(doc)
      } else {
        expect(`${settled}\n\n${tail}`).toBe(doc)
        // Invariant 2: settled prefix NEVER ends inside an unclosed fence or display math block
        expect(hasOpenStreamingBlock(settled.split('\n'))).toBe(false)
      }

      // Invariant 3: split streaming HTML === unsplit streaming HTML
      const splitHtml = renderToStaticMarkup(
        createElement(
          'div',
          { className: 'md' },
          settled ? markdownBlocks(settled, 'md', true, false) : null,
          tail ? markdownBlocks(tail, 'md-t', false, true) : null,
        ),
      )
      const unsplitHtml = renderToStaticMarkup(
        createElement('div', { className: 'md' }, markdownBlocks(doc, 'md', false, true)),
      )
      expect(splitHtml).toBe(unsplitHtml)
    }
  })

  test('caches settled prefix during streaming code-block frames for dramatic speedup', () => {
    clearMarkdownCache()
    const settledBlocks: string[] = []
    for (let i = 0; i < 16; i += 1) {
      settledBlocks.push(`## Section ${i}\n\nParagraph with **bold**, \`code_${i}\`, and $x_${i} + 1$.\n\n\`\`\`ts\nexport function fn${i}(x: number): number {\n  return x * ${i + 1}\n}\n\`\`\``)
    }
    const prefix = settledBlocks.join('\n\n')
    const caret = createElement('span', { className: 'caret' })

    // Simulate 40 streaming frames growing an open fenced code block at the end
    const frames: string[] = []
    let liveCode = '```ts\n'
    for (let f = 0; f < 40; f += 1) {
      liveCode += `const line_${f} = ${f}\n`
      frames.push(`${prefix}\n\n${liveCode}`)
    }

    // Warm JIT and inner highlight/math caches before comparing parse passes
    markdownBlocks(frames[0]!, 'md', false, true)
    clearMarkdownCache()

    // Measure uncached full-document reparsing (previous behavior)
    const tUnsplitStart = performance.now()
    for (const frame of frames) {
      markdownBlocks(frame, 'md', false, true)
    }
    const unsplitMs = performance.now() - tUnsplitStart

    // Measure split-prefix cached streaming parsing (new behavior)
    const tSplitStart = performance.now()
    for (const frame of frames) {
      const [settled, liveTail] = splitStableMarkdownPrefix(frame)
      if (settled) markdownBlocks(settled, 'md', true, false)
      if (liveTail) markdownBlocks(liveTail, 'md-t', false, true)
    }
    const splitMs = performance.now() - tSplitStart

    // Verify settled prefix was cached once and streaming renders match
    expect(markdownCacheSize()).toBeGreaterThanOrEqual(1)
    expect(renderToStaticMarkup(createElement(Markdown, { text: frames.at(-1)!, tail: caret }))).toBe(
      renderToStaticMarkup(createElement('div', { className: 'md' }, markdownBlocks(frames.at(-1)!, 'md', false, true), caret)),
    )
    expect(splitMs).toBeLessThan(unsplitMs)
  })
})

// ── Property 8: BlockBuilder O(1) Indices & `detailOf` Guard (`blocks.ts`) ─

function referenceDetailOf(value: unknown): string {
  if (typeof value === 'string') {
    const trimmed = value.trim()
    if (!trimmed) return ''
    if (value.length > MAX_TOOL_DETAIL_CHARS) {
      const kb = Math.max(1, Math.round(value.length / 1024))
      return `${value.slice(0, MAX_TOOL_DETAIL_CHARS)}\n… (truncated, ${kb} KB total)`
    }
    const first = trimmed.charCodeAt(0)
    if (first === 123 || first === 91) {
      try {
        const pretty = JSON.stringify(JSON.parse(trimmed) as unknown, null, 2)
        if (pretty.length > MAX_TOOL_DETAIL_CHARS) {
          const kb = Math.max(1, Math.round(pretty.length / 1024))
          return `${pretty.slice(0, MAX_TOOL_DETAIL_CHARS)}\n… (truncated, ${kb} KB total)`
        }
        return pretty
      } catch {
        return value
      }
    }
    return value
  }
  if (value === undefined || value === null) return ''
  return JSON.stringify(value, null, 2)
}

describe('Property 8: BlockBuilder O(1) tool indexing & detailOf guard invariants', () => {
  test('preserves dedup, state transitions, steering updates, and detail formatting across 180 event streams', () => {
    const rng = createRng(0x5eed8008)
    for (let trial = 0; trial < 180; trial += 1) {
      const builder = new BlockBuilder()
      const knownIds: string[] = []
      const expectedOutputs = new Map<string, string>()

      const steps = rng.int(5, 35)
      for (let s = 0; s < steps; s += 1) {
        const op = rng.int(0, 6)
        if (op === 0) {
          // New or duplicate tool_call
          const reuse = knownIds.length > 0 && rng.bool(0.25)
          const id = reuse ? rng.pick(knownIds) : `tool-${trial}-${s}`
          if (!reuse) knownIds.push(id)
          const argChoice = rng.int(0, 3)
          const rawArgs =
            argChoice === 0
              ? JSON.stringify({ path: `src/f${s}.ts`, count: s })
              : argChoice === 1
                ? `[1, 2, ${s}]`
                : argChoice === 2
                  ? '{ malformed json'
                  : `plain command output line ${s}`
          builder.push('tool_call', { id, name: 'bash', arguments: rawArgs })
          expectedOutputs.set(id, '')
        } else if (op === 1 && knownIds.length > 0) {
          const id = rng.pick(knownIds)
          const outKind = rng.int(0, 4)
          const rawOut =
            outKind === 0
              ? JSON.stringify({ ok: true, step: s })
              : outKind === 1
                ? `["a","b",${s}]`
                : outKind === 2
                  ? `{broken:${s}`
                  : outKind === 3
                    ? `shell stdout ${s}\nsecond line`
                    : 'Z'.repeat(MAX_TOOL_DETAIL_CHARS + 500)
          builder.push('tool_result', { tool_call_id: id, name: 'bash', return_value: rawOut, duration_ms: rng.int(1, 5000) })
          expectedOutputs.set(id, referenceDetailOf(rawOut))
        } else if (op === 2 && knownIds.length > 0) {
          const id = rng.pick(knownIds)
          const partial = `partial ${s}`
          builder.push('tool_update', { tool_call_id: id, name: 'bash', status: 'running', output: partial })
          expectedOutputs.set(id, partial)
        } else if (op === 3) {
          builder.push('text_part', { text: `chunk-${s} ` })
        } else if (op === 4) {
          builder.push('think_part', { think: `thought-${s} ` })
        } else if (op === 5) {
          // Mid-turn steering commits earlier runs into `this.blocks`
          builder.pushUser(`steer message ${s}`)
        } else {
          builder.snapshot(true)
        }
      }

      const finalBlocks = builder.all()
      // Invariant 1: No tools block ever has duplicate tool IDs within its items
      for (const block of finalBlocks) {
        if (block.kind === 'tools') {
          const seen = new Set<string>()
          for (const item of block.items) {
            expect(seen.has(item.id)).toBe(false)
            seen.add(item.id)
            // After finalize, zero tools remain in 'working' state
            expect(item.state).not.toBe('working')
          }
          expect(block.running).toBe(false)
        }
      }

      // Invariant 2: Every tool_result output matches referenceDetailOf
      const finalToolById = new Map<string, string>()
      for (const block of finalBlocks) {
        if (block.kind === 'tools') {
          for (const item of block.items) finalToolById.set(item.id, item.output)
        }
      }
      for (const [id, expectedOut] of expectedOutputs) {
        if (finalToolById.has(id) && expectedOut) {
          expect(finalToolById.get(id)).toBe(expectedOut)
        }
      }
    }
  })

  test('scales linearly across 600 tool calls + committed history without quadratic slowdown', () => {
    const builder = new BlockBuilder()
    // Seed 100 committed historical tool blocks first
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
    const blocks = builder.all()
    const elapsedMs = performance.now() - start
    expect(blocks.length).toBe(101)
    expect(elapsedMs).toBeLessThan(1_000)
  })
})

// ── Property 9: Lazy Lowlight & `highlightLines` LRU Cache ─────────────────

describe('Property 9: highlightLines lossless line invariant & LRU cache stability', () => {
  test('reconstructs every source line character-for-character across 80 randomized snippets', () => {
    const rng = createRng(0x5eed9009)
    const langs = ['ts', 'js', 'json', 'python', 'bash', 'css']
    for (let trial = 0; trial < 80; trial += 1) {
      const lang = rng.pick(langs)
      const lineCount = rng.int(1, 14)
      const lines: string[] = []
      for (let i = 0; i < lineCount; i += 1) {
        lines.push(
          lang === 'json'
            ? `{"k${i}": ${rng.int(0, 99)}, "v": "val_${i}"}`
            : `const v_${i} = ${rng.int(0, 999)} // note ${rng.stringFrom('abcdef ', 2, 12)}`,
        )
      }
      const code = lines.join('\n')
      const highlighted = highlightLines(code, lang)
      expect(highlighted).not.toBeNull()
      expect(highlighted!.length).toBe(lines.length)
      // Lossless reconstruction invariant
      for (let i = 0; i < lines.length; i += 1) {
        const joined = highlighted![i]!.map(span => span.text).join('')
        expect(joined).toBe(lines[i])
      }
      // Immediate second call returns exact cached reference
      expect(highlightLines(code, lang)).toBe(highlighted)
    }
    // Unknown language stays null
    expect(highlightLines('hello', 'definitely-not-a-language')).toBeNull()
  })
})
