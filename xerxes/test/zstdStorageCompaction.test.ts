// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'
import { mkdtempSync, rmSync, utimesSync } from 'node:fs'
import { mkdir, readFile, stat, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { ArchiveHistory } from '../src/daemon/archiveHistory.js'
import { runStorageHygiene } from '../src/daemon/storageHygiene.js'
import { DaemonTranscriptStore, normalizeDaemonTranscript } from '../src/session/daemonTranscript.js'
import { decodeTranscriptBuffer, decodeTranscriptBufferAsync, encodeZstdTranscript, encodeZstdTranscriptInSlices, readZstdSkippableHeader } from '../src/session/zstdTranscriptCodec.js'

describe('Zstd-3 transcript storage, journal reclamation, and hygiene', () => {
  test('encoding in slices writes the same bytes without holding the event loop', async () => {
    const header = { v: 1, session_id: 'a1b2c3d4e5f6', key: 'k', agent_id: 'default', cwd: '/', workspace: '/', updated_at: '', generation: 1, event_log_offset: 0, turn_count: 1, message_count: 2, metadata: {} }
    const messages: unknown[] = Array.from({ length: 6_000 }, (_, i) => ({ role: i % 2 ? 'tool' : 'user', tool_call_id: `c${i}`, content: `é${i} "quoted" `.repeat(60) }))
    const execution = { tool_call_id: 'c1', result: (messages[1] as { content: string }).content }
    for (const record of [
      { format: 'x', skipped: undefined, metadata: { a: [1, null] }, messages, tool_executions: [execution], thinking_content: [] },
      { messages: [], after: 'x' }, { messages: [undefined, 1] }, { format: 'no messages' },
    ]) {
      const slices = await encodeZstdTranscriptInSlices(record, header)
      expect(Buffer.from(slices).equals(Buffer.from(encodeZstdTranscript(record, header)))).toBe(true)
      expect(await decodeTranscriptBufferAsync(slices)).toEqual(decodeTranscriptBuffer(slices))
    }
    let turns = 0
    const timer = setInterval(() => { turns += 1 }, 0), pending = encodeZstdTranscriptInSlices({ messages }, header)
    messages.push('added while saving')
    const saved = decodeTranscriptBuffer(await pending) as { messages: unknown[] }
    clearInterval(timer)
    expect(saved.messages).toHaveLength(6_000)
    expect(turns).toBeGreaterThan(0)
  })

  test('a long chat is written in frames that single-stream readers and the old one-frame format both understand', async () => {
    const header = { v: 1, session_id: 'a1b2c3d4e5f6', key: 'k', agent_id: 'default', cwd: '/', workspace: '/', updated_at: '', generation: 1, event_log_offset: 0, turn_count: 1, message_count: 1, metadata: {} }
    const content = ['plain ', '€ \u2028 😀 ', '"],"messages":[{ \\" ', 'line\nbreak \\\\ '].map(t => t.repeat(4_000))
    const messages = Array.from({ length: 300 }, (_, i) => ({ role: i % 2 ? 'assistant' : 'user', content: `${i} ${content[i % 4]}` }))
    const record = { metadata: { messages: ['not the chat', '\\'], title: 'messages' }, messages, turn_count: 3, after: { messages: [1] } }
    const bytes = await encodeZstdTranscriptInSlices(record, header), dir = mkdtempSync(join(tmpdir(), 'xerxes-zstd-frames-'))
    try {
      await writeFile(join(dir, 'chat.json.zst'), bytes)
      const frames = (await readZstdSkippableHeader(join(dir, 'chat.json.zst')))?.frames ?? []
      expect(frames.length).toBeGreaterThan(2)
      expect(frames.reduce((sum, n) => sum + n, 0)).toBeLessThan(bytes.byteLength)
    } finally { rmSync(dir, { recursive: true, force: true }) }
    expect(await decodeTranscriptBufferAsync(bytes)).toEqual(record)
    expect(decodeTranscriptBuffer(bytes)).toEqual(record)
    expect(JSON.parse(Buffer.from(Bun.zstdDecompressSync(bytes)).toString('utf8'))).toEqual(record)
    for (const text of [JSON.stringify(record), JSON.stringify(record, null, 2)]) {
      expect(await decodeTranscriptBufferAsync(Bun.zstdCompressSync(Buffer.from(text)))).toEqual(record)
      expect(decodeTranscriptBuffer(Buffer.from(text))).toEqual(record)
    }
    expect(() => decodeTranscriptBuffer(bytes.subarray(0, bytes.byteLength - 40))).toThrow()
  })

  test('transcript JSON is accepted and rejected exactly like JSON.parse', () => {
    const outcome = (read: () => unknown): string => { try { return JSON.stringify(read()) } catch { return 'rejected' } }
    for (const text of [
      '{"messages":[]}', '{"messages":[ ]}', '{"messages":[1,2]}', '{"messages":[1,]}', '{"messages":[,1]}', '{"messages":[1 2]}', '{"messages":[1}',
      '{"messages":[{"a":[1,{"b":"]"}]}],"x":1}', '{"messages":[1],"messages":[2]}', '{"messages":null}', '{"messages":{"a":1}}', '{"a":{"messages":[1]}}',
      '{"a":"messages","messages":["\\\\"]}', '{"messages":[1]', '{"messages":["a]}', '{"messages":[1]} x', '[]', '1', '', '{"mess\\u0061ges":[1]}',
    ]) expect([text, outcome(() => decodeTranscriptBuffer(Buffer.from(text)))]).toEqual([text, outcome(() => JSON.parse(text))])
  })

  test('older history stays reachable when a chat archives again after its archive was compressed', async () => {
    const home = mkdtempSync(join(tmpdir(), 'xerxes-archive-parts-')), sessions = join(home, 'sessions')
    try {
      await mkdir(sessions, { recursive: true })
      const path = join(sessions, 'a1b2c3d4e5f6.precompact.jsonl'), turn = (n: number) => [{ role: 'user', content: `ask ${n}` }, { role: 'assistant', content: `answer ${n} `.repeat(900) }]
      const line = (n: number) => `${JSON.stringify({ archived_at: `2026-10-0${n}T00:00:00.000Z`, messages: turn(n) })}\n`
      const all = [...turn(1), ...turn(2), ...turn(3)]
      await writeFile(path, line(1))
      expect((await runStorageHygiene({ homeDir: home })).precompactCompressed).toBe(1)
      await writeFile(path, line(2) + line(3))
      expect((await new ArchiveHistory().archived(path))?.messages).toEqual(all)
      const plain = await readFile(path)
      expect((await runStorageHygiene({ homeDir: home })).precompactCompressed).toBe(1)
      expect(await stat(path).catch(() => null)).toBeNull()
      expect((await new ArchiveHistory().archived(path))?.messages).toEqual(all)
      // A pass that stopped before removing the plain file leaves both; nothing shows twice, even after the next pass.
      await writeFile(path, plain)
      expect((await new ArchiveHistory().archived(path))?.messages).toEqual(all)
      await runStorageHygiene({ homeDir: home })
      expect((await new ArchiveHistory().archived(path))?.messages).toEqual(all)
      const whole = await readFile(`${path}.zst`), warnings: string[] = []
      await writeFile(`${path}.zst`, whole.subarray(0, 60))
      await expect(new ArchiveHistory().archived(path)).rejects.toThrow('damaged')
      await writeFile(`${path}.zst`, Buffer.concat([whole.subarray(0, 40), Buffer.alloc(whole.byteLength - 40, 7)]))
      await expect(new ArchiveHistory().archived(path)).rejects.toThrow()
      const cut = Buffer.from(line(1) + line(2)), half = Bun.zstdCompressSync(cut.subarray(0, line(1).length + 50))
      await writeFile(`${path}.zst`, half)
      expect((await new ArchiveHistory(w => { warnings.push(w) }).archived(path))?.messages).toEqual(turn(1))
      expect(warnings.join()).toContain('skipped 1 unreadable record')
    } finally { rmSync(home, { recursive: true, force: true }) }
  })

  test('writes Zstd-3 framed .json.zst with O(1) skippable header, lossless dedup, and 5x+ shrinkage', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'xerxes-zstd-store-'))
    try {
      const saveModes: Array<'missing' | 'header' | 'full'> = []
      const store = new DaemonTranscriptStore({
        directory: dir,
        currentProjectDirectory: dir,
        compressSnapshots: true,
        reclaimCoveredJournal: true,
        onSaveReadMode: mode => { saveModes.push(mode) },
      })

      const sessionId = 'a1b2c3d4e5f6'
      const sampleCode = Array.from({ length: 80 }, (_, idx) =>
        `export function handler_${idx}(input: string): string { return input.trim().toLowerCase() + "_${idx}"; }`,
      ).join('\n')

      const messages: Record<string, unknown>[] = []
      const toolExecutions: Record<string, unknown>[] = []
      const thinkingContent: string[] = []
      for (let i = 0; i < 15; i += 1) {
        const callId = `call_${i}`
        const args = JSON.stringify({ file_path: `src/module_${i}.ts`, start_line: 1, end_line: 80 })
        const thinking = `Analyzing module_${i}.ts structure and checking invariants across callers (${i}).`
        thinkingContent.push(thinking)
        messages.push({ role: 'user', content: `Inspect module ${i}` })
        messages.push({
          role: 'assistant',
          content: '',
          thinking,
          tool_calls: [{ id: callId, type: 'function', function: { name: 'ReadFile', arguments: args } }],
        })
        messages.push({ role: 'tool', tool_call_id: callId, content: sampleCode })
        messages.push({ role: 'assistant', content: `Reviewed module_${i}.ts successfully.` })
        toolExecutions.push({
          tool_call_id: callId,
          name: 'ReadFile',
          inputs: { file_path: `src/module_${i}.ts`, start_line: 1, end_line: 80 },
          result: sampleCode,
          permitted: true,
        })
      }

      // Append crash journal entries first to verify reclamation after covered save.
      await store.appendMessage(sessionId, messages[0]!, 0)
      await store.appendMessage(sessionId, messages[1]!, 1)
      expect((await stat(store.journalPathFor(sessionId))).size).toBeGreaterThan(0)

      const transcript = normalizeDaemonTranscript({
        session_id: sessionId,
        key: sessionId,
        cwd: dir,
        turn_count: 15,
        messages,
        thinking_content: thinkingContent,
        tool_executions: toolExecutions,
        metadata: { title: 'Big refactor session', model: 'gemini-4-neon' },
      }, { currentProjectDirectory: dir, requestedSessionKey: sessionId })
      if (!transcript) throw new Error('expected normalized transcript')

      let gen = 0
      await store.save(transcript, {
        mode: 'rewrite',
        expectedGeneration: 0,
        coversEventLog: true,
        onSavedGeneration: next => { gen = next },
      })
      expect(gen).toBe(1)

      // 1. Stored as .json.zst (not .json), and covered .jsonl journal was reclaimed!
      const zstInfo = await stat(store.zstdPathFor(sessionId))
      const rawJsonBytes = Buffer.byteLength(JSON.stringify({ messages, toolExecutions, thinkingContent }, null, 2), 'utf8')
      expect(zstInfo.size * 5).toBeLessThan(rawJsonBytes)
      expect(await stat(store.pathFor(sessionId)).catch(() => null)).toBeNull()
      expect(await stat(store.journalPathFor(sessionId)).catch(() => null)).toBeNull()

      // 2. O(1) skippable header read without decompression.
      const skippable = await readZstdSkippableHeader(store.zstdPathFor(sessionId))
      expect(skippable).toMatchObject({
        session_id: sessionId,
        generation: 1,
        turn_count: 15,
        message_count: messages.length,
      })
      const headerRes = await store.readHeader(sessionId)
      expect(headerRes.kind).toBe('header')
      if (headerRes.kind === 'header') {
        expect(headerRes.header.metadata.title).toBe('Big refactor session')
        expect(headerRes.header.turnCount).toBe(15)
      }

      // 3. Second save uses header-only CAS fast path (zero full-file decompression!).
      await store.save({ ...transcript, turnCount: 16 }, {
        mode: 'append',
        expectedGeneration: 1,
        expectedMessageCount: messages.length,
        onSavedGeneration: next => { gen = next },
      })
      expect(gen).toBe(2)
      expect(saveModes).toEqual(['missing', 'header'])

      // 4. Full load transparently rehydrates deduplicated tool_executions & thinking_content.
      const loaded = await store.load(sessionId)
      expect(loaded).toBeDefined()
      expect(loaded?.turnCount).toBe(16)
      expect(loaded?.messages.length).toBe(messages.length)
      expect(loaded?.thinkingContent).toEqual(thinkingContent)
      expect((loaded?.toolExecutions[0] as Record<string, unknown>)?.result).toBe(sampleCode)
      expect((loaded?.toolExecutions[0] as Record<string, unknown>)?.inputs).toEqual({
        file_path: 'src/module_0.ts',
        start_line: 1,
        end_line: 80,
      })

      // 5. listEntries enumerates .json.zst seamlessly.
      const entries = await store.listEntries()
      expect(entries.map(e => e.sessionId)).toEqual([sessionId])

      // 6. remove() deletes .json.zst AND precompact archives.
      const precompact = join(dir, `${sessionId}.precompact.jsonl.zst`)
      await writeFile(precompact, Buffer.from('test'))
      expect(await store.remove(sessionId)).toBe(true)
      expect(await stat(store.zstdPathFor(sessionId)).catch(() => null)).toBeNull()
      expect(await stat(precompact).catch(() => null)).toBeNull()
    } finally {
      rmSync(dir, { recursive: true, force: true })
    }
  })

  test('runStorageHygiene compacts legacy .json, reclaims covered .jsonl, compresses .precompact.jsonl, and prunes stale swap/logs/orphans', async () => {
    const home = mkdtempSync(join(tmpdir(), 'xerxes-hygiene-'))
    try {
      const sessionsDir = join(home, 'sessions')
      const swapDir = join(home, 'swap')
      const logsDir = join(home, 'daemon', 'logs')
      const orphanToolDir = join(home, 'tool-results', 'deadbeefcafe')
      await mkdir(sessionsDir, { recursive: true })
      await mkdir(swapDir, { recursive: true })
      await mkdir(logsDir, { recursive: true })
      await mkdir(orphanToolDir, { recursive: true })

      // Legacy plain store writes `.json` + `.jsonl` + `.precompact.jsonl`.
      const legacyStore = new DaemonTranscriptStore({ directory: sessionsDir, currentProjectDirectory: home })
      const sid = '112233445566'
      const bigBody = 'repeated log line for compression benchmark\n'.repeat(500)
      await legacyStore.appendMessage(sid, { role: 'user', content: bigBody }, 0)
      const transcript = normalizeDaemonTranscript({
        session_id: sid,
        key: sid,
        cwd: home,
        turn_count: 1,
        messages: [
          { role: 'user', content: bigBody },
          { role: 'assistant', content: bigBody },
        ],
        metadata: { title: 'Legacy session' },
      }, { currentProjectDirectory: home, requestedSessionKey: sid })
      if (!transcript) throw new Error('expected normalized legacy transcript')
      await legacyStore.save(transcript, { mode: 'rewrite', expectedGeneration: 0, coversEventLog: true })

      const precompactPath = join(sessionsDir, `${sid}.precompact.jsonl`)
      const precompactLine = JSON.stringify({
        archived_at: new Date().toISOString(),
        messages: [{ role: 'user', content: bigBody }, { role: 'assistant', content: bigBody }],
        model: 'test',
        reason: 'auto',
        tokens_before: 1000,
        tokens_after: 100,
      }) + '\n'
      await writeFile(precompactPath, precompactLine, 'utf8')

      // Stale swap .vsix files (4 -> keep 2)
      for (let i = 0; i < 4; i += 1) {
        const p = join(swapDir, `xerxes-0.8.${i}.vsix`)
        await writeFile(p, Buffer.alloc(8192, i))
        const t = new Date(Date.now() - (4 - i) * 86400_000)
        utimesSync(p, t, t)
      }
      // Old daemon log (>14 days)
      const oldLog = join(logsDir, 'daemon-2026-01-01.jsonl')
      await writeFile(oldLog, 'old log\n'.repeat(200))
      const oldTime = new Date(Date.now() - 30 * 86400_000)
      utimesSync(oldLog, oldTime, oldTime)
      // Old orphan tool-results dir
      await writeFile(join(orphanToolDir, 'out.json'), bigBody)
      utimesSync(orphanToolDir, oldTime, oldTime)

      const report = await runStorageHygiene({ homeDir: home })
      expect(report.transcriptsCompacted).toBe(1)
      expect(report.precompactCompressed).toBe(1)
      expect(report.swapFilesPruned).toBe(2)
      expect(report.logsPruned).toBe(1)
      expect(report.orphanToolResultDirsPruned).toBe(1)
      expect(report.bytesSaved).toBeGreaterThan(20_000)

      // Legacy `.json` and `.jsonl` gone; `.json.zst` loads identically!
      expect(await stat(legacyStore.pathFor(sid)).catch(() => null)).toBeNull()
      expect(await stat(legacyStore.journalPathFor(sid)).catch(() => null)).toBeNull()
      const reloaded = await legacyStore.load(sid)
      expect(reloaded?.messages.length).toBe(2)
      expect(reloaded?.messages[0]?.content).toBe(bigBody)

      // Compressed `.precompact.jsonl.zst` is transparently readable by ArchiveHistory!
      expect(await stat(precompactPath).catch(() => null)).toBeNull()
      expect((await stat(`${precompactPath}.zst`)).size).toBeLessThan(precompactLine.length / 4)
      const archiveHistory = new ArchiveHistory()
      const archived = await archiveHistory.archived(precompactPath)
      expect(archived?.messages.length).toBe(2)
      expect(archived?.messages[0]?.content).toBe(bigBody)

      // Verify exact contents of zst file can even be decompressed cleanly.
      const zstBytes = await readFile(`${precompactPath}.zst`)
      expect(Buffer.from(Bun.zstdDecompressSync(zstBytes)).toString('utf8')).toBe(precompactLine)
    } finally {
      rmSync(home, { recursive: true, force: true })
    }
  })
})
