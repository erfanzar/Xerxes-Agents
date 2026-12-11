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
import { readZstdSkippableHeader } from '../src/session/zstdTranscriptCodec.js'

describe('Zstd-3 transcript storage, journal reclamation, and hygiene', () => {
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
