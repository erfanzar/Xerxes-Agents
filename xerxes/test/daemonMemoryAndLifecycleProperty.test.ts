// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'
import { Database } from 'bun:sqlite'
import { mkdtemp, rm, stat } from 'node:fs/promises'
import { connect } from 'node:net'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { isBuildScopedDaemonSocket, parseBuildScopedDaemonSocket } from '../src/daemon/paths.js'
import { InMemoryDaemonRuntime } from '../src/daemon/runtime.js'
import { DaemonServer } from '../src/daemon/server.js'
import { RunHistory } from '../src/runtime/runHistory.js'
import {
  compactPersistedToolExecution,
  DaemonTranscriptStore,
  MAX_PERSISTED_EXEC_CONTENT_BLOCKS,
  MAX_PERSISTED_EXEC_DIFF_TEXT_BYTES,
  MAX_PERSISTED_EXEC_DIFFS,
  MAX_PERSISTED_EXEC_INPUTS_BYTES,
  MAX_PERSISTED_EXEC_RESULT_BYTES,
} from '../src/session/daemonTranscript.js'
import { createGoal } from '../src/runtime/goalDomain.js'
import { collabState, enqueueSteer } from '../src/daemon/collaboration.js'
import {
  reapSupersededBuildScopedDaemons,
  type BunDaemonLaunch,
} from '../src/ui/gatewayClient.js'

/** Deterministic xorshift32 PRNG for reproducible property tests. */
function makeRng(seed: number): () => number {
  let state = seed >>> 0 || 1
  return () => {
    state ^= state << 13
    state ^= state >>> 17
    state ^= state << 5
    return (state >>> 0) / 0x100000000
  }
}

function randInt(rng: () => number, min: number, max: number): number {
  return min + Math.floor(rng() * (max - min + 1))
}

function randHex(rng: () => number, len: number): string {
  const chars = '0123456789abcdef'
  let out = ''
  for (let i = 0; i < len; i += 1) out += chars[Math.floor(rng() * 16)]!
  return out
}

function randTag(rng: () => number, len: number): string {
  const chars = '0123456789abcdefABCDEF_-'
  let out = ''
  for (let i = 0; i < len; i += 1) out += chars[Math.floor(rng() * chars.length)]!
  return out
}

describe('daemon memory, storage & process lifecycle property invariants', () => {
  test('Property 1: build-scoped daemon socket classifier distinguishes global vs fallback across 200 paths', () => {
    const rng = makeRng(0x5a17_0001)
    for (let i = 0; i < 200; i += 1) {
      const digest = `global-${randHex(rng, 16)}`
      const tag = randTag(rng, randInt(rng, 1, 16))

      // Primary global sockets must NEVER be treated as build-scoped (they must not auto-exit).
      const posixGlobal = `/Users/tester/.xerxes/daemon/${digest}.sock`
      const winGlobal = `\\\\.\\pipe\\xerxes-daemon-${digest}`
      expect(isBuildScopedDaemonSocket(posixGlobal)).toBe(false)
      expect(parseBuildScopedDaemonSocket(posixGlobal)).toBeUndefined()
      expect(isBuildScopedDaemonSocket(winGlobal)).toBe(false)
      expect(parseBuildScopedDaemonSocket(winGlobal)).toBeUndefined()

      // Build-scoped fallback sockets MUST always parse back exact (globalDigest, buildTag).
      const posixScoped = `/Users/tester/.xerxes/daemon/${digest}-${tag}.sock`
      const winScoped = `\\\\.\\pipe\\xerxes-daemon-${digest}-${tag}`
      expect(isBuildScopedDaemonSocket(posixScoped)).toBe(true)
      expect(parseBuildScopedDaemonSocket(posixScoped)).toEqual({ globalDigest: digest, buildTag: tag })
      expect(isBuildScopedDaemonSocket(winScoped)).toBe(true)
      expect(parseBuildScopedDaemonSocket(winScoped)).toEqual({ globalDigest: digest, buildTag: tag })

      // Custom/project sockets must never misclassify.
      expect(isBuildScopedDaemonSocket(`/tmp/custom-${randHex(rng, 8)}.sock`)).toBe(false)
      expect(isBuildScopedDaemonSocket('')).toBe(false)
    }
  })

  test('Property 2: reapSupersededBuildScopedDaemons reaps only same-install superseded siblings and cleans dead files across 80 topologies', async () => {
    const rng = makeRng(0x5a17_0002)
    const launch: BunDaemonLaunch = {
      binary: '/Users/tester/.bun/bin/bun',
      entryPath: '/Users/tester/Xerxes-Agents/xerxes/src/cli.ts',
      args: [
        '/Users/tester/Xerxes-Agents/xerxes/src/cli.ts',
        'daemon',
        '--project-dir',
        '/Users/tester/Xerxes-Agents',
        '--socket',
        '/Users/tester/.xerxes/daemon/global-0000000000000000-00000000.sock',
        '--pid-file',
        '/Users/tester/.xerxes/daemon/global-0000000000000000-00000000.pid',
      ],
    }
    const daemonDir = '/Users/tester/.xerxes/daemon'

    for (let trial = 0; trial < 80; trial += 1) {
      const digest = `global-${randHex(rng, 16)}`
      const foreignDigest = `global-${randHex(rng, 16)}`
      const targetTag = randHex(rng, 8)
      const targetPidPath = join(daemonDir, `${digest}-${targetTag}.pid`)
      const targetSocketPath = join(daemonDir, `${digest}-${targetTag}.sock`)

      const entries: string[] = [
        `${digest}.pid`,
        `${digest}.sock`,
        `${digest}-${targetTag}.pid`,
        `${digest}-${targetTag}.sock`,
        `${foreignDigest}-${randHex(rng, 8)}.pid`,
        `${foreignDigest}-${randHex(rng, 8)}.sock`,
      ]

      const pidMap = new Map<string, number>()
      const alivePids = new Set<number>()
      const commandMap = new Map<number, string>()
      const idleReply = new Map<string, boolean>()

      const expectedReapedPids = new Set<number>()
      const expectedSkippedPids = new Set<number>()
      const expectedCleanedFiles = new Set<string>()
      const seenTags = new Set<string>([targetTag])

      const siblingCount = randInt(rng, 1, 10)
      let nextPid = 10_000 + trial * 100
      for (let s = 0; s < siblingCount; s += 1) {
        const tag = randHex(rng, 8)
        if (seenTags.has(tag)) continue
        seenTags.add(tag)

        const pidFile = `${digest}-${tag}.pid`
        const sockFile = `${digest}-${tag}.sock`
        const pidPath = join(daemonDir, pidFile)
        const sockPath = join(daemonDir, sockFile)
        const kind = randInt(rng, 0, 3)

        if (kind === 0) {
          // Dead sibling with stale files
          entries.push(pidFile, sockFile)
          pidMap.set(pidPath, nextPid++)
          expectedCleanedFiles.add(pidPath)
          expectedCleanedFiles.add(sockPath)
        } else if (kind === 1) {
          // Live superseded same-install IDLE sibling -> must be reaped
          const pid = nextPid++
          entries.push(pidFile, sockFile)
          pidMap.set(pidPath, pid)
          alivePids.add(pid)
          commandMap.set(pid, `bun /Users/tester/Xerxes-Agents/xerxes/src/cli.ts daemon --project-dir /Users/tester/Xerxes-Agents --socket ${sockPath} --pid-file ${pidPath}`)
          idleReply.set(sockPath, true)
          expectedReapedPids.add(pid)
        } else if (kind === 2) {
          // Live superseded same-install BUSY sibling -> must be asked but not force-killed
          const pid = nextPid++
          entries.push(pidFile, sockFile)
          pidMap.set(pidPath, pid)
          alivePids.add(pid)
          commandMap.set(pid, `bun /Users/tester/Xerxes-Agents/xerxes/dist/cli.js daemon --project-dir /Users/tester/Xerxes-Agents --socket ${sockPath} --pid-file ${pidPath}`)
          idleReply.set(sockPath, false)
          expectedSkippedPids.add(pid)
        } else {
          // Live FOREIGN install (e.g., macOS Desktop app) -> must NEVER be asked to restart
          const pid = nextPid++
          entries.push(pidFile, sockFile)
          pidMap.set(pidPath, pid)
          alivePids.add(pid)
          commandMap.set(pid, `/Applications/Xerxes Agents.app/Contents/Resources/bun /Applications/Xerxes Agents.app/Contents/Resources/runtime/cli.js daemon --project-dir /Users/tester/Xerxes-Agents --socket ${sockPath} --pid-file ${pidPath}`)
          expectedSkippedPids.add(pid)
        }
      }

      const removed: string[] = []
      const requestedSockets: string[] = []
      const res = await reapSupersededBuildScopedDaemons({
        daemonDir,
        launch,
        platform: 'darwin',
        targetPidPath,
        targetSocketPath,
        listDir: () => entries,
        readPid: p => pidMap.get(p),
        isAlive: pid => alivePids.has(pid),
        probeCommand: async pid => commandMap.get(pid) ?? '',
        removeFile: filePath => { removed.push(filePath) },
        requestRestartIfIdle: async sockPath => {
          requestedSockets.push(sockPath)
          return idleReply.get(sockPath) === true
        },
      })

      // Never touch primary global, target tag, or foreign home digest
      expect(removed).not.toContain(join(daemonDir, `${digest}.pid`))
      expect(removed).not.toContain(join(daemonDir, `${digest}.sock`))
      expect(removed).not.toContain(targetPidPath)
      expect(removed).not.toContain(targetSocketPath)
      expect(requestedSockets).not.toContain(join(daemonDir, `${digest}.sock`))
      expect(requestedSockets).not.toContain(targetSocketPath)

      expect(new Set(res.cleanedFiles)).toEqual(expectedCleanedFiles)
      expect(new Set(res.requestedShutdown)).toEqual(expectedReapedPids)
      expect(new Set(res.skippedBusyOrForeign)).toEqual(expectedSkippedPids)
    }
  })

  test('Property 3: DaemonServer idleExitMs holds alive while connected and exits cleanly once idle', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'xerxes-idle-exit-'))
    const socketPath = join(dir, 'global-0123456789abcdef-deadbeef.sock')
    const pidPath = join(dir, 'global-0123456789abcdef-deadbeef.pid')
    let shutdownCalls = 0
    const runtime = new InMemoryDaemonRuntime(undefined, {
      currentProjectDirectory: dir,
      sessionDirectory: join(dir, 'sessions'),
    })
    const server = new DaemonServer({
      socketPath,
      pidPath,
      runtime,
      idleExitMs: 90,
      idleCheckIntervalMs: 20,
      onShutdown: async () => {
        shutdownCalls += 1
        await server.stop()
      },
    })
    try {
      await server.start()
      // Connect a client and hold it open longer than idleExitMs -> must stay alive.
      const sock = connect({ path: socketPath })
      await new Promise<void>((res, rej) => {
        sock.once('connect', () => res())
        sock.once('error', rej)
      })
      await Bun.sleep(160)
      expect(shutdownCalls).toBe(0)
      expect(server.isDaemonCompletelyIdle()).toBe(false)

      // Disconnect -> once idle window passes, daemon shuts itself down cleanly.
      sock.destroy()
      const deadline = Date.now() + 2000
      while (shutdownCalls === 0 && Date.now() < deadline) {
        await Bun.sleep(20)
      }
      expect(shutdownCalls).toBe(1)
    } finally {
      await server.stop().catch(() => undefined)
      await runtime.shutdown()
      await rm(dir, { recursive: true, force: true })
    }
  })

  test('Property 4: DaemonTranscriptStore.save uses header-only fast path (0 full reads) on matching generation and falls back on external conflict', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'xerxes-header-save-'))
    const modes: Array<'missing' | 'header' | 'full'> = []
    const store = new DaemonTranscriptStore({
      directory: dir,
      currentProjectDirectory: dir,
      onSaveReadMode: mode => modes.push(mode),
    })
    try {
      const rng = makeRng(0x5a17_0004)
      const sessionId = 'aabbccdd1122'
      const messages: Array<Record<string, unknown>> = [
        { role: 'user', content: 'u0 ' + 'x'.repeat(20_000) },
        { role: 'assistant', content: 'a0 ' + 'y'.repeat(20_000) },
      ]
      let gen = 0

      // Initial save sees missing file.
      await store.save({
        agentId: 'default',
        cwd: dir,
        extra: {},
        format: 'bun-v2',
        generation: gen,
        interactionMode: 'code',
        key: sessionId,
        messages,
        metadata: { title: 'Fast path test' },
        pendingResumeReplays: [],
        planMode: false,
        schemaVersion: undefined,
        sessionId,
        thinkingContent: [],
        toolExecutions: [],
        totalInputTokens: 100,
        totalOutputTokens: 200,
        turnCount: 1,
        updatedAt: new Date().toISOString(),
        workspace: dir,
      }, {
        mode: 'append',
        expectedGeneration: gen,
        expectedMessageCount: 0,
        coversEventLog: true,
        onSavedGeneration: g => { gen = g },
      })
      expect(modes).toEqual(['missing'])
      expect(gen).toBe(1)

      // 25 randomized matching-generation saves (append and rewrite) must ALL use 'header', NEVER 'full'.
      for (let i = 0; i < 25; i += 1) {
        const prevCount = messages.length
        const isRewrite = rng() < 0.25
        if (isRewrite && messages.length > 4) {
          messages.splice(2, 2)
        } else {
          messages.push(
            { role: 'user', content: `u${i} ` + 'a'.repeat(randInt(rng, 100, 4000)) },
            { role: 'assistant', content: `a${i} ` + 'b'.repeat(randInt(rng, 100, 4000)) },
          )
        }
        await store.save({
          agentId: 'default',
          cwd: dir,
          extra: {},
          format: 'bun-v2',
          generation: gen,
          interactionMode: 'code',
          key: sessionId,
          messages,
          metadata: { title: `Round ${i}` },
          pendingResumeReplays: [],
          planMode: false,
          schemaVersion: undefined,
          sessionId,
          thinkingContent: [],
          toolExecutions: [],
          totalInputTokens: 100 + i,
          totalOutputTokens: 200 + i,
          turnCount: 1 + i,
          updatedAt: new Date().toISOString(),
          workspace: dir,
        }, {
          mode: isRewrite ? 'rewrite' : 'append',
          expectedGeneration: gen,
          expectedMessageCount: prevCount,
          coversEventLog: true,
          onSavedGeneration: g => { gen = g },
        })
      }
      expect(modes.slice(1).every(m => m === 'header')).toBe(true)

      // External concurrent writer bumps generation -> save MUST fall back to 'full' and merge cleanly!
      const path = store.pathFor(sessionId)
      const disk = await Bun.file(path).json() as Record<string, unknown>
      const externalExtraMsg = { role: 'user', content: 'from external writer' }
      const externalReply = { role: 'assistant', content: 'external reply' }
      const diskMessages = [...(disk.messages as Array<Record<string, unknown>>), externalExtraMsg, externalReply]
      await Bun.write(path, JSON.stringify({ ...disk, generation: gen + 3, messages: diskMessages }, null, 2))

      const beforeLen = messages.length
      messages.push({ role: 'user', content: 'our suffix' }, { role: 'assistant', content: 'our answer' })
      await store.save({
        agentId: 'default',
        cwd: dir,
        extra: {},
        format: 'bun-v2',
        generation: gen,
        interactionMode: 'code',
        key: sessionId,
        messages,
        metadata: { title: 'Merged' },
        pendingResumeReplays: [],
        planMode: false,
        schemaVersion: undefined,
        sessionId,
        thinkingContent: [],
        toolExecutions: [],
        totalInputTokens: 500,
        totalOutputTokens: 600,
        turnCount: 30,
        updatedAt: new Date().toISOString(),
        workspace: dir,
      }, {
        mode: 'append',
        expectedGeneration: gen,
        expectedMessageCount: beforeLen,
        coversEventLog: true,
        onSavedGeneration: g => { gen = g },
      })
      expect(modes[modes.length - 1]).toBe('full')
      const reloaded = await store.load(sessionId)
      expect(reloaded?.messages.length).toBe(diskMessages.length + 2)
    } finally {
      await rm(dir, { recursive: true, force: true })
    }
  })

  test('Property 5: flushSessions skips untouched idle sessions (0 rewrites) and persists every mutation across 40 rounds', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'xerxes-dirty-flush-'))
    let saveCalls = 0
    const store = new DaemonTranscriptStore({
      directory: join(dir, 'sessions'),
      currentProjectDirectory: dir,
      onSaveReadMode: () => { saveCalls += 1 },
    })
    const runtime = new InMemoryDaemonRuntime(undefined, {
      currentProjectDirectory: dir,
      transcriptStore: store,
    })
    try {
      const rng = makeRng(0x5a17_0005)
      const keys = ['s-alpha', 's-beta', 's-gamma', 's-delta']
      const sessions = []
      for (const k of keys) {
        const s = await runtime.openSession(k)
        s.messages.push(
          { role: 'user', content: `hello ${k}` },
          { role: 'assistant', content: `world ${k}` },
        )
        s.turnCount = 1
        sessions.push(s)
      }

      // First flush saves all 4 dirty sessions.
      await runtime.flushSessions()
      expect(saveCalls).toBe(4)

      // 10 consecutive redundant flushes with zero changes -> ZERO disk writes!
      const mtimesBefore = await Promise.all(sessions.map(async s => (await stat(store.pathFor(s.id))).mtimeMs))
      for (let i = 0; i < 10; i += 1) {
        await runtime.flushSessions()
      }
      expect(saveCalls).toBe(4)
      const mtimesAfter = await Promise.all(sessions.map(async s => (await stat(store.pathFor(s.id))).mtimeMs))
      expect(mtimesAfter).toEqual(mtimesBefore)

      // 40 randomized single-session mutations -> ONLY that 1 session writes (never the 3 untouched ones!).
      for (let round = 0; round < 40; round += 1) {
        const idx = randInt(rng, 0, sessions.length - 1)
        const target = sessions[idx]!
        const mutationKind = round % 7
        if (mutationKind === 0) {
          target.messages.push({ role: 'user', content: `m${round}` }, { role: 'assistant', content: `r${round}` })
          target.turnCount += 1
        } else if (mutationKind === 1) {
          target.metadata.title = `Title ${round}`
        } else if (mutationKind === 2) {
          target.model = `model-${round}`
        } else if (mutationKind === 3) {
          target.reasoningEffort = target.reasoningEffort === 'high' ? 'low' : 'high'
        } else if (mutationKind === 4) {
          target.toolExecutions.push({ toolCallId: `tc-${round}`, name: 'read_file', result: `ok-${round}` })
        } else if (mutationKind === 5) {
          target.extra.custom_flag = round
        } else {
          // Mutate last message in place
          const last = target.messages[target.messages.length - 1] as { content?: unknown }
          last.content = `${String(last.content ?? '')}!`
        }

        const before = saveCalls
        const gensBefore = sessions.map(s => s.transcriptGeneration ?? 0)
        await runtime.flushSessions()
        expect(saveCalls).toBe(before + 1)
        for (let j = 0; j < sessions.length; j += 1) {
          expect(sessions[j]!.transcriptGeneration ?? 0).toBe(j === idx ? gensBefore[j]! + 1 : gensBefore[j]!)
        }
      }

      // Targeted single-session flush only writes the requested session even if another is dirty.
      sessions[0]!.metadata.title = 'Only zero'
      sessions[1]!.metadata.title = 'Dirty one waiting'
      const beforeTargeted = saveCalls
      await runtime.flushSessions('append', undefined, sessions[0]!.sessionKey)
      expect(saveCalls).toBe(beforeTargeted + 1)
      expect((await store.load(sessions[0]!.id))?.metadata.title).toBe('Only zero')
      expect((await store.load(sessions[1]!.id))?.metadata.title).not.toBe('Dirty one waiting')
    } finally {
      await runtime.shutdown()
      await rm(dir, { recursive: true, force: true })
    }
  })

  test('Property 6: compactPersistedToolExecution strictly bounds size, deduplicates diff/diffs, preserves edit hunks, and is idempotent across 120 cases', () => {
    const rng = makeRng(0x5a17_0006)
    const MAX_TOTAL_COMPACT_BYTES = 256 * 1024

    for (let i = 0; i < 120; i += 1) {
      const mode = i % 4
      let exec: Record<string, unknown>

      if (mode === 0) {
        // Huge 600 KB file with a 2-line edit in the middle, duplicated in both `diff` and `diffs: [diff]`.
        const prefixLines = Array.from({ length: 1500 }, (_, n) => `const unchangedBefore_${n} = "${'a'.repeat(180)}"`).join('\n')
        const suffixLines = Array.from({ length: 1500 }, (_, n) => `const unchangedAfter_${n} = "${'b'.repeat(180)}"`).join('\n')
        const markerOld = `const TARGET_LINE_${i} = "OLD_VALUE_${i}"`
        const markerNew = `const TARGET_LINE_${i} = "NEW_VALUE_${i}"`
        const rawDiff = {
          path: `src/big_${i}.ts`,
          old_text: `${prefixLines}\n${markerOld}\n${suffixLines}`,
          new_text: `${prefixLines}\n${markerNew}\n${suffixLines}`,
        }
        exec = {
          toolCallId: `edit-${i}`,
          name: 'edit_file',
          inputs: { path: rawDiff.path },
          result: 'ok',
          diff: rawDiff,
          diffs: [rawDiff],
        }
        const compact = compactPersistedToolExecution(exec) as Record<string, unknown>
        // Exact 2x duplication must be eliminated.
        expect(compact.diffs).toBeUndefined()
        expect(compact.diff).toBeDefined()
        // Actual changed hunk must survive prefix/suffix trimming!
        const cDiff = compact.diff as Record<string, unknown>
        expect(String(cDiff.old_text)).toContain(markerOld)
        expect(String(cDiff.new_text)).toContain(markerNew)
        expect(Buffer.byteLength(String(cDiff.old_text), 'utf8')).toBeLessThanOrEqual(MAX_PERSISTED_EXEC_DIFF_TEXT_BYTES)
        expect(Buffer.byteLength(String(cDiff.new_text), 'utf8')).toBeLessThanOrEqual(MAX_PERSISTED_EXEC_DIFF_TEXT_BYTES)
        expect(Buffer.byteLength(JSON.stringify(compact), 'utf8')).toBeLessThan(MAX_TOTAL_COMPACT_BYTES)
        // Idempotent
        expect(compactPersistedToolExecution(compact)).toEqual(compact)
      } else if (mode === 1) {
        // Multi-file diff with 15 huge diffs + huge result + huge base64 content blocks + huge inputs
        const diffs = Array.from({ length: randInt(rng, 2, 15) }, (_, k) => ({
          path: `src/file_${k}.ts`,
          before: 'x'.repeat(randInt(rng, 20_000, 80_000)),
          after: 'y'.repeat(randInt(rng, 20_000, 80_000)),
        }))
        const blocks = Array.from({ length: randInt(rng, 1, 24) }, (_, k) => ({
          type: 'image',
          data: `data:image/png;base64,${'A'.repeat(randInt(rng, 20_000, 60_000))}`,
          text: `block_${k}_${'z'.repeat(randInt(rng, 100, 30_000))}`,
        }))
        exec = {
          toolCallId: `multi-${i}`,
          name: 'apply_patch',
          inputs: { payload: 'p'.repeat(randInt(rng, 70_000, 120_000)) },
          result: 'r'.repeat(randInt(rng, 70_000, 120_000)),
          diff: diffs[0],
          diffs,
          content_blocks: blocks,
        }
        const compact = compactPersistedToolExecution(exec) as Record<string, unknown>
        // Multi-file diff drops duplicate `diff` when identical to `diffs[0]` and caps count <= 8
        expect(compact.diff).toBeUndefined()
        expect(Array.isArray(compact.diffs)).toBe(true)
        expect((compact.diffs as unknown[]).length).toBeLessThanOrEqual(MAX_PERSISTED_EXEC_DIFFS)
        expect((compact.content_blocks as unknown[]).length).toBeLessThanOrEqual(MAX_PERSISTED_EXEC_CONTENT_BLOCKS)
        expect(Buffer.byteLength(String(compact.result), 'utf8')).toBeLessThanOrEqual(MAX_PERSISTED_EXEC_RESULT_BYTES)
        expect(Buffer.byteLength(JSON.stringify(compact.inputs), 'utf8')).toBeLessThanOrEqual(MAX_PERSISTED_EXEC_INPUTS_BYTES)
        expect(Buffer.byteLength(JSON.stringify(compact), 'utf8')).toBeLessThan(MAX_TOTAL_COMPACT_BYTES)
        expect(compactPersistedToolExecution(compact)).toEqual(compact)
      } else if (mode === 2) {
        // Small normal diff must pass through losslessly (minus redundant 1-element diffs copy)
        const smallDiff = { path: 'a.ts', old_text: 'const a = 1\n', new_text: 'const a = 2\n' }
        exec = {
          toolCallId: `small-${i}`,
          name: 'edit_file',
          inputs: { path: 'a.ts' },
          result: 'updated',
          diff: smallDiff,
        }
        const compact = compactPersistedToolExecution(exec) as Record<string, unknown>
        expect(compact.diff).toEqual(smallDiff)
        expect(compact.result).toBe('updated')
        expect(compactPersistedToolExecution(compact)).toEqual(compact)
      } else {
        // Single diff provided only inside `diffs: [d]` normalizes to `diff` without duplicating
        const onlyDiff = { path: 'b.ts', old_text: 'old', new_text: 'new' }
        exec = {
          toolCallId: `single-arr-${i}`,
          name: 'edit_file',
          diffs: [onlyDiff],
        }
        const compact = compactPersistedToolExecution(exec) as Record<string, unknown>
        expect(compact.diff).toEqual(onlyDiff)
        expect(compact.diffs).toBeUndefined()
        expect(compactPersistedToolExecution(compact)).toEqual(compact)
      }
    }
  })

  test('Property 7: native streaming bounds toolExecutions (<=200) and thinkingContent (<=32) in RAM while preserving exact text', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'xerxes-stream-cap-'))
    const runtime = new InMemoryDaemonRuntime({
      async *run() {
        for (let i = 0; i < 250; i += 1) {
          yield { type: 'text_part', payload: { text: `t${i} ` } }
          yield { type: 'think_part', payload: { think: `thought-${i}` } }
          yield {
            type: 'tool_result',
            payload: {
              toolCallId: `call-${i}`,
              name: 'edit_file',
              result: 'R'.repeat(80_000),
              diff: { path: `f${i}.ts`, old_text: 'A'.repeat(40_000), new_text: 'B'.repeat(40_000) },
              diffs: [{ path: `f${i}.ts`, old_text: 'A'.repeat(40_000), new_text: 'B'.repeat(40_000) }],
            },
          }
        }
      },
    }, {
      currentProjectDirectory: dir,
      sessionDirectory: join(dir, 'sessions'),
    })
    try {
      await runtime.openSession('stream-cap')
      const receivedText: string[] = []
      let midTurnAssistant = ''
      await runtime.submitTurn('stream-cap', 'go', ev => {
        if (ev.type === 'text_part' && typeof ev.payload.text === 'string') {
          receivedText.push(ev.payload.text)
          midTurnAssistant = runtime.sessionStatus('stream-cap')?.inflightAssistant ?? ''
        }
      })
      const session = runtime.sessionStatus('stream-cap')!
      expect(receivedText.length).toBe(250)
      expect(midTurnAssistant).toBe(receivedText.join(''))
      expect(session.toolExecutions.length).toBeLessThanOrEqual(200)
      expect(session.thinkingContent.length).toBeLessThanOrEqual(32)
      for (const ex of session.toolExecutions) {
        const rec = ex as Record<string, unknown>
        expect(rec.diffs).toBeUndefined()
        expect(Buffer.byteLength(String(rec.result ?? ''), 'utf8')).toBeLessThanOrEqual(MAX_PERSISTED_EXEC_RESULT_BYTES)
      }
    } finally {
      await runtime.shutdown()
      await rm(dir, { recursive: true, force: true })
    }
  })

  test('Property 8: DaemonServer.evictIdleSessions evicts only unattached expired idle sessions and preserves every persisted byte', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'xerxes-idle-evict-'))
    const socketPath = join(dir, 'daemon.sock')
    const pidPath = join(dir, 'daemon.pid')
    const store = new DaemonTranscriptStore({ directory: join(dir, 'sessions'), currentProjectDirectory: dir })
    const runtime = new InMemoryDaemonRuntime(undefined, {
      currentProjectDirectory: dir,
      transcriptStore: store,
    })
    const server = new DaemonServer({
      socketPath,
      pidPath,
      runtime,
      idleSessionEvictMs: 1_000,
    })
    try {
      const now = 1_000_000

      // 1. Expired idle unattached session -> MUST flush & evict
      const expired = await runtime.openSession('idle-expired')
      expired.messages.push({ role: 'user', content: 'old question' }, { role: 'assistant', content: 'old answer' })
      expired.turnCount = 1
      expired.lastActive = now - 5_000

      // 2. Recently active unattached session -> MUST stay resident
      const recent = await runtime.openSession('idle-recent')
      recent.messages.push({ role: 'user', content: 'fresh' }, { role: 'assistant', content: 'reply' })
      recent.turnCount = 1
      recent.lastActive = now - 200

      // 3. Armed active goal session (even if old) -> MUST NOT evict
      const goalSession = await runtime.openSession('armed-goal')
      goalSession.messages.push({ role: 'user', content: 'g' }, { role: 'assistant', content: 'a' })
      goalSession.turnCount = 1
      createGoal(goalSession.metadata, goalSession.id, {
        objective: 'Keep running',
        criteria: [{ id: 'c1', description: 'finish work' }],
      }, now - 10_000)
      goalSession.lastActive = now - 10_000

      // 4. Queued steer session (even if old) -> MUST NOT evict
      const steerSession = await runtime.openSession('queued-steer')
      steerSession.messages.push({ role: 'user', content: 's' }, { role: 'assistant', content: 'a' })
      steerSession.turnCount = 1
      enqueueSteer(collabState(steerSession.metadata), {
        text: 'follow up',
        image_count: 0,
        display_name: 'Tester',
        principal_id: 'local',
      })
      steerSession.lastActive = now - 10_000

      const evictedCount = await server.evictIdleSessions(now)
      expect(evictedCount).toBe(1)

      const remainingKeys = new Set(runtime.listSessions().map(s => s.sessionKey))
      expect(remainingKeys.has('idle-expired')).toBe(false)
      expect(remainingKeys.has('idle-recent')).toBe(true)
      expect(remainingKeys.has('armed-goal')).toBe(true)
      expect(remainingKeys.has('queued-steer')).toBe(true)

      // Evicted session was flushed safely and reloads identically from disk.
      const reloaded = await runtime.openSession(expired.id, undefined, { resume: true })
      expect(reloaded.messages.map(m => m.content)).toEqual(['old question', 'old answer'])
    } finally {
      await server.stop().catch(() => undefined)
      await runtime.shutdown()
      await rm(dir, { recursive: true, force: true })
    }
  })

  test('Property 9: RunHistory.pruneCompleted strictly bounds completed runs, never deletes running runs, and leaves 0 orphaned child rows', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'xerxes-run-prune-'))
    const dbPath = join(dir, 'history.sqlite')
    const rng = makeRng(0x5a17_0009)
    try {
      let clock = 1_000
      const history = new RunHistory(dbPath, {
        now: () => (clock += 10),
        isAlive: () => true,
        maxCompletedRows: 1000,
      })

      const runningIds: string[] = []
      const completedIds: string[] = []
      for (let i = 0; i < 60; i += 1) {
        const isMonitor = i % 5 === 0
        const run = isMonitor
          ? history.startMonitor(
              { ownerSessionId: 's1', workspace: dir, kind: 'monitor', sourceId: `m${i}`, title: `mon ${i}` },
              { trigger: 'output', match: 'done', expiresAt: clock + 60_000 },
            )
          : history.start({ ownerSessionId: 's1', workspace: dir, kind: 'terminal', sourceId: `t${i}`, title: `cmd ${i}` })
        if (!isMonitor) {
          history.checkpointTerminalOutput('s1', run.id, `output-${i}\n`, 10)
        }
        history.appendEvent('s1', run.id, { sequence: 1, text: `event-${i}`, at: clock }, `output-${i}\n`)
        if (i < 5 || rng() < 0.15) {
          runningIds.push(run.id)
        } else {
          const states = ['succeeded', 'failed', 'cancelled', 'interrupted'] as const
          history.finish('s1', run.id, states[i % states.length]!)
          completedIds.push(run.id)
        }
      }

      const cap = 15
      const removed = history.pruneCompleted(cap)
      expect(removed).toBe(Math.max(0, completedIds.length - cap))
      history.close()

      // Reopen via raw sqlite to verify exact row counts and zero orphaned children.
      const db = new Database(dbPath, { readonly: true })
      try {
        const runningCount = (db.query("SELECT COUNT(*) as n FROM run_history WHERE state = 'running'").get() as { n: number }).n
        const completedCount = (db.query("SELECT COUNT(*) as n FROM run_history WHERE state != 'running'").get() as { n: number }).n
        const orphanOutputs = (db.query('SELECT COUNT(*) as n FROM terminal_output WHERE run_id NOT IN (SELECT id FROM run_history)').get() as { n: number }).n
        const orphanMonitors = (db.query('SELECT COUNT(*) as n FROM monitor_configurations WHERE run_id NOT IN (SELECT id FROM run_history)').get() as { n: number }).n
        const orphanEvents = (db.query('SELECT COUNT(*) as n FROM run_events WHERE run_id NOT IN (SELECT id FROM run_history)').get() as { n: number }).n

        expect(runningCount).toBe(runningIds.length)
        expect(completedCount).toBeLessThanOrEqual(cap)
        expect(orphanOutputs).toBe(0)
        expect(orphanMonitors).toBe(0)
        expect(orphanEvents).toBe(0)
      } finally {
        db.close()
      }
    } finally {
      await rm(dir, { recursive: true, force: true })
    }
  })
})
