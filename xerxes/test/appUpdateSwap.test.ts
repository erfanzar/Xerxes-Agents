// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'
import { failedPath, incomingPath, recoverSwap, rollbackPath, runSwap, type HealthReport, type SwapJournal, type SwapPhase, type SwapPorts } from '../src/update/swapTransaction.js'

const INSTALLED = '/Applications/Xerxes Agents.app'
const CANDIDATE = '/Users/owner/.xerxes/app-update/staged/b1/Xerxes Agents.app'
const OLD = 'old-digest', NEW = 'new-digest', OLD_BUILD = '561c7d4612e23e8d', NEW_BUILD = '7a1b2c3d4e5f6071'
const LIMITS = { quitTimeoutMs: 1000, healthTimeoutMs: 1000, pollMs: 100 }

interface World {
  ports: SwapPorts; fs: Map<string, string>; journals: SwapJournal[]; launches: string[]; terminated: string[]
  running: Set<string>; health: (app: string) => HealthReport; crashAt?: SwapPhase; failRename?: string; quitOnSleep?: boolean
  runtimeBusy?: boolean; runtimeStops: number
}

class Crash extends Error {}

/** In-memory bundles: path -> digest. A fake clock advances on sleep only, so timeouts are deterministic. */
function world(over: Partial<Pick<World, 'health' | 'crashAt' | 'failRename' | 'quitOnSleep' | 'runtimeBusy'>> & { running?: string[] } = {}): World {
  let clock = 0, journal: SwapJournal | undefined
  const w = {
    fs: new Map([[INSTALLED, OLD], [CANDIDATE, NEW]]), journals: [] as SwapJournal[], launches: [] as string[], terminated: [] as string[],
    running: new Set(over.running ?? []), runtimeStops: 0, runtimeBusy: over.runtimeBusy === true,
    health: over.health ?? ((app: string) => ({ ok: true, desktopBuildId: w.fs.get(app) === NEW ? NEW_BUILD : OLD_BUILD, runtimeBuildId: w.fs.get(app) === NEW ? NEW_BUILD : OLD_BUILD })),
    ...(over.crashAt ? { crashAt: over.crashAt } : {}), ...(over.failRename ? { failRename: over.failRename } : {}), quitOnSleep: over.quitOnSleep === true,
  } as World
  w.ports = {
    readJournal: async () => journal,
    writeJournal: async j => {
      journal = j; w.journals.push(j)
      if (w.crashAt === j.phase) { delete w.crashAt; throw new Crash(`crash at ${j.phase}`) }
    },
    exists: async p => w.fs.has(p),
    node: async p => w.fs.get(p) === OLD ? '1:1' : '1:2',
    rename: async (from, to) => {
      if (w.failRename === from) throw new Error(`rename ${from} failed`)
      if (!w.fs.has(from) || w.fs.has(to)) throw new Error(`bad rename ${from} -> ${to}`)
      w.fs.set(to, w.fs.get(from)!); w.fs.delete(from)
    },
    copyBundle: async (from, to) => { if (w.fs.has(to)) throw new Error('exists'); w.fs.set(to, w.fs.get(from)!) },
    remove: async p => { w.fs.delete(p) },
    digest: async p => { const d = w.fs.get(p); if (d === undefined) throw new Error(`ENOENT ${p}`); return d },
    appRunning: async p => w.running.has(p),
    launch: async p => { w.launches.push(w.fs.get(p) ?? 'missing'); w.running.add(p) },
    terminate: async p => { w.terminated.push(p); w.running.delete(p) },
    stopRuntime: async () => { if (w.runtimeBusy) return false; w.runtimeStops++; return true },
    health: async () => w.health(INSTALLED),
    // The Desktop quits gracefully on the first poll when quitOnSleep is set.
    sleep: async ms => { clock += ms; if (w.quitOnSleep) w.running.delete(INSTALLED) },
    now: () => clock,
  }
  return w
}

const prepared = (): SwapJournal => ({
  installedNode: '1:1', helperSha256: 'a'.repeat(64),
  version: 1, id: 'tx1', revision: 'appupd:abc', installedPath: INSTALLED, candidatePath: CANDIDATE, installedDigest: OLD, candidateDigest: NEW,
  installedBuildId: OLD_BUILD, candidateBuildId: NEW_BUILD, phase: 'prepared', rollbackUsed: false, startedAt: 0, updatedAt: 0,
})

describe('runSwap', () => {
  test('happy path installs the new build, keeps a rollback copy and confirms health', async () => {
    const w = world({ running: [INSTALLED], quitOnSleep: true })
    const r = await runSwap(w.ports, prepared(), LIMITS)
    expect(r.phase).toBe('healthy')
    expect(w.fs.get(INSTALLED)).toBe(NEW)
    expect(w.fs.get(rollbackPath(prepared()))).toBe(OLD)
    expect(w.fs.has(incomingPath(prepared()))).toBe(false)
    expect(w.launches).toEqual([NEW])
    expect(w.journals.map(j => j.phase)).toEqual(['prepared', 'waiting_quit', 'staged_new', 'moved_old', 'installed_new', 'launched', 'healthy'])
    expect(w.runtimeStops).toBe(1)
  })

  test('runtime work that starts after confirmation aborts and reopens the unchanged app', async () => {
    const w = world({ running: [INSTALLED], quitOnSleep: true, runtimeBusy: true })
    const r = await runSwap(w.ports, prepared(), LIMITS)
    expect(r).toMatchObject({ phase: 'aborted', outcome: 'runtime_busy' })
    expect(w.fs.get(INSTALLED)).toBe(OLD)
    expect(w.launches).toEqual([OLD])
  })

  test('tamper after confirmation aborts with the installed app untouched', async () => {
    for (const [path, outcome] of [[CANDIDATE, 'candidate_changed'], [INSTALLED, 'installed_changed']] as const) {
      const w = world(); w.fs.set(path, 'tampered')
      const r = await runSwap(w.ports, prepared(), LIMITS)
      expect(r).toMatchObject({ phase: 'aborted', outcome })
      expect(w.launches).toEqual([])
      expect(w.fs.has(rollbackPath(prepared()))).toBe(false)
    }
  })

  test('cancellation and an app that never quits abort before any move', async () => {
    const c = world(); expect((await runSwap(c.ports, prepared(), LIMITS, () => true)).outcome).toBe('cancelled')
    expect(c.fs.get(INSTALLED)).toBe(OLD)
    const busy = world({ running: [INSTALLED] })
    const r = await runSwap(busy.ports, prepared(), LIMITS)
    expect(r.outcome).toBe('app_did_not_quit')
    expect(busy.fs.get(INSTALLED)).toBe(OLD)
  })

  test('startup failure rolls back exactly once and relaunches the previous build', async () => {
    const w = world({ health: app => ({ ok: w.fs.get(app) === OLD, desktopBuildId: OLD_BUILD, runtimeBuildId: OLD_BUILD }) })
    const r = await runSwap(w.ports, prepared(), LIMITS)
    expect(r).toMatchObject({ phase: 'rolled_back', outcome: 'restored_previous' })
    expect(w.fs.get(INSTALLED)).toBe(OLD)
    expect(w.fs.has(failedPath(prepared()))).toBe(false)
    expect(w.launches).toEqual([NEW, OLD])
    expect(w.terminated).toEqual([INSTALLED])
    expect(r.journal.rollbackUsed).toBe(true)
    // Wrong build reporting healthy is still a failure.
    const wrong = world({ health: () => ({ ok: true, desktopBuildId: OLD_BUILD, runtimeBuildId: NEW_BUILD }) })
    expect((await runSwap(wrong.ports, prepared(), LIMITS)).phase).toBe('failed')
    // Recovery after a finished rollback does nothing: no loop.
    expect(await recoverSwap(w.ports, LIMITS)).toBeUndefined()
    expect(w.launches).toEqual([NEW, OLD])
  })

  test('install rename failure rolls back; an unfinished other transaction blocks a new one', async () => {
    const w = world({ failRename: incomingPath(prepared()) })
    const r = await runSwap(w.ports, prepared(), LIMITS)
    expect(r.phase).toBe('rolled_back')
    expect(w.fs.get(INSTALLED)).toBe(OLD)
    const busy = world()
    await busy.ports.writeJournal({ ...prepared(), id: 'other', phase: 'launched' })
    await expect(runSwap(busy.ports, prepared(), LIMITS)).rejects.toThrow('unfinished')
  })
})

describe('recoverSwap after an interrupted swap', () => {
  const phases: SwapPhase[] = ['waiting_quit', 'staged_new', 'moved_old', 'installed_new', 'launched']
  for (const phase of phases) {
    test(`crash at ${phase} ends with exactly one working app and a terminal journal`, async () => {
      const w = world({ crashAt: phase, health: app => ({ ok: w.fs.get(app) === OLD, desktopBuildId: OLD_BUILD, runtimeBuildId: OLD_BUILD }) })
      await expect(runSwap(w.ports, prepared(), LIMITS)).rejects.toThrow(Crash)
      const r = await recoverSwap(w.ports, LIMITS)
      expect(r).toBeDefined()
      expect(['aborted', 'rolled_back']).toContain(r!.phase)
      expect(w.fs.get(INSTALLED)).toBe(OLD)
      expect(w.fs.has(incomingPath(prepared()))).toBe(false)
      expect(w.launches.at(-1)).toBe(OLD)
      expect(await recoverSwap(w.ports, LIMITS)).toBeUndefined()
    })
  }

  test('crash after launch with a healthy new build is confirmed without a duplicate launch', async () => {
    const w = world({ crashAt: 'launched' })
    await expect(runSwap(w.ports, prepared(), LIMITS)).rejects.toThrow(Crash)
    w.running.add(INSTALLED)
    expect(w.fs.get(INSTALLED)).toBe(NEW)
    expect(w.launches).toEqual([])
    const r = await recoverSwap(w.ports, LIMITS)
    expect(r).toMatchObject({ phase: 'healthy', outcome: 'updated_after_recovery' })
    expect(w.fs.get(INSTALLED)).toBe(NEW)
    expect(w.launches).toEqual([])
  })

  test('crash in the middle of rollback finishes the same rollback instead of failing', async () => {
    const w = world({ crashAt: 'rolling_back', health: app => ({ ok: w.fs.get(app) === OLD, desktopBuildId: OLD_BUILD, runtimeBuildId: OLD_BUILD }) })
    await expect(runSwap(w.ports, prepared(), LIMITS)).rejects.toThrow(Crash)
    const r = await recoverSwap(w.ports, LIMITS)
    expect(r?.phase).toBe('rolled_back')
    expect(w.fs.get(INSTALLED)).toBe(OLD)
  })
})
