// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, expect, test } from 'bun:test'
import { mkdtemp, readFile, realpath, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { type BundleProbe, planUpdate } from '../src/update/appUpdate.js'
import { createHelperPorts, type HelperHost } from '../src/update/helperPorts.js'
import { authorizeLayout } from '../src/update/updateAuthority.js'
import { fileJournalStore, updateJournalPath } from '../src/update/updateStore.js'
import { incomingPath, recoverSwap, rollbackPath, runSwap, type SwapJournal } from '../src/update/swapTransaction.js'
import { CANDIDATE, INSTALLED, STAGING, candidateBundle, fakeProbe, locations, pair } from './support/appUpdateFakes.js'

const dirs: string[] = []
afterEach(async () => { for (const dir of dirs.splice(0)) await rm(dir, { recursive: true }) })
const limits = { quitTimeoutMs: 200, healthTimeoutMs: 200, pollMs: 50 }
const home = dirname(dirname(STAGING))
const old = '561c7d4612e23e8d', next = '7a1b2c3d4e5f6071'

/** Real production guard, journal, process parsing, RPC policy and state machine.
 * Only an in-memory bundle map and fake OS are allowed to perform side effects. */
async function fixture() {
  const dir = await realpath(await mkdtemp(join(tmpdir(), 'update-adapter-'))); dirs.push(dir)
  const path = updateJournalPath(dir), store = fileJournalStore(path)
  const bundles = pair(), nodes = new Map([[INSTALLED, '1:101'], [CANDIDATE, '2:102']]), events: string[] = []
  const probe: BundleProbe = {
    ...fakeProbe(bundles), kind: p => fakeProbe(bundles).kind(p), list: p => fakeProbe(bundles).list(p),
    readText: (p, n) => fakeProbe(bundles).readText(p, n), sha256: (p, n) => fakeProbe(bundles).sha256(p, n),
    node: async p => { const n = nodes.get(p); if (!n) throw new Error('Missing inode'); return n },
  }
  let clock = 1000, sequence = 0
  const state = { runtime: old, desktop: '', failHealth: false, wrongRestore: false, stuck: false, stuckRuntime: false, reply: 'ok', failPs: false, corruptCopy: false }
  const host: HelperHost = {
    probe, store, sleep: async ms => { clock += ms }, now: () => clock, socketExists: async () => !!state.runtime,
    signal(pid) { expect(pid).toBe(90001); events.push('term'); if (!state.stuck) state.desktop = '' },
    async rpc(_socket, method) {
      if (method === 'runtime.status') return state.runtime ? { ok: true, runtime_ready: true, daemon_build_id: state.runtime, pid: 90002 } : undefined
      expect(method).toBe('runtime.restart_if_idle'); events.push(`idle:${state.runtime}`)
      if (state.reply === 'timeout') throw new Error('timeout')
      if (state.reply === 'absent') return undefined
      if (state.reply === 'busy') return { ok: false, busy: true }
      if (!state.stuckRuntime) state.runtime = ''
      return { ok: true }
    },
    async desktop() { return { at: clock, pid: 90001, build_id: state.failHealth && state.desktop === next ? 'bad' : state.desktop } },
    async command(argv) {
      if (argv[0] === '/bin/ps') return { code: state.failPs ? 1 : 0, out: [
        '1 /sbin/launchd', `${process.pid} /helper`, state.desktop && `90001 ${INSTALLED}/Contents/MacOS/Xerxes Agents`, state.runtime && `90002 ${INSTALLED}/Contents/Resources/bun`,
      ].join('\n') }
      if (argv[0] === '/usr/bin/ditto') {
        const source = bundles.get(argv[1]!)!
        bundles.set(argv[2]!, { ...source, valid: !state.corruptCopy }); events.push('copy')
      } else {
        expect(argv).toEqual(['/usr/bin/open', '-n', INSTALLED]); state.desktop = bundles.get(INSTALLED)!.buildId
        state.runtime = state.wrongRestore && state.desktop === old ? next : state.desktop
        events.push(`launch:${state.desktop}`)
      }
      return { code: 0, out: '' }
    },
    async reserve(p) { if (nodes.has(p)) throw new Error('Conflict'); nodes.set(p, `1:${sequence + 400}`) },
    async move(a, b) {
      if (bundles.has(b) || !bundles.has(a)) throw new Error('Unsafe rename')
      events.push(`move:${a}`); bundles.set(b, bundles.get(a)!); bundles.delete(a); nodes.set(b, nodes.get(a)!); nodes.delete(a)
    },
    async remove(p) { events.push(`remove:${p}`); bundles.delete(p); nodes.delete(p) },
  }
  async function prepare() {
    const last = await store.read()
    const previous = last?.phase === 'healthy' ? { id: last.id, digest: last.installedDigest, build: last.installedBuildId, node: last.installedNode } : last?.previous
    const plan = await planUpdate(locations(), probe, host.now, previous)
    expect(plan.blockers).toEqual([])
    const j: SwapJournal = {
      version: 1, id: `test-tx-${++sequence}`, revision: plan.revision!, phase: 'prepared', installedPath: INSTALLED, candidatePath: CANDIDATE,
      installedBuildId: plan.installed!.buildId, candidateBuildId: plan.candidate!.buildId, installedDigest: plan.installed!.digest, candidateDigest: plan.candidate!.digest,
      installedNode: plan.installedNode!, helperSha256: plan.installed!.helperSha256!, ...(previous ? { previous } : {}), rollbackUsed: false, startedAt: clock, updatedAt: clock,
    }
    await store.begin(j)
    const initial = (await store.read())!
    return { j: initial, p: createHelperPorts(home, initial, host), plan }
  }
  return { path, store, probe, bundles, nodes, state, host, events, prepare, ...await prepare() }
}

test('two confirmed updates rotate only the exact prior rollback; unrelated copies survive', async () => {
  const w = await fixture()
  w.bundles.set('/Applications/My Xerxes backup.app', candidateBundle())
  expect((await runSwap(w.p, w.j, limits)).phase).toBe('healthy')
  const first = rollbackPath(w.j)
  w.bundles.set(CANDIDATE, candidateBundle({ buildId: 'cccccccccccccccc', cli: 'third' })); w.state.desktop = ''
  const second = await w.prepare()
  expect(second.plan.rollback).toContain(old)
  expect((await runSwap(second.p, second.j, limits)).phase).toBe('healthy')
  expect(w.events.filter(e => e.startsWith('remove:'))).toEqual([`remove:${first}`])
  expect([...w.bundles.keys()].filter(p => p.includes('.rollback-'))).toEqual([rollbackPath(second.j)])
  expect(w.bundles.get(rollbackPath(second.j))?.buildId).toBe(next)
  expect(w.bundles.has('/Applications/My Xerxes backup.app')).toBe(true)
})

test('identical clone replacing the prior rollback or an unmanaged sibling blocks rotation', async () => {
  const w = await fixture(); await runSwap(w.p, w.j, limits)
  w.state.desktop = ''; w.bundles.set(CANDIDATE, candidateBundle({ buildId: 'cccccccccccccccc' }))
  const second = await w.prepare()
  w.nodes.set(rollbackPath(w.j), '1:99999')
  await expect(authorizeLayout(home, second.j, w.probe)).rejects.toThrow('Managed rollback changed')
  w.nodes.set(rollbackPath(w.j), w.j.installedNode)
  w.bundles.set('/Applications/.Xerxes Agents.app.failed-unknown01', candidateBundle())
  await expect(authorizeLayout(home, second.j, w.probe)).rejects.toThrow('Unrecognized')
  expect(w.events.some(e => e.startsWith('remove:'))).toBe(false)
})

test('transaction, canonical locations, revision and confirmed helper are independently checked in recovery', async () => {
  const w = await fixture()
  for (const change of [{ installedPath: '/tmp/Xerxes Agents.app' }, { candidatePath: CANDIDATE + '/..' }, { revision: 'appupd:' + '0'.repeat(40) }, { helperSha256: 'f'.repeat(64) }]) {
    await expect(authorizeLayout(home, { ...w.j, ...change }, w.probe)).rejects.toThrow()
  }
  const raw = await readFile(w.path, 'utf8')
  await expect(w.store.write({ ...w.j, installedPath: '/tmp/Xerxes Agents.app' })).rejects.toThrow('transaction changed')
  await expect(w.store.write({ ...w.j, helperSha256: 'f'.repeat(64) })).rejects.toThrow('transaction changed')
  await writeFile(w.path, raw.replace(w.j.id, 'other-tx-1'))
  await expect(recoverSwap(w.p, limits)).rejects.toThrow('checkpoint')
  expect(w.events).toEqual([])
})

test('a process returning during copy blocks the first rename even after a confirmed stop', async () => {
  const w = await fixture(), command = w.host.command
  w.host.command = async argv => {
    const r = await command(argv)
    if (argv[0] === '/usr/bin/ditto') w.state.runtime = old
    return r
  }
  const result = await runSwap(createHelperPorts(home, w.j, w.host), w.j, limits)
  expect(result.phase).toBe('aborted')
  expect(w.events.some(e => e.startsWith('move:'))).toBe(false)
  expect(w.bundles.get(INSTALLED)?.buildId).toBe(old)
})

for (const defect of ['invalid signature', 'Gatekeeper', 'quarantine', 'copy signature', 'late signature'] as const) test(`refuse unchanged metadata with ${defect}`, async () => {
  const w = await fixture()
  if (defect === 'copy signature') w.state.corruptCopy = true
  else if (defect === 'late signature') {
    const move = w.host.move
    w.host.move = async (a, b) => { await move(a, b); if (b === INSTALLED) w.bundles.get(b)!.valid = false }
  } else {
    const b = w.bundles.get(CANDIDATE)!
    if (defect === 'invalid signature') b.valid = false
    if (defect === 'Gatekeeper') b.gatekeeper = false
    if (defect === 'quarantine') b.quarantined = true
  }
  const result = runSwap(w.p, w.j, limits)
  if (defect === 'copy signature' || defect === 'late signature') expect((await result).phase).toBe('failed')
  else await expect(result).rejects.toThrow('signature or trust')
  expect(w.events.some(e => e.startsWith('launch:'))).toBe(false)
  if (defect !== 'late signature') expect(w.bundles.get(INSTALLED)?.buildId).toBe(old)
})

for (const reply of ['timeout', 'absent', 'busy', 'stuck', 'ps']) test(`no move on unconfirmed idle or exit: ${reply}`, async () => {
  const w = await fixture(); w.state.reply = reply; w.state.stuckRuntime = reply === 'stuck'; w.state.failPs = reply === 'ps'
  if (reply === 'ps') await expect(runSwap(w.p, w.j, limits)).rejects.toThrow('enumeration')
  else expect((await runSwap(w.p, w.j, limits)).phase).toBe('aborted')
  expect(w.events.some(e => e.startsWith('move:'))).toBe(false)
})

for (const fault of ['none', 'stuck', 'wrongRestore', 'noIdle']) test(`rollback reconciles runtime, waits for exit and checks both builds: ${fault}`, async () => {
  const w = await fixture(); w.state.failHealth = true; w.state.stuck = fault === 'stuck'; w.state.wrongRestore = fault === 'wrongRestore'
  const desktop = w.host.desktop
  if (fault === 'noIdle') w.host.desktop = async () => { w.state.reply = 'absent'; return desktop() }
  const r = await runSwap(w.p, w.j, limits)
  expect(r.phase).toBe(fault === 'none' ? 'rolled_back' : 'failed')
  expect(w.events.filter(e => e.startsWith('idle:'))).toEqual([`idle:${old}`, `idle:${next}`])
  expect(w.bundles.get(INSTALLED)?.buildId).toBe(['stuck', 'noIdle'].includes(fault) ? next : old)
  if (fault === 'noIdle') expect(w.events).not.toContain('term')
  expect([...w.bundles.keys()].some(p => p.includes('.failed-'))).toBe(false)
  expect(await recoverSwap(w.p, limits)).toBeUndefined()
})

test('interruption between renames restores a verified old copy and never executes a substituted helper', async () => {
  const w = await fixture(), write = w.p.writeJournal
  w.p.writeJournal = async j => { await write(j); if (j.phase === 'installed_new') throw new Error('crash') }
  await expect(runSwap(w.p, w.j, limits)).rejects.toThrow('crash')
  const j = (await w.store.read())!, oldBundle = w.bundles.get(rollbackPath(j))!
  expect(w.bundles.has(INSTALLED)).toBe(false)
  oldBundle.valid = false
  await expect(authorizeLayout(home, j, w.probe)).rejects.toThrow('signature')
  oldBundle.valid = true
  expect((await authorizeLayout(home, j, w.probe)).source).toBe(rollbackPath(j))
  const result = await recoverSwap(createHelperPorts(home, j, w.host), limits)
  expect(result?.phase).toBe('rolled_back'); expect(w.bundles.has(incomingPath(j))).toBe(false)
  expect(w.events.filter(e => e.startsWith('launch:'))).toEqual([`launch:${old}`])
})
