// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { Database } from 'bun:sqlite'
import { afterEach, describe, expect, test } from 'bun:test'
import {
  MAX_ACTIVE_WORLD_WATCHES,
  SupervisorWorldWatchers,
  type WorldWatchChangeEvent,
} from '../src/hub/supervisor/abilities/worldWatchers.js'
import { REDACTED } from '../src/security/redact.js'

const dbs: Database[] = []
function makeDb(): Database {
  const db = new Database(':memory:')
  dbs.push(db)
  return db
}

afterEach(() => {
  for (const db of dbs.splice(0)) db.close()
})

describe('SupervisorWorldWatchers', () => {
  test('GitHub watcher baseline -> unchanged ($0 / 0 onChange) -> changed (1 onChange with diff summary)', async () => {
    let now = 1_700_000_000_000
    let releaseVersion = 'v0.1.0'
    const events: WorldWatchChangeEvent[] = []

    const watchers = new SupervisorWorldWatchers(makeDb(), {
      clock: () => now,
      onChange: event => { events.push(event) },
      githubRead: async ({ repository, view }) => ({
        repository,
        view,
        items: [
          {
            id: 1,
            tag_name: releaseVersion,
            name: `Release ${releaseVersion}`,
            draft: false,
            prerelease: false,
            published_at: '2026-01-01T00:00:00Z',
          },
        ],
        untrusted: true,
      }),
    })

    const watch = watchers.create('owner-1', {
      name: 'EasyDeL Releases',
      kind: 'github',
      target: 'erfanzar/EasyDeL',
      view: 'releases',
      intervalSeconds: 300,
      dotId: 'dot_releases',
    })
    expect(watch.dotId).toBe('dot_releases')
    expect(watch.lastFingerprint).toBeNull()
    expect(watch.changeCount).toBe(0)

    // 1. Baseline check: stores fingerprint without firing false alarm
    const baseline = await watchers.checkNow('owner-1', watch.id)
    expect(baseline.baseline).toBe(true)
    expect(baseline.changed).toBe(false)
    expect(baseline.fingerprint).toMatch(/^[a-f0-9]{64}$/)
    expect(baseline.watch.changeCount).toBe(0)
    expect(events).toHaveLength(0)

    // 2. Unchanged check: $0 LLM cost, 0 onChange calls
    now += 300_000
    const unchanged = await watchers.checkNow('owner-1', watch.id)
    expect(unchanged.baseline).toBe(false)
    expect(unchanged.changed).toBe(false)
    expect(unchanged.fingerprint).toBe(baseline.fingerprint)
    expect(events).toHaveLength(0)

    // 3. Real release change: fires onChange once and increments changeCount
    now += 300_000
    releaseVersion = 'v0.2.0'
    const changed = await watchers.checkNow('owner-1', watch.id)
    expect(changed.baseline).toBe(false)
    expect(changed.changed).toBe(true)
    expect(changed.watch.changeCount).toBe(1)
    expect(changed.watch.lastChangedAt).toBe(now)
    expect(events).toHaveLength(1)
    expect(events[0]).toMatchObject({
      previousFingerprint: baseline.fingerprint,
      nextFingerprint: changed.fingerprint,
      untrusted: true,
    })
    expect(events[0]?.summary).toContain('v0.2.0')
    expect(events[0]?.summary).toContain('EasyDeL Releases')
  })

  test('Web watcher baseline -> unchanged -> changed and refuses SSRF / invalid URLs', async () => {
    let now = 1_700_000_000_000
    let pageText = 'System operational.\nAll services green.'
    const events: WorldWatchChangeEvent[] = []

    const watchers = new SupervisorWorldWatchers(makeDb(), {
      clock: () => now,
      onChange: event => { events.push(event) },
      webFetch: async ({ url }) => ({
        url,
        final_url: url,
        status: 200,
        content_type: 'text/html',
        title: 'Status Page',
        text: pageText,
        truncated: false,
        untrusted: true,
      }),
    })

    // SSRF & non-public URL targets are refused at creation time
    for (const badUrl of [
      'http://127.0.0.1:8080/status',
      'http://localhost/admin',
      'http://169.254.169.254/latest/meta-data/',
      'file:///etc/passwd',
      'chrome://settings',
      'not-a-url',
    ]) {
      expect(() =>
        watchers.create('owner-1', { name: 'Bad', kind: 'web', target: badUrl }),
      ).toThrow()
    }

    const watch = watchers.create('owner-1', {
      name: 'Docs Status',
      kind: 'web',
      target: 'https://status.example.com/v1',
      intervalSeconds: 600,
    })

    const base = await watchers.checkNow('owner-1', watch.id)
    expect(base.baseline).toBe(true)
    expect(base.changed).toBe(false)
    expect(events).toHaveLength(0)

    // Whitespace-only variation hashes identically (zero false positives)
    now += 600_000
    pageText = 'System   operational.   All services green.'
    const same = await watchers.checkNow('owner-1', watch.id)
    expect(same.changed).toBe(false)
    expect(events).toHaveLength(0)

    // Real text change fires once
    now += 600_000
    pageText = 'Degraded performance on EU-West cluster.'
    const diff = await watchers.checkNow('owner-1', watch.id)
    expect(diff.changed).toBe(true)
    expect(diff.watch.changeCount).toBe(1)
    expect(events).toHaveLength(1)
    expect(events[0]?.preview).toContain('Degraded performance')
  })

  test('Webhook watcher triggers on new payloads, suppresses duplicate fingerprints, redacts secrets and rejects oversized payloads', async () => {
    let now = 1_700_000_000_000
    const events: WorldWatchChangeEvent[] = []
    const watchers = new SupervisorWorldWatchers(makeDb(), {
      clock: () => now,
      onChange: event => { events.push(event) },
    })

    const hook = watchers.create('owner-1', {
      name: 'Deploy Hook',
      kind: 'webhook',
      target: 'deploy/prod',
    })

    // Webhook cannot be polled
    await expect(watchers.checkNow('owner-1', hook.id)).rejects.toThrow(/triggerWebhook/)

    // First payload triggers onChange and redacts secrets
    const first = await watchers.triggerWebhook('owner-1', hook.id, {
      event: 'deploy_complete',
      token: 'sk-proj1234567890abcdefghij',
    })
    expect(first.changed).toBe(true)
    expect(first.watch.changeCount).toBe(1)
    expect(events).toHaveLength(1)
    expect(events[0]?.preview).toContain(REDACTED)
    expect(events[0]?.preview).not.toContain('sk-proj1234567890abcdefghij')

    // Duplicate payload fingerprint is suppressed (0 new onChange)
    now += 10_000
    const dup = await watchers.triggerWebhook('owner-1', hook.id, {
      event: 'deploy_complete',
      token: 'sk-proj1234567890abcdefghij',
    })
    expect(dup.changed).toBe(false)
    expect(dup.watch.changeCount).toBe(1)
    expect(events).toHaveLength(1)

    // Distinct payload triggers again
    now += 10_000
    const second = await watchers.triggerWebhook('owner-1', hook.id, { event: 'rollback_started' })
    expect(second.changed).toBe(true)
    expect(second.watch.changeCount).toBe(2)
    expect(events).toHaveLength(2)

    // Oversized (>16 KiB) and empty payloads fail closed
    await expect(watchers.triggerWebhook('owner-1', hook.id, 'x'.repeat(17 * 1024))).rejects.toThrow(/16384/)
    await expect(watchers.triggerWebhook('owner-1', hook.id, '   ')).rejects.toThrow(/empty/)
  })

  test('enforces interval floor (<300s), 30-watcher cap, toggle/remove, dot filtering, pause gating, and fault-isolated ticks', async () => {
    let now = 1_700_000_000_000
    let isPaused = false
    let allowOwner = true
    let shouldFailRepo = true
    const events: WorldWatchChangeEvent[] = []
    const errors: unknown[] = []

    const watchers = new SupervisorWorldWatchers(makeDb(), {
      clock: () => now,
      paused: () => isPaused,
      authorized: () => allowOwner,
      onChange: event => { events.push(event) },
      onError: err => { errors.push(err) },
      githubRead: async ({ repository }) => {
        if (repository === 'acme/failing' && shouldFailRepo) {
          throw new Error('Upstream GitHub 503 with sk-proj1234567890abcdefghij')
        }
        return { repository, view: 'issues', items: [{ number: 1, title: 'Hello', state: 'open' }] }
      },
    })

    // Interval floor (<300s) and invalid GitHub repo refused
    expect(() =>
      watchers.create('owner-1', { name: 'Too Fast', kind: 'github', target: 'acme/repo', intervalSeconds: 60 }),
    ).toThrow(/300/)
    expect(() =>
      watchers.create('owner-1', { name: 'Bad Repo', kind: 'github', target: '../evil' }),
    ).toThrow(/owner\/name/)

    // Create failing + healthy watchers + dot-scoped watcher
    const failing = watchers.create('owner-1', {
      name: 'Failing Repo',
      kind: 'github',
      target: 'acme/failing',
      view: 'issues',
      intervalSeconds: 300,
    })
    const healthy = watchers.create('owner-1', {
      name: 'Healthy Repo',
      kind: 'github',
      target: 'acme/healthy',
      view: 'issues',
      intervalSeconds: 300,
      dotId: 'dot_a',
    })
    expect(watchers.list('owner-1', 'dot_a')).toHaveLength(1)
    expect(watchers.list('owner-1')).toHaveLength(2)

    // Paused ticker does nothing
    isPaused = true
    expect(await watchers.tick(now)).toEqual([])
    expect(watchers.get('owner-1', healthy.id)?.lastCheckedAt).toBeNull()

    // Unauthorized owner is skipped cleanly
    isPaused = false
    allowOwner = false
    expect(await watchers.tick(now)).toEqual([])
    expect(watchers.get('owner-1', healthy.id)?.lastCheckedAt).toBeNull()

    // Active tick: failing watcher records redacted lastError without crashing ticker; healthy watcher still baselines!
    allowOwner = true
    const tickResults = await watchers.tick(now)
    expect(tickResults).toHaveLength(2)
    const afterFail = watchers.get('owner-1', failing.id)!
    expect(afterFail.lastError).toContain('Upstream GitHub 503')
    expect(afterFail.lastError).not.toContain('sk-proj1234567890abcdefghij')
    expect(errors).toHaveLength(1)
    const afterHealthy = watchers.get('owner-1', healthy.id)!
    expect(afterHealthy.lastFingerprint).toMatch(/^[a-f0-9]{64}$/)
    expect(afterHealthy.lastError).toBeNull()

    // Not yet due -> 0 checks run
    now += 100_000
    expect(await watchers.tick(now)).toEqual([])

    // Due again + recovered -> lastError clears
    now += 250_000
    shouldFailRepo = false
    await watchers.tick(now)
    expect(watchers.get('owner-1', failing.id)?.lastError).toBeNull()

    // Toggle disabled skips watcher & remove deletes it
    watchers.toggle('owner-1', failing.id, false)
    expect(watchers.get('owner-1', failing.id)?.enabled).toBe(false)
    expect(watchers.remove('owner-1', failing.id)).toBe(true)
    expect(watchers.get('owner-1', failing.id)).toBeUndefined()

    // 30-active-watcher cap per owner
    const capDb = makeDb()
    const capped = new SupervisorWorldWatchers(capDb, { onChange: () => {} })
    const createdIds: string[] = []
    for (let i = 0; i < MAX_ACTIVE_WORLD_WATCHES; i++) {
      createdIds.push(capped.create('owner-cap', { name: `Watch ${i}`, kind: 'webhook', target: `topic-${i}` }).id)
    }
    expect(() =>
      capped.create('owner-cap', { name: 'Overflow', kind: 'webhook', target: 'topic-overflow' }),
    ).toThrow(/30/)
    // Disabling one frees a slot; re-enabling after filling it hits cap again
    capped.toggle('owner-cap', createdIds[0]!, false)
    const replacement = capped.create('owner-cap', { name: 'Replacement', kind: 'webhook', target: 'topic-repl' })
    expect(replacement.enabled).toBe(true)
    expect(() => capped.toggle('owner-cap', createdIds[0]!, true)).toThrow(/30/)

    watchers.start()
    watchers.dispose()
    expect(await watchers.tick(now + 1_000_000)).toEqual([])
  })

  test('arms background timer lazily only when pollable watches exist and catches paused()/closed-DB errors safely', async () => {
    const db = makeDb()
    let pausedCalls = 0
    let throwOnPaused = false
    const caughtErrors: unknown[] = []

    const watchers = new SupervisorWorldWatchers(db, {
      tickIntervalMs: 15,
      paused: () => {
        pausedCalls += 1
        if (throwOnPaused) throw new Error('SQLITE_IOERR_VNODE simulated')
        return false
      },
      onChange: () => {},
      onError: error => { caughtErrors.push(error) },
      githubRead: async ({ repository }) => ({ repository, view: 'releases', items: [] }),
    })

    // Starting with 0 watches does NOT arm a timer
    watchers.start()
    expect(watchers.timerActive).toBe(false)

    // Webhook-only watches also do NOT arm a polling timer
    const hook = watchers.create('owner-1', { name: 'Hook Only', kind: 'webhook', target: 'alerts/main' })
    expect(watchers.timerActive).toBe(false)
    await Bun.sleep(40)
    expect(pausedCalls).toBe(0)

    // Creating a pollable watch arms the timer; disabling disarms; re-enabling re-arms; removing disarms
    const pollable = watchers.create('owner-1', { name: 'Repo', kind: 'github', target: 'acme/repo', intervalSeconds: 300 })
    expect(watchers.timerActive).toBe(true)

    watchers.toggle('owner-1', pollable.id, false)
    expect(watchers.timerActive).toBe(false)

    watchers.toggle('owner-1', pollable.id, true)
    expect(watchers.timerActive).toBe(true)

    // Errors thrown by paused() during tick are caught, routed to onError, and disarm the timer cleanly
    throwOnPaused = true
    expect(await watchers.tick()).toEqual([])
    expect(caughtErrors).toHaveLength(1)
    expect(watchers.timerActive).toBe(false)

    // Removing the pollable watch leaves webhook intact with no active timer
    throwOnPaused = false
    expect(watchers.remove('owner-1', pollable.id)).toBe(true)
    expect(watchers.get('owner-1', hook.id)).toBeDefined()
    expect(watchers.timerActive).toBe(false)

    // Closed-DB tick fails safely to onError without unhandled rejection
    const pollable2 = watchers.create('owner-1', { name: 'Repo 2', kind: 'github', target: 'acme/repo2', intervalSeconds: 300 })
    expect(pollable2.enabled).toBe(true)
    expect(watchers.timerActive).toBe(true)
    db.close()
    expect(await watchers.tick()).toEqual([])
    expect(caughtErrors).toHaveLength(2)
    expect(watchers.timerActive).toBe(false)

    watchers.dispose()
  })
})
