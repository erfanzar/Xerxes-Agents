// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, describe, expect, test } from 'bun:test'

import { createHubIdentity } from '../src/hub/identity/index.js'
import type { RevocationListener } from '../src/hub/identityPort.js'
import { DAY, FINGERPRINT, MINUTE, ORIGIN, SECOND, authenticate, cleanupAll, errorCode, errorOf, http, inviteUser, makeHarness, must, pairDevice, refresh, secondInstance, sessionCookie, sessionOf, tempPaths } from './hubIdentityHarness.js'

afterEach(cleanupAll)

type RevocationEvent = Parameters<RevocationListener>[0]
type Harness = Awaited<ReturnType<typeof makeHarness>>

async function boot(opts?: Parameters<typeof makeHarness>[0], pairOpts?: Parameters<typeof pairDevice>[1]) {
  const h = await makeHarness(opts), events: RevocationEvent[] = [], stop = h.identity.onRevoked(e => events.push(e)), s0 = await pairDevice(h, pairOpts)
  return { h, s0, events, stop }
}
const devStatus = (h: Harness, id: string) => h.admin.listDevices().find(d => d.id === id)?.status
const audits = (h: Harness, action: string) => h.admin.listAudit().filter(e => e.action === action)

async function rotateChain(h: Harness, start: string, count: number) {
  const retired = [start]; let current = start
  for (let i = 0; i < count; i += 1) { h.clock.advance(SECOND); current = sessionOf(await refresh(h, current)).refresh; retired.push(current) }
  retired.pop(); return { retired, current }
}

describe('refresh rotation', () => {
  test('each refresh issues a new refresh token and a working session', async () => {
    const { h, s0 } = await boot(), r1 = await refresh(h, s0.refresh); expect(r1.status).toBe(200)
    const s1 = sessionOf(r1); expect(s1.refresh).not.toBe(s0.refresh); expect(s1.session).not.toBe(s0.session); expect(await authenticate(h, s1)).not.toBeNull()
    const r2 = await refresh(h, s1.refresh); expect(r2.status).toBe(200); expect(sessionOf(r2).refresh).not.toBe(s1.refresh)
  })

  test('a retired refresh token from a second cookie jar starts its own branch; the device stays signed in', async () => {
    const { h, s0, events } = await boot(), s1 = sessionOf(await refresh(h, s0.refresh)); h.clock.advance(11 * SECOND)
    const fork = await refresh(h, s0.refresh); expect(fork.status).toBe(200); const branch = sessionOf(fork)
    expect(branch.refresh).not.toBe(s1.refresh); expect(await authenticate(h, branch)).not.toBeNull(); expect(await authenticate(h, s1)).not.toBeNull()
    expect((await refresh(h, s1.refresh)).status).toBe(200); expect((await refresh(h, branch.refresh)).status).toBe(200)
    expect(events).toHaveLength(0); expect(devStatus(h, s0.deviceId)).toBe('active'); expect(audits(h, `identity.family.fork:${s0.deviceId}`).length).toBeGreaterThan(0)
  })

  test('a token that already started a branch is refused once that branch is in use, without revoking the device', async () => {
    const { h, s0, events } = await boot(), s1 = sessionOf(await refresh(h, s0.refresh)); h.clock.advance(11 * SECOND)
    const branch = sessionOf(await refresh(h, s0.refresh)); h.clock.advance(3 * SECOND)
    expect(sessionOf(await refresh(h, s0.refresh)).refresh).toBe(branch.refresh); h.clock.advance(11 * SECOND)
    const used = await refresh(h, branch.refresh); expect(used.status).toBe(200)
    const late = await refresh(h, s0.refresh)
    expect(late.status).toBe(401); expect(errorOf(late)).toMatchObject({ code: 'unauthorized' }); expect(late.setCookies).toHaveLength(0)
    expect(events).toHaveLength(0); expect(await authenticate(h, s1)).not.toBeNull(); expect((await refresh(h, sessionOf(used).refresh)).status).toBe(200)
  })

  test('a fork reply lost while suspended can be collected again while its branch is unused, within three minutes', async () => {
    const { h, s0, events } = await boot({ limits: { sessionTtlMs: MINUTE } })
    sessionOf(await refresh(h, s0.refresh)); h.clock.advance(11 * SECOND); const lost = sessionOf(await refresh(h, s0.refresh)); h.clock.advance(2 * MINUTE)
    const again = await refresh(h, s0.refresh); expect(again.status).toBe(200); const recovered = sessionOf(again)
    expect(recovered.refresh).toBe(lost.refresh); expect(recovered.session).not.toBe(lost.session); expect(await authenticate(h, recovered)).not.toBeNull()
    expect(audits(h, `identity.family.fork_replay:${s0.deviceId}`).length).toBeGreaterThan(0)
    expect((await refresh(h, recovered.refresh)).status).toBe(200); expect(events).toHaveLength(0)
  })

  test('a lost fork reply is not collectable after three minutes', async () => {
    const { h, s0 } = await boot()
    sessionOf(await refresh(h, s0.refresh)); h.clock.advance(11 * SECOND); sessionOf(await refresh(h, s0.refresh)); h.clock.advance(3 * MINUTE + SECOND)
    const late = await refresh(h, s0.refresh); expect(late.status).toBe(401); expect(errorOf(late)).toMatchObject({ code: 'unauthorized' }); expect(devStatus(h, s0.deviceId)).toBe('active')
  })

  test('a lost fork reply can be collected only once; a second replay is refused', async () => {
    const { h, s0 } = await boot()
    sessionOf(await refresh(h, s0.refresh)); h.clock.advance(11 * SECOND); const lost = sessionOf(await refresh(h, s0.refresh)); h.clock.advance(MINUTE)
    const first = await refresh(h, s0.refresh); expect(first.status).toBe(200); expect(sessionOf(first).refresh).toBe(lost.refresh); h.clock.advance(SECOND)
    const second = await refresh(h, s0.refresh); expect(second.status).toBe(401); expect(errorOf(second)).toMatchObject({ code: 'unauthorized' })
    expect(audits(h, `identity.family.fork_replay:${s0.deviceId}`)).toHaveLength(1); expect((await refresh(h, lost.refresh)).status).toBe(200); expect(devStatus(h, s0.deviceId)).toBe('active')
  })

  test('a lost fork reply is not collectable once its branch was retired by the family limit', async () => {
    const { h, s0 } = await boot(); let { retired, current } = await rotateChain(h, s0.refresh, 5)
    h.clock.advance(11 * SECOND); sessionOf(await refresh(h, retired[0]!)); h.clock.advance(SECOND); current = sessionOf(await refresh(h, current)).refresh
    for (const token of retired.slice(1, 4)) { h.clock.advance(SECOND); expect((await refresh(h, token)).status).toBe(200) }
    expect((await refresh(h, current)).status).toBe(200); h.clock.advance(15 * SECOND)
    expect((await refresh(h, retired[0]!)).status).toBe(401); expect(audits(h, `identity.family.fork_replay:${s0.deviceId}`)).toHaveLength(0)
  })

  test('a lost fork reply is not collectable after logout', async () => {
    const { h, s0 } = await boot(), s1 = sessionOf(await refresh(h, s0.refresh))
    h.clock.advance(11 * SECOND); sessionOf(await refresh(h, s0.refresh)); h.clock.advance(MINUTE)
    expect((await http(h, 'POST', 'session/logout', undefined, { cookie: s1.cookie })).status).toBe(200)
    expect((await refresh(h, s0.refresh)).status).toBe(401); expect(audits(h, `identity.family.fork_replay:${s0.deviceId}`)).toHaveLength(0)
  })

  test('a lost fork reply is not collectable once the device is revoked', async () => {
    const { h, s0 } = await boot()
    sessionOf(await refresh(h, s0.refresh)); h.clock.advance(11 * SECOND); sessionOf(await refresh(h, s0.refresh)); h.clock.advance(MINUTE)
    h.admin.revokeDevice(s0.deviceId, 'lost phone'); const late = await refresh(h, s0.refresh)
    expect(late.status).toBe(401); expect(late.setCookies.every(l => l.includes('Max-Age=0'))).toBe(true)
  })

  test('a device keeps at most four branches; the least recently used one is retired alone', async () => {
    const { h, s0, events } = await boot(), { retired, current } = await rotateChain(h, s0.refresh, 5); h.clock.advance(11 * SECOND)
    const branches = []
    for (const token of retired.slice(0, 4)) { h.clock.advance(SECOND); const res = await refresh(h, token); expect(res.status).toBe(200); branches.push(sessionOf(res)) }
    expect((await refresh(h, current)).status).toBe(401); expect(events.every(e => e.browserSessionId !== undefined && e.reason === 'family_limit')).toBe(true)
    expect(devStatus(h, s0.deviceId)).toBe('active'); for (const b of branches) expect(await authenticate(h, b)).not.toBeNull()
  })

  test('an idle branch expires alone while another branch of the device is in use', async () => {
    const { h, s0 } = await boot(), s1 = sessionOf(await refresh(h, s0.refresh)); h.clock.advance(11 * SECOND)
    const idle = sessionOf(await refresh(h, s0.refresh)); let active = s1.refresh
    for (let day = 1; day <= 8; day += 1) { h.clock.advance(DAY); const res = await refresh(h, active); expect(res.status).toBe(200); active = sessionOf(res).refresh }
    expect((await refresh(h, idle.refresh)).status).toBe(401); expect(devStatus(h, s0.deviceId)).toBe('active'); expect((await refresh(h, active)).status).toBe(200)
  })

  test('grace window: a retried request within it gets the same successor, nothing is revoked', async () => {
    const { h, s0, events } = await boot(), first = sessionOf(await refresh(h, s0.refresh)); h.clock.advance(3 * SECOND)
    const retry = await refresh(h, s0.refresh); expect(retry.status).toBe(200); const second = sessionOf(retry)
    expect(second.refresh).toBe(first.refresh); expect(second.session).toBe(first.session); expect(events).toHaveLength(0); expect((await refresh(h, first.refresh)).status).toBe(200)
  })

  test('grace window: concurrent refreshes with one token agree on a single successor', async () => {
    const { h, s0 } = await boot(), results = await Promise.all([refresh(h, s0.refresh), refresh(h, s0.refresh), refresh(h, s0.refresh)])
    expect(results.every(r => r.status === 200)).toBe(true); expect(new Set(results.map(r => sessionOf(r).refresh)).size).toBe(1)
  })

  test('grace window covers only the immediately previous token; an older one forks', async () => {
    const { h, s0 } = await boot(), s1 = sessionOf(await refresh(h, s0.refresh)), s2 = sessionOf(await refresh(h, s1.refresh)), older = await refresh(h, s0.refresh)
    expect(older.status).toBe(200); expect(sessionOf(older).refresh).not.toBe(s2.refresh); expect(devStatus(h, s0.deviceId)).toBe('active')
  })

  test('refresh needs an allowed Origin and a cookie', async () => {
    const { h, s0 } = await boot()
    expect((await refresh(h, s0.refresh, { origin: 'https://evil.test' })).status).toBe(403)
    expect((await refresh(h, s0.refresh, { origin: null })).status).toBe(403)
    expect((await http(h, 'POST', 'session/refresh')).status).toBe(401)
    expect((await refresh(h, 'xr1.not-a-real-token')).status).toBe(401)
  })

  test('a pending device cannot refresh into a session', async () => {
    const { h, s0 } = await boot(undefined, { confirm: true }); expect((await refresh(h, s0.refresh)).status).toBe(202)
  })
})

describe('expiry', () => {
  test('a browser session lasts five minutes; refresh mints a new one', async () => {
    const { h, s0 } = await boot(); h.clock.advance(5 * MINUTE + SECOND)
    expect(await authenticate(h, s0)).toBeNull(); expect(await authenticate(h, sessionOf(await refresh(h, s0.refresh)))).not.toBeNull()
  })

  test('7 days of inactivity expire the device', async () => {
    const { h, s0, events } = await boot(); h.clock.advance(7 * DAY + SECOND)
    expect((await refresh(h, s0.refresh)).status).toBe(401); expect(events.some(e => e.reason === 'expired')).toBe(true)
  })

  test('a device that keeps refreshing still ends at 30 days', async () => {
    const { h, s0 } = await boot(); let current = s0.refresh
    for (let day = 1; day <= 29; day += 1) {
      h.clock.advance(DAY); const res = await refresh(h, current); expect(res.status).toBe(200); current = sessionOf(res).refresh
      const maxAge = Number(/Max-Age=(\d+)/.exec(res.setCookies.find(l => l.startsWith('__Host-xerxes_refresh=')) ?? '')?.[1])
      expect(maxAge).toBeLessThanOrEqual(7 * 86_400); expect(maxAge).toBeLessThanOrEqual((30 - day) * 86_400)
    }
    h.clock.advance(DAY); expect((await refresh(h, current)).status).toBe(401)
  })

  test('limits can be tightened but not raised', async () => {
    const { h, s0 } = await boot({ limits: { inactivityMs: 1000 } }); h.clock.advance(2 * SECOND); expect((await refresh(h, s0.refresh)).status).toBe(401)
    const { paths } = tempPaths()
    await expect(createHubIdentity({ paths, signerFingerprint: FINGERPRINT, limits: { absoluteMs: 365 * DAY } })).rejects.toThrow(RangeError)
    await expect(createHubIdentity({ paths, signerFingerprint: 'not-hex' })).rejects.toThrow(RangeError)
  })
})

describe('authenticate', () => {
  test('checks the exact Origin', async () => {
    const { h, s0: s } = await boot()
    for (const bad of ['https://evil.test', 'null', `${ORIGIN}/`, 'https://hub.test:444', 'http://hub.test']) expect(await authenticate(h, s, bad)).toBeNull()
    for (const ok of [ORIGIN, 'http://localhost:5173', 'http://127.0.0.1:7777', null]) expect(await authenticate(h, s, ok)).not.toBeNull()
  })

  test('rejects missing, forged and refresh-token-as-session cookies', async () => {
    const { h, s0: s } = await boot()
    for (const cookie of [undefined, sessionCookie('xs1.forged'), sessionCookie(s.refresh), `__Host-xerxes_session=${'x'.repeat(500)}`]) {
      expect(await h.identity.authenticate({ method: 'GET', url: ORIGIN, ...(cookie === undefined ? {} : { cookie }) })).toBeNull()
    }
  })

  test('HTTP authentication needs the CSRF header on mutating routes only', async () => {
    const { h, s0: s } = await boot(), noCsrf = await http(h, 'POST', 'push/unsubscribe', {}, { cookie: s.cookie })
    expect(noCsrf.status).toBe(403); expect(errorOf(noCsrf).message).toContain('csrf')
    expect((await http(h, 'POST', 'push/unsubscribe', {}, { cookie: s.cookie, csrf: 'wrong' })).status).toBe(403)
    expect((await http(h, 'POST', 'push/unsubscribe', {}, { cookie: s.cookie, csrf: s.csrf })).status).toBe(200)
    const read = await http(h, 'GET', 'session', undefined, { cookie: s.cookie })
    expect(read.status).toBe(200); expect(read.json.csrf_token).toBe(s.csrf); expect((read.json.user as { owner: boolean }).owner).toBe(true)
  })

  test('a CSRF token from another session does not work', async () => {
    const { h, s0: a } = await boot(), b = await pairDevice(h)
    expect((await http(h, 'POST', 'push/unsubscribe', {}, { cookie: a.cookie, csrf: b.csrf })).status).toBe(403)
  })

  test('unauthenticated protected routes are 401; foreign Origin is 403', async () => {
    const { h, s0: s } = await boot()
    expect((await http(h, 'GET', 'session')).status).toBe(401); expect((await http(h, 'GET', 'devices')).status).toBe(401)
    expect((await http(h, 'GET', 'session', undefined, { cookie: s.cookie, origin: 'https://evil.test' })).status).toBe(403)
  })
})

describe('logout', () => {
  test('revokes the device, clears cookies and notifies listeners', async () => {
    const { h, s0: s, events } = await boot(), out = await http(h, 'POST', 'session/logout', undefined, { cookie: s.cookie })
    expect(out.status).toBe(200); expect(out.setCookies.every(l => l.includes('Max-Age=0'))).toBe(true)
    expect(await authenticate(h, s)).toBeNull(); expect((await refresh(h, s.refresh)).status).toBe(401)
    expect(events.some(e => e.reason === 'logout' && e.deviceId === s.deviceId)).toBe(true)
  })

  test('requires an Origin so another site cannot log a user out', async () => {
    const { h, s0: s } = await boot()
    expect((await http(h, 'POST', 'session/logout', undefined, { cookie: s.cookie, origin: null })).status).toBe(403)
    expect(await authenticate(h, s)).not.toBeNull()
  })
})

describe('revocation', () => {
  test('revokeDevice fires listeners synchronously and authenticate returns null', async () => {
    const { h, s0: s, events, stop } = await boot(), ctx = must(await authenticate(h, s)); h.admin.revokeDevice(s.deviceId, 'lost phone')
    expect(events.length).toBeGreaterThanOrEqual(2)
    expect(events.some(e => e.deviceId === s.deviceId && e.browserSessionId === undefined && e.reason === 'lost phone')).toBe(true)
    expect(events.some(e => e.browserSessionId === ctx.browserSessionId)).toBe(true); expect(events.every(e => e.principalId === h.ownerId)).toBe(true)
    expect(await authenticate(h, s)).toBeNull(); expect((await refresh(h, s.refresh)).status).toBe(401)
    const count = events.length; stop(); h.admin.revokeDevice((await pairDevice(h)).deviceId); expect(events).toHaveLength(count)
  })

  test('revoking an unknown device is a not_found; revoking twice is quiet', async () => {
    const { h, s0: s } = await boot(); expect(errorCode(() => h.admin.revokeDevice('dev_missing'))).toBe('not_found')
    h.admin.revokeDevice(s.deviceId); const events: RevocationEvent[] = []; h.identity.onRevoked(e => events.push(e))
    h.admin.revokeDevice(s.deviceId); expect(events).toHaveLength(0)
  })

  test('revokeUser kills that user everywhere and spares others; the owner cannot be revoked', async () => {
    const { h, s0: owner, events } = await boot(), guest = await inviteUser(h, { workspaceId: 'w1', role: 'viewer' }); h.admin.revokeUser(guest.userId)
    expect(events.some(e => e.principalId === guest.userId && e.deviceId === guest.deviceId)).toBe(true)
    expect(await authenticate(h, guest)).toBeNull(); expect((await refresh(h, guest.refresh)).status).toBe(401); expect(await authenticate(h, owner)).not.toBeNull()
    expect(errorCode(() => h.admin.revokeUser(h.ownerId))).toBe('conflict'); expect(h.admin.listUsers().find(u => u.id === guest.userId)?.revoked).toBe(true)
  })

  test('revokeAll closes every device', async () => {
    const { h, s0: a, events } = await boot(), b = await pairDevice(h), guest = await inviteUser(h, { workspaceId: 'w1', role: 'viewer' }); h.admin.revokeAll()
    for (const s of [a, b, guest]) { expect(await authenticate(h, s)).toBeNull(); expect(events.some(e => e.deviceId === s.deviceId)).toBe(true) }
    expect(h.admin.listDevices()).toHaveLength(0)
  })

  test('a throwing listener does not stop the others and is reported', async () => {
    const errors: unknown[] = [], seen: string[] = [], { h, s0: s } = await boot({ onListenerError: e => errors.push(e) })
    h.identity.onRevoked(() => { throw new Error('socket already closed') }); h.identity.onRevoked(e => seen.push(e.reason))
    h.admin.revokeDevice(s.deviceId, 'boom'); expect(seen).toContain('boom'); expect(errors.length).toBeGreaterThan(0); expect(await authenticate(h, s)).toBeNull()
  })

  test('revocations written by another process (the CLI) are announced on sync', async () => {
    const { h, s0: s, events } = await boot(), cli = await secondInstance(h)
    h.admin.syncRevocations(); expect(events).toHaveLength(0); cli.admin.revokeDevice(s.deviceId, 'revoked from cli')
    expect(await authenticate(h, s)).toBeNull(); h.admin.syncRevocations()
    expect(events.some(e => e.deviceId === s.deviceId && e.reason === 'revoked from cli')).toBe(true)
    const count = events.length; h.admin.syncRevocations(); expect(events).toHaveLength(count)
  })

  test('devices can be listed and revoked over HTTP by their owner', async () => {
    const { h, s0: a } = await boot(undefined, { label: 'Phone A' }), b = await pairDevice(h, { label: 'Phone B' })
    const devices = (await http(h, 'GET', 'devices', undefined, { cookie: a.cookie })).json.devices as { id: string; current: boolean; label: string }[]
    expect(devices.map(d => d.label).sort()).toEqual(['Phone A', 'Phone B']); expect(devices.find(d => d.id === a.deviceId)?.current).toBe(true)
    expect((await http(h, 'POST', 'devices/revoke', { device_id: b.deviceId }, { cookie: a.cookie, csrf: a.csrf })).status).toBe(200)
    expect(await authenticate(h, b)).toBeNull(); expect(await authenticate(h, a)).not.toBeNull()
  })

  test('a guest cannot revoke or list the owner devices', async () => {
    const { h, s0: owner } = await boot(), guest = await inviteUser(h, { workspaceId: 'w1', role: 'operator' })
    expect((await http(h, 'POST', 'devices/revoke', { device_id: owner.deviceId }, { cookie: guest.cookie, csrf: guest.csrf })).status).toBe(403)
    expect(await authenticate(h, owner)).not.toBeNull()
    expect(((await http(h, 'GET', 'devices?all=1', undefined, { cookie: guest.cookie })).json.devices as { user_id: string }[]).every(d => d.user_id === guest.userId)).toBe(true)
  })
})
