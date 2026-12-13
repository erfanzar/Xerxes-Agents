// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, describe, expect, test } from 'bun:test'

import { AUDIT_GENESIS_HASH, looksLikeSecret } from '../src/hub/identity/audit.js'
import type { HubAuditInput } from '../src/hub/identityPort.js'
import { cleanupAll, makeHarness, pairDevice, raw } from './hubIdentityHarness.js'

afterEach(cleanupAll)

const HASH = 'ab'.repeat(32), actor = { principal_kind: 'user', principal_id: 'u1', display_name: 'Una' } as const
const record = (overrides: Partial<HubAuditInput> = {}): HubAuditInput => ({ actor, action: 'command.turn.submit', workspaceId: 'w1', sessionId: 's1', requestHash: HASH, decision: 'allowed', outcome: 'accepted', ...overrides })

describe('audit chain', () => {
  test('rows carry the documented fields and chain to each other', async () => {
    const h = await makeHarness()
    await h.identity.audit(record()); await h.identity.audit(record({ action: 'command.turn.cancel', decision: 'denied', outcome: 'rejected', interactionId: 'i1', submissionId: 'sub1' }))
    const events = h.admin.listAudit(), [first, second] = events.slice(-2)
    expect(first?.schema_version).toBe(1); expect(second?.sequence).toBe((first?.sequence ?? 0) + 1); expect(second?.previous_hash).toBe(first?.event_hash)
    expect(second?.interaction_id).toBe('i1'); expect(second?.submission_id).toBe('sub1'); expect(first?.workspace_id).toBe('w1')
    expect(first?.event_hash).toMatch(/^[0-9a-f]{64}$/); expect(Date.parse(first?.occurred_at ?? '')).toBe(h.clock.now())
    expect(h.admin.listAudit()[0]?.previous_hash).toBe(AUDIT_GENESIS_HASH)
    const verified = h.admin.verifyAuditChain(); expect(verified.ok).toBe(true); expect(verified.ok && verified.count).toBe(events.length)
  })
  test('an empty chain verifies', async () => {
    expect((await makeHarness({ owner: false })).admin.verifyAuditChain()).toEqual({ ok: true, count: 0, headHash: AUDIT_GENESIS_HASH })
  })
  test('identity actions are audited and the chain stays valid', async () => {
    const h = await makeHarness(), s = await pairDevice(h); h.admin.revokeDevice(s.deviceId); const actions = h.admin.listAudit().map(e => e.action)
    for (const prefix of ['identity.owner.bootstrap:', 'identity.pairing.create:', 'identity.pairing.consume:']) expect(actions.some(a => a.startsWith(prefix))).toBe(true)
    expect(actions).toContain(`identity.device.revoke:${s.deviceId}`); expect(h.admin.verifyAuditChain().ok).toBe(true)
  })
  test('the table refuses UPDATE and DELETE', async () => {
    const h = await makeHarness(); await h.identity.audit(record()); const db = raw(h)
    expect(() => db.run("UPDATE hub_audit_events SET action = 'x' WHERE sequence = 1")).toThrow(); expect(() => db.run('DELETE FROM hub_audit_events WHERE sequence = 1')).toThrow(); expect(h.admin.verifyAuditChain().ok).toBe(true)
  })
  test('editing a row is detected', async () => {
    const h = await makeHarness(); for (const action of ['command.turn.submit', 'command.turn.cancel', 'command.goal.set']) await h.identity.audit(record({ action }))
    raw(h).run('DROP TRIGGER hub_audit_no_update'); const target = h.admin.listAudit().find(e => e.action === 'command.turn.cancel')
    raw(h).run("UPDATE hub_audit_events SET decision = 'denied' WHERE sequence = ?", [target?.sequence ?? 0])
    expect(h.admin.verifyAuditChain()).toEqual({ ok: false, sequence: target?.sequence ?? -1, reason: 'event_hash_mismatch' })
  })
  test('re-hashing an edited row still breaks the next link', async () => {
    const h = await makeHarness(); await h.identity.audit(record()); await h.identity.audit(record({ action: 'command.turn.cancel' }))
    raw(h).run('DROP TRIGGER hub_audit_no_update'); raw(h).run('UPDATE hub_audit_events SET event_hash = ? WHERE sequence = ?', ['f'.repeat(64), h.admin.listAudit().at(-2)?.sequence ?? 0])
    expect(h.admin.verifyAuditChain().ok).toBe(false)
  })
  test('deleting or reordering a middle row is detected', async () => {
    const h = await makeHarness(); for (let i = 0; i < 3; i += 1) await h.identity.audit(record({ action: `command.step.${i}` }))
    raw(h).run('DROP TRIGGER hub_audit_no_delete'); raw(h).run('DELETE FROM hub_audit_events WHERE sequence = ?', [h.admin.listAudit().find(e => e.action === 'command.step.1')?.sequence ?? 0])
    const result = h.admin.verifyAuditChain(); expect(result.ok).toBe(false); expect(!result.ok && result.reason).toBe('sequence_gap')
  })
  test('a write failure rejects instead of being swallowed', async () => {
    const h = await makeHarness(); h.identity.close(); await expect(h.identity.audit(record())).rejects.toThrow()
  })
  test('invalid records are rejected', async () => {
    const h = await makeHarness(); await expect(h.identity.audit(record({ requestHash: 'not-a-hash' }))).rejects.toThrow('sha256')
    for (const bad of [{ action: '' }, { decision: 'maybe' as 'allowed' }, { outcome: 'weird' as 'accepted' }]) await expect(h.identity.audit(record(bad))).rejects.toThrow()
    expect(h.admin.verifyAuditChain().ok).toBe(true)
  })
})

describe('audit redaction', () => {
  const secrets = ['xr1.AbCdEfGhIjKlMnOpQrStUvWxYz0123456789', 'xs1.abcdefghijklmnop', 'Bearer abcdefghijklmnop', 'token=abcdef123456', 'code: 123456789', 'eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkw', '-----BEGIN PRIVATE KEY-----', 'https://hub.test/pair#eyJodWJfaWQiOiJhYmMiLCJwYWlyaW5nX2lkIjoicHIxIn0', 'aB3dE5gH7jK9mN1pQ3sT5vW7yZ9bD1fH3']
  test.each(secrets)('rejects %s in the action', async secret => { await expect((await makeHarness()).identity.audit(record({ action: `identity.thing:${secret}` }))).rejects.toThrow('secret') })
  test('rejects secrets hidden in the actor and in ids', async () => {
    const h = await makeHarness()
    await expect(h.identity.audit(record({ actor: { ...actor, display_name: 'xr1.AbCdEfGhIjKlMnOp' } }))).rejects.toThrow('secret')
    await expect(h.identity.audit(record({ sessionId: 'Bearer abcdefghijklmnop' }))).rejects.toThrow('secret'); expect(h.admin.verifyAuditChain().ok).toBe(true)
  })
  test('ordinary ids, hashes, uuids and slugs are not mistaken for secrets', () => {
    for (const fine of ['identity.pairing.create:pr_Ab3dEf9h', 'dev_Qw3Rty7uI', 'a'.repeat(64), 'f47ac10b-58cc-4372-a567-0e02b2c3d479', 'workspace-with-a-long-hyphenated-name-for-the-hub', 'Alice']) expect(looksLikeSecret(fine)).toBe(false)
  })
  test('the stored request hash is a digest, never raw arguments', async () => {
    const h = await makeHarness(), s = await pairDevice(h), dump = JSON.stringify(h.admin.listAudit())
    for (const secret of [s.code, s.refresh, s.session]) expect(dump).not.toContain(secret)
    expect(h.admin.listAudit().every(e => /^[0-9a-f]{64}$/.test(e.request_hash))).toBe(true)
  })
})
