// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, describe, expect, test } from 'bun:test'
import { createHash, generateKeyPairSync, randomBytes, sign, type KeyObject } from 'node:crypto'

import { decodeCbor, parseAuthData } from '../src/hub/identity/webauthn.js'
import { MINUTE, ORIGIN, RP_ID, SECOND, authenticate, b64u, cleanupAll, errorCode, errorOf, http, makeHarness, must, pairDevice, type BrowserSession, type Harness, type HttpResult } from './hubIdentityHarness.js'

afterEach(cleanupAll)

type Cbor = number | string | Uint8Array | Cbor[] | Map<Cbor, Cbor>
const UP = 0x01, UV = 0x04, AT = 0x40
function head(major: number, n: number): Buffer {
  if (n < 24) return Buffer.from([(major << 5) | n])
  if (n < 256) return Buffer.from([(major << 5) | 24, n])
  const b = Buffer.alloc(3); b[0] = (major << 5) | 25; b.writeUInt16BE(n, 1); return b
}
function cbor(v: Cbor): Buffer {
  if (typeof v === 'number') return v >= 0 ? head(0, v) : head(1, -1 - v)
  if (typeof v === 'string') { const t = Buffer.from(v, 'utf8'); return Buffer.concat([head(3, t.length), t]) }
  if (v instanceof Uint8Array) return Buffer.concat([head(2, v.length), v])
  if (Array.isArray(v)) return Buffer.concat([head(4, v.length), ...v.map(cbor)])
  return Buffer.concat([head(5, v.size), ...[...v].flatMap(([k, item]) => [cbor(k), cbor(item)])])
}

interface Authenticator { readonly alg: -7 | -8; readonly privateKey: KeyObject; readonly credentialId: Buffer; signCount: number; cose: Map<Cbor, Cbor> }
function authenticator(alg: -7 | -8 = -7): Authenticator {
  const credentialId = randomBytes(32), { privateKey, publicKey } = alg === -7 ? generateKeyPairSync('ec', { namedCurve: 'prime256v1' }) : generateKeyPairSync('ed25519'), jwk = publicKey.export({ format: 'jwk' })
  const cose = alg === -7 ? new Map<Cbor, Cbor>([[1, 2], [3, -7], [-1, 1], [-2, Buffer.from(jwk.x ?? '', 'base64url')], [-3, Buffer.from(jwk.y ?? '', 'base64url')]]) : new Map<Cbor, Cbor>([[1, 1], [3, -8], [-1, 6], [-2, Buffer.from(jwk.x ?? '', 'base64url')]])
  return { alg, privateKey, credentialId, signCount: 0, cose }
}
function authData(o: { readonly rpId?: string | undefined; readonly flags: number; readonly signCount: number; readonly attested?: Authenticator | undefined }): Buffer {
  const counter = Buffer.alloc(4); counter.writeUInt32BE(o.signCount)
  const parts: Buffer[] = [createHash('sha256').update(o.rpId ?? RP_ID).digest(), Buffer.from([o.flags]), counter]
  if (o.attested) { const len = Buffer.alloc(2); len.writeUInt16BE(o.attested.credentialId.length); parts.push(Buffer.alloc(16), len, o.attested.credentialId, cbor(o.attested.cose)) }
  return Buffer.concat(parts)
}

interface Ceremony { readonly challenge?: string; readonly origin?: string; readonly rpId?: string; readonly flags?: number; readonly type?: string; readonly fmt?: string; readonly signCount?: number; readonly corruptSignature?: boolean }
const post = (h: Harness, s: BrowserSession, path: string, body: Record<string, unknown> = {}) => http(h, 'POST', path, body, { cookie: s.cookie, csrf: s.csrf })
const challengeFor = async (h: Harness, s: BrowserSession, path: string) => { const r = await post(h, s, path); expect(r.status).toBe(200); return String(r.json.challenge) }
async function register(h: Harness, s: BrowserSession, a: Authenticator, o: Ceremony = {}): Promise<HttpResult> {
  const challenge = o.challenge ?? (await challengeFor(h, s, 'passkeys/register/options')), clientData = Buffer.from(JSON.stringify({ type: o.type ?? 'webauthn.create', challenge, origin: o.origin ?? ORIGIN }))
  const data = authData({ rpId: o.rpId, flags: o.flags ?? UP | UV | AT, signCount: 0, attested: a }), attestation = cbor(new Map<Cbor, Cbor>([['fmt', o.fmt ?? 'none'], ['attStmt', new Map<Cbor, Cbor>()], ['authData', data]]))
  return post(h, s, 'passkeys/register/verify', { clientDataJSON: b64u(clientData), attestationObject: b64u(attestation), label: 'Test key' })
}
async function assertWith(h: Harness, s: BrowserSession, a: Authenticator, o: Ceremony = {}): Promise<HttpResult> {
  const challenge = o.challenge ?? (await challengeFor(h, s, 'passkeys/assert/options')); a.signCount = o.signCount ?? a.signCount + 1
  const clientData = Buffer.from(JSON.stringify({ type: o.type ?? 'webauthn.get', challenge, origin: o.origin ?? ORIGIN })), data = authData({ rpId: o.rpId, flags: o.flags ?? UP | UV, signCount: a.signCount })
  let sig = sign(a.alg === -8 ? null : 'sha256', Buffer.concat([data, createHash('sha256').update(clientData).digest()]), a.privateKey)
  if (o.corruptSignature) { sig = Buffer.from(sig); sig[sig.length - 1] = (sig[sig.length - 1] ?? 0) ^ 1 }
  return post(h, s, 'passkeys/assert/verify', { id: b64u(a.credentialId), clientDataJSON: b64u(clientData), authenticatorData: b64u(data), signature: b64u(sig) })
}
const createInvite = (h: Harness, s: BrowserSession) => post(h, s, 'invites', { workspace_id: 'w1', role: 'viewer' })
const enrolled = async (alg: -7 | -8 = -7) => { const h = await makeHarness(), s = await pairDevice(h), a = authenticator(alg); expect((await register(h, s, a)).status).toBe(201); return { h, s, a } }

describe('passkey registration', () => {
  test('ES256 and EdDSA credentials register and are listed', async () => {
    for (const alg of [-7, -8] as const) {
      const { h, s, a } = await enrolled(alg), keys = (await http(h, 'GET', 'passkeys', undefined, { cookie: s.cookie })).json.passkeys as { id: string; alg: number }[]
      expect(keys).toHaveLength(1); expect(keys[0]?.id).toBe(b64u(a.credentialId)); expect(keys[0]?.alg).toBe(alg)
    }
  })
  test('options bind the RP id to the public origin host and require user verification', async () => {
    const h = await makeHarness(), s = await pairDevice(h), r = await post(h, s, 'passkeys/register/options')
    expect(r.status).toBe(200); expect((r.json.rp as { id: string }).id).toBe(RP_ID); expect((r.json.authenticatorSelection as { userVerification: string }).userVerification).toBe('required')
    expect(r.json.attestation).toBe('none'); expect((r.json.pubKeyCredParams as { alg: number }[]).map(e => e.alg)).toEqual([-7, -8])
  })
  test('rejects a wrong RP id, a wrong origin, a wrong type and missing UV or UP', async () => {
    const h = await makeHarness(), s = await pairDevice(h)
    for (const [o, status, msg] of [[{ rpId: 'evil.test' }, 403, 'relying party'], [{ origin: 'https://evil.test' }, 403, 'origin'], [{ origin: 'http://hub.test' }, 403], [{ type: 'webauthn.get' }, 400], [{ flags: UP | AT }, 403, 'verification'], [{ flags: UV | AT }, 403], [{ fmt: 'packed' }, 400]] as [Ceremony, number, string?][]) {
      const r = await register(h, s, authenticator(), o); expect(r.status).toBe(status); if (msg) expect(errorOf(r).message).toContain(msg)
    }
    const rsa = authenticator(); rsa.cose = new Map<Cbor, Cbor>([[1, 3], [3, -257]])
    expect((await register(h, s, rsa)).status).toBe(400); expect((await http(h, 'GET', 'passkeys', undefined, { cookie: s.cookie })).json.passkeys).toEqual([])
  })
  test('a challenge is single use, even when the first attempt failed', async () => {
    const h = await makeHarness(), s = await pairDevice(h), a = authenticator(), ch = await challengeFor(h, s, 'passkeys/register/options')
    expect((await register(h, s, a, { challenge: ch, flags: UP | AT })).status).toBe(403)
    const retry = await register(h, s, a, { challenge: ch }); expect(retry.status).toBe(401); expect(errorOf(retry).message).toContain('challenge')
    const fresh = await challengeFor(h, s, 'passkeys/register/options'); expect((await register(h, s, a, { challenge: fresh })).status).toBe(201)
    const after = await register(h, s, a, { challenge: fresh }); expect(after.status).toBe(403); expect(errorOf(after).code).toBe('step_up_required')
  })
  test('a challenge cannot be used from another browser session', async () => {
    const h = await makeHarness(), first = await pairDevice(h), second = await pairDevice(h), challenge = await challengeFor(h, first, 'passkeys/register/options')
    expect((await register(h, second, authenticator(), { challenge })).status).toBe(401); expect((await register(h, first, authenticator(), { challenge })).status).toBe(401)
  })
  test('a challenge expires', async () => {
    const h = await makeHarness({ limits: { challengeTtlMs: SECOND } }), s = await pairDevice(h), challenge = await challengeFor(h, s, 'passkeys/register/options')
    h.clock.advance(2 * SECOND); const late = await register(h, s, authenticator(), { challenge }); expect(late.status).toBe(401); expect(errorOf(late).message).toContain('challenge')
  })
  test('registering the same credential twice is a conflict', async () => {
    const { h, s, a } = await enrolled(); expect((await assertWith(h, s, a)).status).toBe(200); expect((await register(h, s, a)).status).toBe(409)
  })
  test('the first passkey needs no step-up; a second one does', async () => {
    const { h, s, a } = await enrolled(), blocked = await post(h, s, 'passkeys/register/options')
    expect(blocked.status).toBe(403); expect(errorOf(blocked).code).toBe('step_up_required')
    expect((await assertWith(h, s, a)).status).toBe(200); expect((await register(h, s, authenticator())).status).toBe(201)
  })
  test('registration requires the CSRF header', async () => {
    const h = await makeHarness(), s = await pairDevice(h); expect((await http(h, 'POST', 'passkeys/register/options', {}, { cookie: s.cookie })).status).toBe(403)
  })
})

describe('passkey assertion and step-up', () => {
  test('without an enrolled passkey, HTTP admin actions are refused and the local API is the way', async () => {
    const h = await makeHarness(), s = await pairDevice(h), refused = await createInvite(h, s)
    expect(refused.status).toBe(403); expect(errorOf(refused).code).toBe('step_up_required'); expect(errorOf(refused).message).toContain('local admin')
    const sid = must(await authenticate(h, s)).browserSessionId; expect(errorCode(() => h.admin.requireRecentStepUp(sid))).toBe('step_up_required')
    expect(h.admin.createInvite({ createdBy: h.ownerId, workspaceId: 'w1', role: 'viewer' }).inviteId).toMatch(/^inv_/)
    expect((await post(h, s, 'passkeys/assert/options')).status).toBe(409)
  })
  test('a verified assertion unlocks sensitive HTTP actions for a limited time', async () => {
    const { h, s, a } = await enrolled(), before = await createInvite(h, s)
    expect(before.status).toBe(403); expect(errorOf(before).message).toContain('recent passkey')
    const verified = await assertWith(h, s, a); expect(verified.status).toBe(200); expect(typeof verified.json.step_up_at).toBe('string')
    const created = await createInvite(h, s); expect(created.status).toBe(201); expect(String(created.json.url)).toContain('/invite#')
    const sid = must(await authenticate(h, s)).browserSessionId
    h.admin.requireRecentStepUp(sid, MINUTE); h.clock.advance(2 * MINUTE)
    expect(errorCode(() => h.admin.requireRecentStepUp(sid, MINUTE))).toBe('step_up_required'); h.admin.requireRecentStepUp(sid, 10 * MINUTE)
  })
  test('step-up belongs to one browser session', async () => {
    const { h, s, a } = await enrolled(), other = await pairDevice(h)
    expect((await assertWith(h, s, a)).status).toBe(200); expect((await createInvite(h, s)).status).toBe(201); expect(errorOf(await createInvite(h, other)).code).toBe('step_up_required')
  })
  test('a failed assertion grants nothing', async () => {
    const { h, s, a } = await enrolled(), sid = must(await authenticate(h, s)).browserSessionId, statuses: number[] = []
    for (const [auth, o] of [[a, { rpId: 'evil.test' }], [a, { origin: 'https://evil.test' }], [a, { flags: UP }], [a, { flags: UV }], [a, { corruptSignature: true }], [a, { type: 'webauthn.create' }], [authenticator(), {}]] as [Authenticator, Ceremony][])
      statuses.push((await assertWith(h, s, auth, o)).status)
    expect(statuses).toEqual([403, 403, 403, 403, 401, 400, 401])
    expect(errorCode(() => h.admin.requireRecentStepUp(sid))).toBe('step_up_required'); expect(errorOf(await createInvite(h, s)).code).toBe('step_up_required')
  })
  test('a replayed assertion challenge is refused', async () => {
    const { h, s, a } = await enrolled(), challenge = await challengeFor(h, s, 'passkeys/assert/options')
    expect((await assertWith(h, s, a, { challenge })).status).toBe(200)
    const replay = await assertWith(h, s, a, { challenge }); expect(replay.status).toBe(401); expect(errorOf(replay).message).toContain('challenge')
  })
  test('the signature counter must increase once it is in use', async () => {
    const { h, s, a } = await enrolled()
    expect((await assertWith(h, s, a, { signCount: 5 })).status).toBe(200)
    const cloned = await assertWith(h, s, a, { signCount: 5 }); expect(cloned.status).toBe(403); expect(errorOf(cloned).message).toContain('counter')
    expect((await assertWith(h, s, a, { signCount: 4 })).status).toBe(403); expect((await assertWith(h, s, a, { signCount: 6 })).status).toBe(200)
  })
  test('authenticators without a counter (always 0) are accepted', async () => {
    const { h, s, a } = await enrolled(); expect((await assertWith(h, s, a, { signCount: 0 })).status).toBe(200); expect((await assertWith(h, s, a, { signCount: 0 })).status).toBe(200)
  })
  test('EdDSA assertions verify', async () => {
    const { h, s, a } = await enrolled(-8); expect((await assertWith(h, s, a)).status).toBe(200); expect((await createInvite(h, s)).status).toBe(201)
  })
  test('removing a passkey needs step-up and returns the user to the local-only path', async () => {
    const { h, s, a } = await enrolled(), id = b64u(a.credentialId)
    expect((await post(h, s, 'passkeys/remove', { id })).status).toBe(403); expect((await assertWith(h, s, a)).status).toBe(200); expect((await post(h, s, 'passkeys/remove', { id })).status).toBe(200)
    expect((await http(h, 'GET', 'passkeys', undefined, { cookie: s.cookie })).json.passkeys).toEqual([]); expect(errorOf(await createInvite(h, s)).code).toBe('step_up_required')
  })
  test('enrolment and step-up are audited without credential material', async () => {
    const { h, s, a } = await enrolled(); expect((await assertWith(h, s, a)).status).toBe(200)
    const actions = h.admin.listAudit().map(e => e.action)
    expect(actions.some(x => x.startsWith('identity.passkey.register:'))).toBe(true); expect(actions).toContain('identity.passkey.step_up')
    expect(JSON.stringify(h.admin.listAudit())).not.toContain(b64u(a.credentialId)); expect(h.admin.verifyAuditChain().ok).toBe(true)
  })
})

describe('CBOR and authenticator data parsing', () => {
  test('decodes integers, text, bytes, arrays and maps', () => {
    const map = decodeCbor(Buffer.from('a1626964182a', 'hex'))
    expect(map instanceof Map && map.get('id')).toBe(42); expect(decodeCbor(Buffer.from('3863', 'hex'))).toBe(-100)
    expect(decodeCbor(cbor([1, 'a', Buffer.from([1, 2])]))).toEqual([1, 'a', new Uint8Array([1, 2])])
  })
  test('refuses malformed or unsupported input', () => {
    for (const [name, hex] of [['trailing bytes', '0000'], ['indefinite length', '9f01ff'], ['tag', 'c101'], ['float', 'f90000'], ['duplicate key', 'a2616101616102'], ['truncated byte string', '4401'], ['truncated input', ''], ['too deep', '81'.repeat(12) + '00']] as [string, string][])
      expect([name, errorCode(() => decodeCbor(Buffer.from(hex, 'hex')))]).toEqual([name, 'invalid_request'])
  })
  test('authenticator data parsing checks lengths', () => {
    expect(errorCode(() => parseAuthData(new Uint8Array(10)))).toBe('invalid_request')
    const plain = parseAuthData(authData({ flags: UP | UV, signCount: 7 })), a = authenticator()
    expect(plain.signCount).toBe(7); expect(plain.credential).toBeUndefined(); expect(errorCode(() => parseAuthData(authData({ flags: UP | UV | AT, signCount: 0 })))).toBe('invalid_request')
    expect(Buffer.from(parseAuthData(authData({ flags: UP | UV | AT, signCount: 0, attested: a })).credential?.id ?? []).equals(a.credentialId)).toBe(true)
  })
})
