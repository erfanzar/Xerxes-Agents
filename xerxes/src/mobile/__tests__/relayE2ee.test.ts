// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, it } from 'vitest'

import { RelayClient, RelayTokenJar, loadRelayConfig, saveRelayConfig, type RelayRawSocketFactory, type RelayRawSocketHandlers } from '../../client/relayClient.js'
import { RelayCipher, base64urlEncode, computeHelloMac, decodeEcdhPublicKey, decodeRoomKey, deriveRelaySession, generateEphemeralKeyPair, randomBase64url, verifyHelloMac, verifyTagB64 } from '../../client/relayCrypto.js'
import { decodeEncryptedFrame, decodeHostMuxBinary, encodeEncryptedFrame, encodeHostMuxBinary, encodeRelayPairFragment, normalizeRelayOrigin, parseClientTunnelMessage, parseRelayPairFragment } from '../../client/relayProtocol.js'
import { createHubHttp } from '../api.js'
import { parsePairFragment } from '../pairing.js'
import { checkPairLink } from '../repairLink.js'
import { makeMemoryStorage } from './support/mobileHarness.js'

const waitUntil = async (cond: () => boolean): Promise<void> => {
  for (let i = 0; i < 40 && !cond(); i += 1) await new Promise(r => setTimeout(r, 2))
}

describe('relayProtocol', () => {
  it('normalizes valid HTTPS and loopback origins and rejects unsafe ones', () => {
    expect([normalizeRelayOrigin('https://xerxes-rc.example.workers.dev/'), normalizeRelayOrigin('rc.xerxes.dev'), normalizeRelayOrigin('http://127.0.0.1:8787')])
      .toEqual(['https://xerxes-rc.example.workers.dev', 'https://rc.xerxes.dev', 'http://127.0.0.1:8787'])
    for (const bad of ['http://rc.xerxes.dev', 'https://user:pass@rc.xerxes.dev', 'https://rc.xerxes.dev/path', 'https://*.xerxes.dev']) expect(() => normalizeRelayOrigin(bad)).toThrow()
  })
  it('round-trips compact r1 relay QR fragments and validates in checkPairLink', () => {
    const roomId = `rm_${randomBase64url(16)}`, roomKey = randomBase64url(32), pairingId = 'pr_abcdef12', code = randomBase64url(16)
    const fragment = encodeRelayPairFragment({ roomId, roomKey, pairingId, code }), url = `https://xerxes-rc.example.workers.dev/pair#${fragment}`
    expect(url.length).toBeLessThanOrEqual(213)
    expect(parseRelayPairFragment(`#${fragment}`)).toEqual({ roomId, roomKey, pairingId, code })
    expect(parsePairFragment(`#${fragment}`)).toEqual({ pairingId, code, relay: { roomId, roomKey } })
    expect(checkPairLink(url, 'https://xerxes-rc.example.workers.dev')).toEqual({ ok: true, href: url })
    expect(checkPairLink(url, 'https://other.workers.dev').ok).toBe(false)
  })
  it('round-trips binary encrypted and host-multiplexed frames and rejects malformed bytes', () => {
    const ct = new Uint8Array(32).fill(0xab), enc = encodeEncryptedFrame(42, ct)
    expect(decodeEncryptedFrame(enc)).toMatchObject({ seq: 42, ciphertext: ct })
    expect(decodeHostMuxBinary(encodeHostMuxBinary('c_phone1', enc))).toMatchObject({ clientId: 'c_phone1', payload: enc })
    const bad = new Uint8Array(enc); bad[0] = 99
    expect(decodeEncryptedFrame(bad)).toBeUndefined(); expect(decodeHostMuxBinary(new Uint8Array([0]))).toBeUndefined()
  })
})

describe('relayCrypto (xerxes-e2ee-v1)', () => {
  async function handshakePair(roomId = `rm_${randomBase64url(16)}`) {
    const roomKey = decodeRoomKey(randomBase64url(32))!
    const [clientPair, hostPair] = await Promise.all([generateEphemeralKeyPair(), generateEphemeralKeyPair()])
    const clientNonceB64 = randomBase64url(16), serverNonceB64 = randomBase64url(16)
    const mac = await computeHelloMac(roomKey, roomId, clientPair.publicKeyB64, clientNonceB64)
    expect(await verifyHelloMac(roomKey, roomId, clientPair.publicKeyB64, clientNonceB64, base64urlEncode(mac))).toBe(true)
    const common = { roomKey, roomId, clientPkB64: clientPair.publicKeyB64, clientNonceB64, serverPkB64: hostPair.publicKeyB64, serverNonceB64 }
    const clientDerived = await deriveRelaySession({ ...common, role: 'client', localPrivateKey: clientPair.privateKey, peerPublicKeyRaw: hostPair.publicKeyRaw })
    const hostDerived = await deriveRelaySession({ ...common, role: 'host', localPrivateKey: hostPair.privateKey, peerPublicKeyRaw: clientPair.publicKeyRaw })
    return { roomId, clientPair, clientNonceB64, serverNonceB64, clientDerived, hostDerived }
  }
  it('derives matching verification tags and encrypts/decrypts bidirectionally', async () => {
    const { clientDerived, hostDerived } = await handshakePair()
    expect(verifyTagB64(clientDerived.serverVerifyB64, hostDerived.serverVerifyB64)).toBe(true)
    expect(verifyTagB64(clientDerived.clientVerifyB64, hostDerived.clientVerifyB64)).toBe(true)
    expect(await hostDerived.cipher.decryptFrame(await clientDerived.cipher.encryptText('hello from phone'))).toBe('hello from phone')
    expect(await clientDerived.cipher.decryptFrame(await hostDerived.cipher.encryptText('hello from mac'))).toBe('hello from mac')
  })
  it('rejects wrong roomKey, MITM public key substitution, tampering, replays, reordering, and reflection', async () => {
    const { roomId, clientPair, clientNonceB64, serverNonceB64, clientDerived, hostDerived } = await handshakePair()
    const wrongKey = decodeRoomKey(randomBase64url(32))!, badMac = await computeHelloMac(wrongKey, roomId, clientPair.publicKeyB64, clientNonceB64)
    expect(await verifyHelloMac(decodeRoomKey(randomBase64url(32))!, roomId, clientPair.publicKeyB64, clientNonceB64, base64urlEncode(badMac))).toBe(false)
    const mitmPair = await generateEphemeralKeyPair()
    const mitmDerived = await deriveRelaySession({ roomKey: wrongKey, roomId, role: 'host', localPrivateKey: mitmPair.privateKey, peerPublicKeyRaw: clientPair.publicKeyRaw, clientPkB64: clientPair.publicKeyB64, clientNonceB64, serverPkB64: mitmPair.publicKeyB64, serverNonceB64 })
    expect(verifyTagB64(clientDerived.serverVerifyB64, mitmDerived.serverVerifyB64)).toBe(false)
    const f1 = await clientDerived.cipher.encryptText('secret payload'), tampered = new Uint8Array(f1)
    tampered[tampered.byteLength - 1] = (tampered[tampered.byteLength - 1] ?? 0) ^ 0xff
    await expect(hostDerived.cipher.decryptFrame(tampered)).rejects.toThrow(/authentication failed/i)
    await expect(clientDerived.cipher.decryptFrame(f1)).rejects.toThrow(/authentication failed/i)
    const f2 = await clientDerived.cipher.encryptText('second message')
    await expect(hostDerived.cipher.decryptFrame(f2)).rejects.toThrow(/sequence/i)
    expect(await hostDerived.cipher.decryptFrame(f1)).toBe('secret payload')
    await expect(hostDerived.cipher.decryptFrame(f1)).rejects.toThrow(/sequence/i)
    expect(await hostDerived.cipher.decryptFrame(f2)).toBe('second message')
  })
})

describe('RelayClient + RelayTokenJar', () => {
  it('persists config/tokens and clears tokens when switching rooms', () => {
    const storage = makeMemoryStorage(), room1 = `rm_${randomBase64url(16)}`, room2 = `rm_${randomBase64url(16)}`, key = randomBase64url(32)
    saveRelayConfig(storage, { origin: 'https://rc.xerxes.dev', roomId: room1, roomKey: key })
    expect(loadRelayConfig(storage, 'https://rc.xerxes.dev')).toEqual({ origin: 'https://rc.xerxes.dev', roomId: room1, roomKey: key })
    expect(loadRelayConfig(storage, 'https://other.xerxes.dev')).toBeUndefined()
    const jar1 = new RelayTokenJar(storage, room1)
    jar1.apply([{ name: '__Host-xerxes_session', value: 'xs1.abc', maxAge: 300 }, { name: '__Host-xerxes_refresh', value: 'xr1.xyz', maxAge: 604800 }])
    expect(jar1.header()).toBe('__Host-xerxes_session=xs1.abc; __Host-xerxes_refresh=xr1.xyz')
    const key2 = randomBase64url(32); saveRelayConfig(storage, { origin: 'https://rc.xerxes.dev', roomId: room1, roomKey: key2 })
    expect(jar1.header()).toBeUndefined()
    const tabA = new RelayTokenJar(storage, room1), tabB = new RelayTokenJar(storage, room1)
    tabA.apply([{ name: '__Host-xerxes_refresh', value: 'xr1.rotated', maxAge: 604800 }])
    expect(tabB.header(['__Host-xerxes_refresh'])).toBe('__Host-xerxes_refresh=xr1.rotated')
    saveRelayConfig(storage, { origin: 'https://rc.xerxes.dev', roomId: room2, roomKey: key2 })
    expect(new RelayTokenJar(storage, room2).header()).toBeUndefined()
  })
  it('completes E2EE handshake and tunnels HubHttp + virtual HubConnection WebSocket', async () => {
    const storage = makeMemoryStorage(), roomId = `rm_${randomBase64url(16)}`, roomKeyB64 = randomBase64url(32), roomKey = decodeRoomKey(roomKeyB64)!
    let hostCipher: RelayCipher | undefined, expectedClientVerify: string | undefined, clientHandlers: RelayRawSocketHandlers | undefined, chain = Promise.resolve()
    const sendFromHost = (msg: object) => {
      if (!hostCipher || !clientHandlers) return
      const cipher = hostCipher, handlers = clientHandlers, text = JSON.stringify(msg)
      chain = chain.then(async () => handlers.binary(await cipher.encryptText(text)))
    }
    const fakeFactory: RelayRawSocketFactory = (_url, handlers) => {
      clientHandlers = handlers
      queueMicrotask(() => { handlers.open(); handlers.text(JSON.stringify({ v: 1, t: 'host_status', online: true })) })
      return {
        sendText: raw => {
          const m = JSON.parse(raw) as Record<string, unknown>
          if (m.t === 'hello') void (async () => {
            const pk = String(m.pk), n = String(m.n)
            expect(await verifyHelloMac(roomKey, roomId, pk, n, String(m.mac))).toBe(true)
            const hostPair = await generateEphemeralKeyPair(), serverNonce = randomBase64url(16)
            const d = await deriveRelaySession({ roomKey, roomId, role: 'host', localPrivateKey: hostPair.privateKey, peerPublicKeyRaw: decodeEcdhPublicKey(pk)!, clientPkB64: pk, clientNonceB64: n, serverPkB64: hostPair.publicKeyB64, serverNonceB64: serverNonce })
            hostCipher = d.cipher; expectedClientVerify = d.clientVerifyB64
            handlers.text(JSON.stringify({ v: 1, t: 'hello_ack', pk: hostPair.publicKeyB64, n: serverNonce, verify: d.serverVerifyB64 }))
          })()
          else if (m.t === 'finish') expect(verifyTagB64(expectedClientVerify!, String(m.verify))).toBe(true)
        },
        sendBinary: data => void (async () => {
          const inner = parseClientTunnelMessage(await hostCipher!.decryptFrame(data))!
          if (inner.ch === 'http_req' && inner.path === '/api/hub/v1/session/refresh') {
            sendFromHost({ ch: 'http_res', id: inner.id, status: 200, body: { csrf_token: 'csrf-123', session_expires_at: new Date(Date.now() + 300_000).toISOString() }, cookies: [{ name: '__Host-xerxes_session', value: 'xs1.live', maxAge: 300 }] })
          } else if (inner.ch === 'ws_open') { expect(inner.cookie).toBe('__Host-xerxes_session=xs1.live'); sendFromHost({ ch: 'ws_opened', sid: inner.sid }) }
          else if (inner.ch === 'ws_msg') sendFromHost({ ch: 'ws_msg', sid: inner.sid, data: `echo:${inner.data}` })
          else if (inner.ch === 'ping') sendFromHost({ ch: 'pong', id: inner.id })
        })(),
        close: (code, reason) => { handlers.close(code ?? 1000, reason ?? '') },
      }
    }
    const relay = new RelayClient({ config: { origin: 'https://rc.xerxes.dev', roomId, roomKey: roomKeyB64 }, storage, socketFactory: fakeFactory })
    expect(await createHubHttp(relay.fetch).refresh()).toEqual({ status: 'ok', csrfToken: 'csrf-123' })
    expect(relay.tokenJar.header(['__Host-xerxes_session'])).toBe('__Host-xerxes_session=xs1.live')
    const received: string[] = []; let opened = false
    const sock = relay.socketFactory('wss://rc.xerxes.dev/api/hub/v1/ws', { open: () => { opened = true }, message: d => { received.push(d) }, binary: () => undefined, close: () => undefined, error: () => undefined })
    await waitUntil(() => opened); expect(opened).toBe(true)
    sock.send('{"v":1,"kind":"request","id":"1","method":"hub.hello","params":{}}')
    await waitUntil(() => received.length > 0)
    expect(received).toEqual(['echo:{"v":1,"kind":"request","id":"1","method":"hub.hello","params":{}}'])
    expect(await relay.verifyLink(1_000)).toBe('ok'); relay.close()
  })
})
