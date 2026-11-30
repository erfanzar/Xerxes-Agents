// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, it } from 'vitest'

import {
  RelayClient,
  RelayTokenJar,
  loadRelayConfig,
  saveRelayConfig,
  type RelayKeyValueStorage,
  type RelayRawSocketFactory,
  type RelayRawSocketHandlers,
} from '../../client/relayClient.js'
import {
  RelayCipher,
  base64urlEncode,
  computeHelloMac,
  decodeEcdhPublicKey,
  decodeRoomKey,
  deriveRelaySession,
  generateEphemeralKeyPair,
  randomBase64url,
  verifyHelloMac,
  verifyTagB64,
} from '../../client/relayCrypto.js'
import {
  decodeEncryptedFrame,
  decodeHostMuxBinary,
  encodeEncryptedFrame,
  encodeHostMuxBinary,
  encodeRelayPairFragment,
  normalizeRelayOrigin,
  parseClientTunnelMessage,
  parseRelayPairFragment,
} from '../../client/relayProtocol.js'
import { createHubHttp } from '../api.js'
import { parsePairFragment } from '../pairing.js'
import { checkPairLink } from '../repairLink.js'

function memoryStorage(): RelayKeyValueStorage {
  const map = new Map<string, string>()
  return {
    getItem: key => map.get(key) ?? null,
    setItem: (key, value) => { map.set(key, value) },
    removeItem: key => { map.delete(key) },
  }
}

describe('relayProtocol', () => {
  it('normalizes valid HTTPS and loopback origins and rejects unsafe ones', () => {
    expect(normalizeRelayOrigin('https://xerxes-rc.example.workers.dev/')).toBe('https://xerxes-rc.example.workers.dev')
    expect(normalizeRelayOrigin('rc.xerxes.dev')).toBe('https://rc.xerxes.dev')
    expect(normalizeRelayOrigin('http://127.0.0.1:8787')).toBe('http://127.0.0.1:8787')
    expect(() => normalizeRelayOrigin('http://rc.xerxes.dev')).toThrow()
    expect(() => normalizeRelayOrigin('https://user:pass@rc.xerxes.dev')).toThrow()
    expect(() => normalizeRelayOrigin('https://rc.xerxes.dev/path')).toThrow()
    expect(() => normalizeRelayOrigin('https://*.xerxes.dev')).toThrow()
  })

  it('round-trips compact r1 relay QR fragments and validates in checkPairLink', () => {
    const roomId = `rm_${randomBase64url(16)}`
    const roomKey = randomBase64url(32)
    const pairingId = 'pr_abcdef12'
    const code = randomBase64url(16)
    const fragment = encodeRelayPairFragment({ roomId, roomKey, pairingId, code })
    const url = `https://xerxes-rc.example.workers.dev/pair#${fragment}`

    // Must fit comfortably in QR version 10 (<= 213 bytes) for fast phone scanning.
    expect(url.length).toBeLessThanOrEqual(213)

    const parsed = parseRelayPairFragment(`#${fragment}`)
    expect(parsed).toEqual({ roomId, roomKey, pairingId, code })

    const pairFrag = parsePairFragment(`#${fragment}`)
    expect(pairFrag).toEqual({ pairingId, code, relay: { roomId, roomKey } })

    const checked = checkPairLink(url, 'https://xerxes-rc.example.workers.dev')
    expect(checked).toEqual({ ok: true, href: url })

    const wrongOrigin = checkPairLink(url, 'https://other.workers.dev')
    expect(wrongOrigin.ok).toBe(false)
  })

  it('round-trips binary encrypted and host-multiplexed frames and rejects malformed bytes', () => {
    const ct = new Uint8Array(32).fill(0xab)
    const enc = encodeEncryptedFrame(42, ct)
    const decoded = decodeEncryptedFrame(enc)
    expect(decoded?.seq).toBe(42)
    expect(decoded?.ciphertext).toEqual(ct)

    const mux = encodeHostMuxBinary('c_phone1', enc)
    const unmux = decodeHostMuxBinary(mux)
    expect(unmux?.clientId).toBe('c_phone1')
    expect(unmux?.payload).toEqual(enc)

    // Tampered version byte fails closed.
    const bad = new Uint8Array(enc)
    bad[0] = 99
    expect(decodeEncryptedFrame(bad)).toBeUndefined()
    expect(decodeHostMuxBinary(new Uint8Array([0]))).toBeUndefined()
  })
})

describe('relayCrypto (xerxes-e2ee-v1)', () => {
  async function handshakePair(roomId = `rm_${randomBase64url(16)}`) {
    const roomKeyB64 = randomBase64url(32)
    const roomKey = decodeRoomKey(roomKeyB64)!
    const clientPair = await generateEphemeralKeyPair()
    const hostPair = await generateEphemeralKeyPair()
    const clientNonceB64 = randomBase64url(16)
    const serverNonceB64 = randomBase64url(16)
    const mac = await computeHelloMac(roomKey, roomId, clientPair.publicKeyB64, clientNonceB64)
    expect(await verifyHelloMac(roomKey, roomId, clientPair.publicKeyB64, clientNonceB64, base64urlEncode(mac))).toBe(true)

    const clientDerived = await deriveRelaySession({
      roomKey,
      roomId,
      role: 'client',
      localPrivateKey: clientPair.privateKey,
      peerPublicKeyRaw: hostPair.publicKeyRaw,
      clientPkB64: clientPair.publicKeyB64,
      clientNonceB64,
      serverPkB64: hostPair.publicKeyB64,
      serverNonceB64,
    })
    const hostDerived = await deriveRelaySession({
      roomKey,
      roomId,
      role: 'host',
      localPrivateKey: hostPair.privateKey,
      peerPublicKeyRaw: clientPair.publicKeyRaw,
      clientPkB64: clientPair.publicKeyB64,
      clientNonceB64,
      serverPkB64: hostPair.publicKeyB64,
      serverNonceB64,
    })
    return { roomId, roomKey, clientPair, hostPair, clientNonceB64, serverNonceB64, clientDerived, hostDerived }
  }

  it('derives matching verification tags and encrypts/decrypts bidirectionally', async () => {
    const { clientDerived, hostDerived } = await handshakePair()
    expect(verifyTagB64(clientDerived.serverVerifyB64, hostDerived.serverVerifyB64)).toBe(true)
    expect(verifyTagB64(clientDerived.clientVerifyB64, hostDerived.clientVerifyB64)).toBe(true)

    const f1 = await clientDerived.cipher.encryptText('hello from phone')
    expect(await hostDerived.cipher.decryptFrame(f1)).toBe('hello from phone')

    const f2 = await hostDerived.cipher.encryptText('hello from mac')
    expect(await clientDerived.cipher.decryptFrame(f2)).toBe('hello from mac')
  })

  it('rejects wrong roomKey, MITM public key substitution, tampering, replays, reordering, and reflection', async () => {
    const { roomId, clientPair, hostPair, clientNonceB64, serverNonceB64, clientDerived, hostDerived } = await handshakePair()

    // 1. Wrong room key fails both MAC and transcript verification.
    const wrongKey = decodeRoomKey(randomBase64url(32))!
    const badMac = await computeHelloMac(wrongKey, roomId, clientPair.publicKeyB64, clientNonceB64)
    expect(await verifyHelloMac(decodeRoomKey(randomBase64url(32))!, roomId, clientPair.publicKeyB64, clientNonceB64, base64urlEncode(badMac))).toBe(false)

    // 2. MITM replacing server ephemeral public key fails verify tag check.
    const mitmPair = await generateEphemeralKeyPair()
    const mitmDerived = await deriveRelaySession({
      roomKey: wrongKey,
      roomId,
      role: 'host',
      localPrivateKey: mitmPair.privateKey,
      peerPublicKeyRaw: clientPair.publicKeyRaw,
      clientPkB64: clientPair.publicKeyB64,
      clientNonceB64,
      serverPkB64: mitmPair.publicKeyB64,
      serverNonceB64,
    })
    expect(verifyTagB64(clientDerived.serverVerifyB64, mitmDerived.serverVerifyB64)).toBe(false)

    // 3. Ciphertext tampering fails GCM authentication.
    const f1 = await clientDerived.cipher.encryptText('secret payload')
    const tampered = new Uint8Array(f1)
    tampered[tampered.byteLength - 1] = (tampered[tampered.byteLength - 1] ?? 0) ^ 0xff
    await expect(hostDerived.cipher.decryptFrame(tampered)).rejects.toThrow(/authentication failed/i)

    // 4. Cross-direction reflection fails (c2s frame fed back into client expecting s2c).
    await expect(clientDerived.cipher.decryptFrame(f1)).rejects.toThrow(/authentication failed/i)

    // 5. Out-of-order / replay rejected strictly.
    const f2 = await clientDerived.cipher.encryptText('second message')
    await expect(hostDerived.cipher.decryptFrame(f2)).rejects.toThrow(/sequence/i)
    expect(await hostDerived.cipher.decryptFrame(f1)).toBe('secret payload')
    await expect(hostDerived.cipher.decryptFrame(f1)).rejects.toThrow(/sequence/i)
    expect(await hostDerived.cipher.decryptFrame(f2)).toBe('second message')
  })
})

describe('RelayClient + RelayTokenJar', () => {
  it('persists config/tokens and clears tokens when switching rooms', () => {
    const storage = memoryStorage()
    const room1 = `rm_${randomBase64url(16)}`
    const room2 = `rm_${randomBase64url(16)}`
    const key = randomBase64url(32)

    saveRelayConfig(storage, { origin: 'https://rc.xerxes.dev', roomId: room1, roomKey: key })
    expect(loadRelayConfig(storage, 'https://rc.xerxes.dev')).toEqual({ origin: 'https://rc.xerxes.dev', roomId: room1, roomKey: key })
    expect(loadRelayConfig(storage, 'https://other.xerxes.dev')).toBeUndefined()

    const jar1 = new RelayTokenJar(storage, room1)
    jar1.apply([
      { name: '__Host-xerxes_session', value: 'xs1.abc', maxAge: 300 },
      { name: '__Host-xerxes_refresh', value: 'xr1.xyz', maxAge: 604800 },
    ])
    expect(jar1.header()).toBe('__Host-xerxes_session=xs1.abc; __Host-xerxes_refresh=xr1.xyz')

    // Switching to another room OR rotating roomKey wipes old room's tokens.
    const key2 = randomBase64url(32)
    saveRelayConfig(storage, { origin: 'https://rc.xerxes.dev', roomId: room1, roomKey: key2 })
    expect(jar1.header()).toBeUndefined()

    // Multi-tab sync: a write through tab A is immediately visible on tab B's header().
    const tabA = new RelayTokenJar(storage, room1)
    const tabB = new RelayTokenJar(storage, room1)
    tabA.apply([{ name: '__Host-xerxes_refresh', value: 'xr1.rotated', maxAge: 604800 }])
    expect(tabB.header(['__Host-xerxes_refresh'])).toBe('__Host-xerxes_refresh=xr1.rotated')

    saveRelayConfig(storage, { origin: 'https://rc.xerxes.dev', roomId: room2, roomKey: key2 })
    const jar2 = new RelayTokenJar(storage, room2)
    expect(jar2.header()).toBeUndefined()
  })

  it('completes E2EE handshake and tunnels HubHttp + virtual HubConnection WebSocket', async () => {
    const storage = memoryStorage()
    const roomId = `rm_${randomBase64url(16)}`
    const roomKeyB64 = randomBase64url(32)
    const roomKey = decodeRoomKey(roomKeyB64)!

    let hostCipher: RelayCipher | undefined
    let expectedClientVerify: string | undefined
    let clientHandlers: RelayRawSocketHandlers | undefined
    let hostSendChain = Promise.resolve()

    const sendFromHost = (msg: object): void => {
      const cipher = hostCipher
      if (cipher === undefined || clientHandlers === undefined) return
      const handlers = clientHandlers
      const text = JSON.stringify(msg)
      hostSendChain = hostSendChain.then(async () => {
        const encrypted = await cipher.encryptText(text)
        handlers.binary(encrypted)
      })
    }

    const fakeFactory: RelayRawSocketFactory = (_url, handlers) => {
      clientHandlers = handlers
      queueMicrotask(() => {
        handlers.open()
        handlers.text(JSON.stringify({ v: 1, t: 'host_status', online: true }))
      })
      return {
        sendText: raw => {
          const msg = JSON.parse(raw) as Record<string, unknown>
          if (msg.t === 'hello') {
            void (async () => {
              const pk = String(msg.pk)
              const n = String(msg.n)
              const mac = String(msg.mac)
              expect(await verifyHelloMac(roomKey, roomId, pk, n, mac)).toBe(true)
              const hostPair = await generateEphemeralKeyPair()
              const serverNonce = randomBase64url(16)
              const derived = await deriveRelaySession({
                roomKey,
                roomId,
                role: 'host',
                localPrivateKey: hostPair.privateKey,
                peerPublicKeyRaw: decodeEcdhPublicKey(pk)!,
                clientPkB64: pk,
                clientNonceB64: n,
                serverPkB64: hostPair.publicKeyB64,
                serverNonceB64: serverNonce,
              })
              hostCipher = derived.cipher
              expectedClientVerify = derived.clientVerifyB64
              handlers.text(JSON.stringify({ v: 1, t: 'hello_ack', pk: hostPair.publicKeyB64, n: serverNonce, verify: derived.serverVerifyB64 }))
            })()
          } else if (msg.t === 'finish') {
            expect(verifyTagB64(expectedClientVerify!, String(msg.verify))).toBe(true)
          }
        },
        sendBinary: data => {
          void (async () => {
            const plain = await hostCipher!.decryptFrame(data)
            const inner = parseClientTunnelMessage(plain)!
            if (inner.ch === 'http_req' && inner.path === '/api/hub/v1/session/refresh') {
              sendFromHost({
                ch: 'http_res',
                id: inner.id,
                status: 200,
                body: { csrf_token: 'csrf-123', session_expires_at: new Date(Date.now() + 300_000).toISOString() },
                cookies: [{ name: '__Host-xerxes_session', value: 'xs1.live', maxAge: 300 }],
              })
            } else if (inner.ch === 'ws_open') {
              expect(inner.cookie).toBe('__Host-xerxes_session=xs1.live')
              sendFromHost({ ch: 'ws_opened', sid: inner.sid })
            } else if (inner.ch === 'ws_msg') {
              sendFromHost({ ch: 'ws_msg', sid: inner.sid, data: `echo:${inner.data}` })
            } else if (inner.ch === 'ping') {
              sendFromHost({ ch: 'pong', id: inner.id })
            }
          })()
        },
        close: (code, reason) => { handlers.close(code ?? 1000, reason ?? '') },
      }
    }

    const relay = new RelayClient({
      config: { origin: 'https://rc.xerxes.dev', roomId, roomKey: roomKeyB64 },
      storage,
      socketFactory: fakeFactory,
    })

    const http = createHubHttp(relay.fetch)
    const refreshed = await http.refresh()
    expect(refreshed).toEqual({ status: 'ok', csrfToken: 'csrf-123' })
    expect(relay.tokenJar.header(['__Host-xerxes_session'])).toBe('__Host-xerxes_session=xs1.live')

    const received: string[] = []
    let opened = false
    const sock = relay.socketFactory('wss://rc.xerxes.dev/api/hub/v1/ws', {
      open: () => { opened = true },
      message: data => { received.push(data) },
      binary: () => undefined,
      close: () => undefined,
      error: () => undefined,
    })

    await new Promise<void>(resolve => setTimeout(resolve, 40))
    expect(opened).toBe(true)
    sock.send('{"v":1,"kind":"request","id":"1","method":"hub.hello","params":{}}')
    await new Promise<void>(resolve => setTimeout(resolve, 40))
    expect(received).toEqual(['echo:{"v":1,"kind":"request","id":"1","method":"hub.hello","params":{}}'])
    expect(await relay.verifyLink(1_000)).toBe('ok')

    relay.close()
  })
})
