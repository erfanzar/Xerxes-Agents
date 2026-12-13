// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, describe, expect, test } from 'bun:test'

import { VOICE_PATH } from '../src/hub/voice/protocol.js'
import { createHubVoiceRoute } from '../src/hub/voice/route.js'
import { disposeAll, registerCleanup, startFixture, until } from './hubHarness.js'
import { Rig, control } from './hubVoiceHarness.js'

afterEach(disposeAll)

interface VoiceClient { readonly ws: WebSocket; readonly messages: Record<string, unknown>[]; closeCode: number | undefined }

async function connectVoice(port: number, who: string | undefined, origin: string | null = `http://127.0.0.1:${port}`): Promise<VoiceClient | undefined> {
  const headers: Record<string, string> = { ...(origin !== null ? { origin } : {}), ...(who !== undefined ? { cookie: `who=${who}` } : {}) }
  const BunWs = WebSocket as unknown as new (url: string, options: { headers: Record<string, string> }) => WebSocket
  const ws = new BunWs(`ws://127.0.0.1:${port}${VOICE_PATH}`, { headers })
  const client: VoiceClient = { ws, messages: [], closeCode: undefined }
  ws.addEventListener('message', e => { if (typeof e.data === 'string') client.messages.push(JSON.parse(e.data) as Record<string, unknown>) })
  ws.addEventListener('close', e => { client.closeCode = e.code })
  const opened = await new Promise<boolean>(r => { ws.addEventListener('open', () => r(true)); ws.addEventListener('error', () => r(false)); ws.addEventListener('close', () => r(false)) })
  if (!opened) return undefined
  registerCleanup(() => { try { ws.close() } catch { /* already closed */ } })
  return client
}

async function startMounted(autoClose = true) {
  const rig = new Rig(), probe = await startFixture()
  const route = createHubVoiceRoute({ identity: probe.identity, supervisor: rig.bridge, config: rig.config, clock: rig.clock })
  if (autoClose) registerCleanup(() => route.close())
  return { route, fixture: await startFixture({ server: { voice: route } }) }
}

describe('voice socket mounted on the Hub server', () => {
  test('an authenticated person reaches the voice session; the Hub socket keeps working beside it', async () => {
    const { route, fixture } = await startMounted(), voice = await connectVoice(fixture.port, 'alice')
    expect(voice).toBeDefined()
    voice!.ws.send(control({ type: 'capabilities' }))
    expect(await until(() => voice!.messages.find(m => m.type === 'capabilities'))).toMatchObject({ type: 'capabilities', capabilities: { enabled: true, modes: ['push_to_talk'] } })
    expect(route.sessionCount).toBe(1)
    expect(await (await fixture.client('alice')).ok('hub.hello')).toMatchObject({})
    voice!.ws.close(); await until(() => route.sessionCount === 0 || undefined)
  })

  test('anonymous callers and foreign origins are refused before any voice session exists', async () => {
    const { route, fixture } = await startMounted()
    expect(await connectVoice(fixture.port, undefined)).toBeUndefined()
    expect(await connectVoice(fixture.port, 'alice', 'https://evil.example')).toBeUndefined()
    expect((await fetch(fixture.url(VOICE_PATH), { headers: { cookie: 'who=alice' } })).status).toBe(426)
    expect(route.sessionCount).toBe(0)
  })

  test('without a voice route the path is not served, so the phone probe fails and the talk button stays hidden', async () => {
    const fixture = await startFixture()
    expect(await connectVoice(fixture.port, 'alice')).toBeUndefined()
    expect((await fetch(fixture.url(VOICE_PATH), { headers: { cookie: 'who=alice' } })).status).toBe(404)
  })

  test('stopping the server ends voice sessions with 1001 (read from the raw close frame)', async () => {
    const { route, fixture } = await startMounted(false)
    let received = Buffer.alloc(0)
    const socket = await Bun.connect({
      hostname: '127.0.0.1', port: fixture.port,
      socket: {
        data(_s, chunk) { received = Buffer.concat([received, chunk]) },
        open(open) {
          open.write([`GET ${VOICE_PATH} HTTP/1.1`, `Host: 127.0.0.1:${fixture.port}`, 'Upgrade: websocket', 'Connection: Upgrade', `Origin: http://127.0.0.1:${fixture.port}`, 'Cookie: who=alice', 'Sec-WebSocket-Version: 13', 'Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==', '', ''].join('\r\n'))
        },
      },
    })
    registerCleanup(() => { socket.end() })
    await until(() => received.includes('\r\n\r\n') || undefined)
    expect(received.toString('latin1').startsWith('HTTP/1.1 101')).toBe(true)
    await until(() => route.sessionCount === 1 || undefined)
    await fixture.server.stop()
    const closeCode = (): number | undefined => {
      for (let off = received.indexOf('\r\n\r\n') + 4; off + 2 <= received.length;) {
        const opcode = received[off]! & 0x0f, len = received[off + 1]! & 0x7f
        if (len >= 126 || off + 2 + len > received.length) return undefined
        if (opcode === 0x8) return len >= 2 ? received.readUInt16BE(off + 2) : 1005
        off += 2 + len
      }
      return undefined
    }
    expect(await until(closeCode)).toBe(1001); expect(route.sessionCount).toBe(0)
  })
})
