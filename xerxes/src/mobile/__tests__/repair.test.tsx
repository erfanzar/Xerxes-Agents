// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import jsQR from 'jsqr'
import { describe, expect, it } from 'vitest'

import { encodeQr } from '../../hub/identity/qr.js'
import { SignedOut } from '../components/SignedOut.js'
import { checkPairLink, PAIR_LINK_MAX_LENGTH } from '../repairLink.js'
import { cameraErrorMessage } from '../repairScanner.js'
import { liveState } from './helpers.js'
import { plainHtml, render, renderEl } from './renderHelpers.js'

const ORIGIN = 'https://xerxes-hub.example.ts.net', SECRET = 'c0de-SECRET-value-123'
const ticket = (p: Record<string, string>) => Buffer.from(JSON.stringify(p)).toString('base64url')
const GOOD = `${ORIGIN}/pair#${ticket({ hub_id: 'hubid', pairing_id: 'pair_abc', code: SECRET })}`
const plain = (html: string) => plainHtml(html).replaceAll('&rsquo;', '’')

describe('checkPairLink', () => {
  it('accepts this Hub’s pairing link and rebuilds it from the trusted origin', () => { expect(checkPairLink(`  ${GOOD}\n`, ORIGIN)).toEqual({ ok: true, href: GOOD }) })
  it('accepts the query-style fragment the pair page also understands', () => { expect(checkPairLink(`${ORIGIN}/pair#pairing_id=p1&code=${SECRET}`, ORIGIN).ok).toBe(true) })
  it('refuses a link for another host without repeating the secret', () => {
    const check = checkPairLink(GOOD.replace(ORIGIN, 'https://evil.example'), ORIGIN)
    expect(check.ok).toBe(false); if (!check.ok) { expect(check.message).toContain('different Hub (evil.example)'); expect(check.message).not.toContain(SECRET) }
  })
  it.each([
    ['empty', '   '], ['not a URL', 'hello there'], ['javascript URL', 'javascript:alert(1)'],
    ['credentials in URL', GOOD.replace('https://', 'https://user:pw@')], ['wrong path', GOOD.replace('/pair#', '/invite#')],
    ['path with suffix', GOOD.replace('/pair#', '/pair/x#')], ['no ticket', `${ORIGIN}/pair`],
    ['broken ticket', `${ORIGIN}/pair#${ticket({ pairing_id: 'p1' })}`],
    ['too long', `${ORIGIN}/pair#${'a'.repeat(PAIR_LINK_MAX_LENGTH)}`], ['http on an https Hub', GOOD.replace('https://', 'http://')],
  ])('refuses %s', (_name, raw) => {
    const check = checkPairLink(raw, ORIGIN); expect(check.ok).toBe(false); if (!check.ok) expect(check.message).not.toContain(SECRET)
  })
})

describe('QR round trip', () => {
  it('decodes a QR code made by the Hub’s own encoder into a link the phone accepts', () => {
    const qr = encodeQr(GOOD), scale = 4, quiet = 4, side = (qr.size + quiet * 2) * scale, pixels = new Uint8ClampedArray(side * side * 4).fill(255)
    for (let y = 0; y < qr.size; y += 1) for (let x = 0; x < qr.size; x += 1) if (qr.modules[y]?.[x] === true) {
      for (let dy = 0; dy < scale; dy += 1) for (let dx = 0; dx < scale; dx += 1) {
        const idx = (((y + quiet) * scale + dy) * side + (x + quiet) * scale + dx) * 4; pixels[idx] = pixels[idx + 1] = pixels[idx + 2] = 0
      }
    }
    const decoded = jsQR(pixels, side, side)
    expect(decoded?.data).toBe(GOOD); expect(checkPairLink(decoded?.data ?? '', ORIGIN)).toEqual({ ok: true, href: GOOD })
  })
})

describe('camera errors', () => {
  it.each([['NotAllowedError', 'Allow the camera'], ['NotFoundError', 'No camera was found'], ['NotReadableError', 'busy in another app'], ['NotSupportedError', 'not available here']])('%s gives an actionable message with the paste fallback', (name, expected) => {
    const msg = cameraErrorMessage(new DOMException('x', name))
    expect(msg).toContain(expected); if (name !== 'NotReadableError') expect(msg).toContain('aste')
  })
})

describe('signed-out screen', () => {
  it('offers in-app scanning, a paste fallback and explains why not to use the Camera app', () => {
    const html = plain(renderEl(<SignedOut reason="Signed out. Pair this device again." openLink={() => undefined} />))
    for (const s of ['>Signed out</h1>', 'Signed out. Pair this device again.', '>Scan pairing QR code</button>', 'Paste the pairing link instead', '>Open link</button>', 'Camera app opens Safari', '<strong>Pair a phone</strong>']) expect(html).toContain(s)
    expect(html).not.toContain('<video')
  })
  it('replaces the tabs’ content when the connection is revoked', () => {
    const html = plain(render({ ...liveState(), connection: { state: 'revoked', reason: 'Signed out. Pair this device again.' } }, '/'))
    expect(html).toContain('>Scan pairing QR code</button>'); expect(html).toContain('will not reconnect on its own')
  })
})
