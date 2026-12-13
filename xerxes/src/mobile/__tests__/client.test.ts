// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, it } from 'vitest'

import { createDraftStore } from '../../client/drafts.js'
import { IMAGE_LIMITS, bytesToBase64, checkImageFile, fitWithin, fitsWireBudget, prepareImage, type ImageEngine } from '../../client/imagePrep.js'
import { statusView, type StatusEvidence } from '../../client/orbMapping.js'
import { NO_ACTIVITY } from '../../client/taskTypes.js'
import { deviceLabelFromUserAgent, initialPairState, parsePairFragment, reducePair, takePairingFragment } from '../pairing.js'

const ev = (o: Partial<StatusEvidence>): StatusEvidence => ({ connection: 'live', status: 'idle', activity: NO_ACTIVITY, pendingCount: 0, stale: false, ...o })

describe('orb mapping', () => {
  it('maps connection states to a connecting orb', () => {
    for (const connection of ['connecting', 'replaying'] as const) expect(statusView(ev({ connection, status: 'working' }))).toMatchObject({ kind: 'orb', state: 'connecting', label: 'Connecting' })
  })
  it('maps reasoning to solving "Thinking"', () => { expect(statusView(ev({ status: 'working', activity: { kind: 'thinking' } }))).toMatchObject({ state: 'solving', label: 'Thinking' }) })
  it('maps tools to the existing activity vocabulary', () => {
    expect(statusView(ev({ status: 'working', activity: { kind: 'tool', name: 'exec_command' } }))).toMatchObject({ state: 'working', label: 'Running a command' })
    expect(statusView(ev({ status: 'working', activity: { kind: 'tool', name: 'GrepTool' } }))).toMatchObject({ state: 'searching' })
    expect(statusView(ev({ status: 'working', activity: { kind: 'tool', name: 'FileEditTool' } }))).toMatchObject({ state: 'shaping' })
    expect(statusView(ev({ status: 'working', activity: { kind: 'tool', name: 'TodoWrite' } }))).toMatchObject({ state: 'solving' })
  })
  it('maps an agent wait to the constellation with a count', () => {
    expect(statusView(ev({ status: 'working', activity: { kind: 'agents', waiting: 3 } }))).toMatchObject({ state: 'connecting', label: 'Waiting on 3 agents' })
    expect(statusView(ev({ status: 'working', activity: { kind: 'agents', waiting: 1 } })).label).toBe('Waiting on 1 agent')
  })
  it('maps a pending approval or question to a breathing "Needs you"', () => {
    expect(statusView(ev({ status: 'working', pendingCount: 1 }))).toMatchObject({ state: 'breathing', live: true, label: 'Needs you', tone: 'attention' })
    expect(statusView(ev({ status: 'needs_you' }))).toMatchObject({ label: 'Needs you' })
  })
  it('maps confirmed idle to a still breathing frame and a confirmed failure to a static mark', () => {
    expect(statusView(ev({ status: 'idle' }))).toMatchObject({ kind: 'orb', state: 'breathing', live: false, label: 'Idle' })
    expect(statusView(ev({ status: 'failed' }))).toMatchObject({ kind: 'mark', mark: 'failed', label: 'Failed' })
  })
  it('says "Working" with no evidence, and "Waiting for update" when the data is stale — never invented thinking', () => {
    const working = statusView(ev({ status: 'working' })), stale = statusView(ev({ status: 'working', stale: true }))
    expect(working).toMatchObject({ state: 'working', label: 'Working' }); expect(stale).toMatchObject({ label: 'Waiting for update', outdated: true })
    for (const v of [working, stale]) expect(JSON.stringify(v)).not.toMatch(/Thinking|%/)
  })
  it('keeps connection health apart from task activity: a dropped link marks outdated instead of changing the activity', () => {
    expect(statusView(ev({ connection: 'reconnecting', status: 'working', activity: { kind: 'thinking' } }))).toMatchObject({ label: 'Thinking', outdated: true })
  })
  it('shows unavailable workspaces as unavailable, not idle or failed', () => {
    expect(statusView(ev({ workspaceHealth: 'offline', status: 'idle' }))).toMatchObject({ kind: 'mark', mark: 'offline', label: 'Unavailable' })
    expect(statusView(ev({ workspaceHealth: 'needs_operator', status: 'failed' }))).toMatchObject({ label: 'Unavailable' })
    expect(statusView(ev({ interrupted: true, status: 'unknown' }))).toMatchObject({ label: 'Interrupted' })
  })
})

describe('image attachments', () => {
  const file = (over: Partial<{ name: string; type: string; size: number }> = {}) => ({ name: 'p.jpg', type: 'image/jpeg', size: 1000, ...over })
  it('accepts supported formats and refuses the rest with an actionable message', () => {
    expect(checkImageFile(file(), 0)).toEqual({ ok: true })
    for (const type of ['image/png', 'image/webp', 'image/gif']) expect(checkImageFile(file({ type }), 0).ok).toBe(true)
    const heic = checkImageFile(file({ name: 'IMG.HEIC', type: 'image/heic' }), 0); expect(heic.ok).toBe(false); expect(heic.ok ? '' : heic.message).toContain('Most Compatible')
    const heif = checkImageFile(file({ name: 'IMG_1.heif', type: '' }), 0); expect(heif.ok ? '' : heif.message).toContain('HEIC')
    const pdf = checkImageFile(file({ name: 'a.pdf', type: 'application/pdf' }), 0); expect(pdf.ok ? '' : pdf.message).toContain('Choose a JPEG, PNG, WebP or GIF')
  })
  it('enforces count and size limits', () => {
    const tooMany = checkImageFile(file(), IMAGE_LIMITS.maxImages); expect(tooMany.ok ? '' : tooMany.message).toContain(`up to ${IMAGE_LIMITS.maxImages}`)
    expect([checkImageFile(file({ size: IMAGE_LIMITS.maxSourceBytes + 1 }), 0).ok, checkImageFile(file({ size: 0 }), 0).ok]).toEqual([false, false])
  })
  it('resizes to at most 1600px on the long edge and never upscales', () => {
    expect([fitWithin(4000, 3000), fitWithin(3000, 4000), fitWithin(800, 600)]).toEqual([{ width: 1600, height: 1200 }, { width: 1200, height: 1600 }, { width: 800, height: 600 }])
  })
  it('re-encodes as JPEG, stepping quality down until it fits, and reports progress', async () => {
    const qualities: number[] = [], progress: number[] = []
    const engine: ImageEngine = {
      measure: async () => ({ width: 4000, height: 3000 }),
      encode: async (_f, t, q) => { qualities.push(q); expect(Math.max(t.width, t.height)).toBeLessThanOrEqual(IMAGE_LIMITS.maxEdge); return { bytes: new Uint8Array(q > 0.7 ? IMAGE_LIMITS.maxEncodedBytes + 1 : 1000).fill(1), previewUrl: 'data:image/jpeg;base64,AA==' } },
    }
    const img = await prepareImage(new Blob(['x']), engine, { id: 'i1', onProgress: p => progress.push(p) })
    expect(img).toMatchObject({ id: 'i1', media_type: 'image/jpeg', width: 1600, height: 1200, bytes: 1000 })
    expect(qualities.slice(0, 2)).toEqual([0.85, 0.72]); expect(img.previewUrl.startsWith('data:')).toBe(true); expect(progress.at(-1)).toBe(1)
  })
  it('gives up with a readable message when an image cannot be made small enough', async () => {
    await expect(prepareImage(new Blob(['x']), { measure: async () => ({ width: 2000, height: 2000 }), encode: async () => ({ bytes: new Uint8Array(IMAGE_LIMITS.maxEncodedBytes + 1), previewUrl: '' }) })).rejects.toThrow('too detailed')
  })
  it('keeps a set of attachments inside the wire budget', () => {
    expect([fitsWireBudget([{ bytes: 200_000 }, { bytes: 200_000 }, { bytes: 200_000 }]), fitsWireBudget([{ bytes: 400_000 }, { bytes: 400_000 }]), bytesToBase64(new Uint8Array([1, 2, 3]))]).toEqual([true, false, 'AQID'])
  })
})

describe('pairing', () => {
  const fakeWindow = (hash: string) => {
    const replaced: (string | null | undefined)[] = []
    return { replaced, win: { location: { hash, pathname: '/pair', search: '' }, history: { replaceState: (_d: unknown, _u: string, url?: string | null) => { replaced.push(url) } } } }
  }
  it('reads the fragment and removes it from the address bar before anything else happens', () => {
    const { win, replaced } = fakeWindow('#pairing_id=p1&code=sekret&cc=4829')
    expect(takePairingFragment(win)).toEqual({ kind: 'found', fragment: { pairingId: 'p1', code: 'sekret', comparison: '4829' } })
    expect(replaced).toEqual(['/pair']); expect(replaced.join()).not.toContain('sekret')
  })
  it('clears a malformed fragment too, and does nothing when there is none', () => {
    const bad = fakeWindow('#garbage'); expect(takePairingFragment(bad.win)).toEqual({ kind: 'invalid' }); expect(bad.replaced).toEqual(['/pair'])
    const none = fakeWindow(''); expect(takePairingFragment(none.win)).toEqual({ kind: 'missing' }); expect(none.replaced).toEqual([])
    expect(parsePairFragment('#pairing_id=only')).toBeUndefined()
    const ticket = btoa(JSON.stringify({ hub_id: 'h', pairing_id: 'pr_1', code: 'sekret' })).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '')
    expect(parsePairFragment(`#${ticket}`)).toEqual({ pairingId: 'pr_1', code: 'sekret' })
  })
  it('walks submitting, waiting for the desktop, then paired; errors and timeouts are explicit', () => {
    let s = initialPairState({ kind: 'found', fragment: { pairingId: 'p', code: 'c', comparison: '1111' } })
    expect(s).toEqual({ phase: 'submitting', comparison: '1111' })
    s = reducePair(s, { type: 'accepted', comparison: '2222' }); expect(s).toEqual({ phase: 'waiting', comparison: '2222' })
    expect([reducePair(s, { type: 'confirmed' }), reducePair(s, { type: 'expired' }), reducePair({ phase: 'submitting' }, { type: 'confirmed' }), reducePair(reducePair({ phase: 'submitting', comparison: '1' }, { type: 'unavailable', message: 'down' }), { type: 'retry' }), reducePair(s, { type: 'rejected', message: 'no' })])
      .toEqual([{ phase: 'paired' }, { phase: 'timeout', comparison: '2222' }, { phase: 'submitting' }, { phase: 'submitting', comparison: '1' }, { phase: 'rejected', message: 'no' }])
  })
  it('labels the device from the user agent', () => {
    expect([deviceLabelFromUserAgent('Mozilla/5.0 (iPhone; CPU iPhone OS 17_0)'), deviceLabelFromUserAgent('Mozilla/5.0 (Linux; Android 14; Pixel) Mobile'), deviceLabelFromUserAgent('Mozilla/5.0 (X11; Linux)')]).toEqual(['iPhone', 'Android phone', 'Browser'])
  })
})

describe('drafts', () => {
  it('keeps what was typed per task, forgets cleared ones, and stays bounded', () => {
    const d = createDraftStore(2); d.set('a', 'one'); d.set('b', 'two'); expect(d.get('a')).toBe('one')
    d.set('c', 'three'); expect([d.get('a'), d.get('c')]).toEqual(['', 'three']); d.clear('c'); expect(d.get('c')).toBe('')
  })
})
