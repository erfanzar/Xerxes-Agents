// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { runScreenLook, type ScreenLookPicker, type ScreenLookPort } from '../src/desktop/main/screenLook.js'
import { regionFromDrag, type LookScope } from '../src/desktop/screenLookShared.js'

// Stand-in IHDR and pixel marker. The real encoder/decoder is Electron, never loaded in tests.
function png(width: number, height: number, marker: number) {
  const data = Buffer.alloc(32)
  data.set([137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82])
  data.writeUInt32BE(width, 16); data.writeUInt32BE(height, 20); data[31] = marker
  return data
}

function source(id = 'screen:0:0', display_id = '7', marker = 1) {
  return { id, display_id, name: 'Report', thumbnail: {
    isEmpty: () => false, getSize: () => ({ width: 800, height: 450 }), toPNG: () => png(1600, 900, marker),
  } }
}
const display = { id: 7, bounds: { x: -1280, y: 0, width: 1280, height: 720 }, scaleFactor: 2, rotation: 0, label: 'Monitor' }
function setup(scope: LookScope, overrides: Partial<ScreenLookPort> = {}) {
  const abort = new AbortController()
  let closed = 0, picker: ScreenLookPicker | undefined
  const requests: Electron.SourcesOptions[] = []
  const state = { sources: scope === 'window' ? [source('window:99:0', '')] : [source()], displays: [{ ...display }] }
  const result = runScreenLook({ scope, destination: 'Test model', signal: abort.signal }, {
    displays: () => state.displays,
    sources: async options => { requests.push(options); return state.sources },
    crop: (_, rect) => png(rect.width, rect.height, 3),
    open: p => { picker = p; return () => { closed++ } },
    ...overrides,
  })
  return { abort, state, requests, result, closed: () => closed, async ready() {
    await Bun.sleep(0)
    if (!picker) throw new Error('Missing picker')
    const token = picker.model.sources[0]?.token
    if (!token) throw new Error('Missing token')
    return { picker, token }
  } }
}

test('native window only: choose an opaque entry, then share only its immutable preview after a metadata-only check', async () => {
  const t = setup('window')
  t.state.sources.push(source(), source('window:77:0', '', 2))
  const { picker } = await t.ready()
  expect(picker.model.sources).toHaveLength(2)
  expect(picker.model.destination).toBe('Test model')
  expect(JSON.stringify(picker.model)).not.toContain('window:')
  const preview = picker.preview(picker.model.sources[1]?.token)
  expect(preview.png).toBe('data:image/png;base64,' + png(1600, 900, 2).toString('base64'))
  t.state.sources = [source('window:77:0', '', 7)]
  picker.confirm(preview.ticket)
  expect(await t.result).toEqual(new Uint8Array(png(1600, 900, 2)))
  expect(t.requests.map(r => [r.types, r.thumbnailSize?.width])).toEqual([[['window'], 1600], [['window'], 0]])
  expect(t.closed()).toBe(1)
})

test('region coordinates use actual PNG pixels, not DIP bounds, retina factor or requested thumbnail size', async () => {
  const t = setup('region', { crop(bytes, rect) {
    expect(bytes[31]).toBe(1)
    expect(rect).toEqual({ x: 100, y: 200, width: 1500, height: 700 })
    return png(rect.width, rect.height, 3)
  } })
  const { picker, token } = await t.ready()
  const image = picker.preview(token)
  expect(image.ticket).toBeNull()
  const rect = regionFromDrag({ x: 1700, y: 1000 }, { x: 99.1, y: 199.4 }, image)
  const crop = picker.preview(token, rect)
  expect(crop.png).toBe('data:image/png;base64,' + png(1500, 700, 3).toString('base64'))
  picker.confirm(crop.ticket)
  expect(await t.result).toEqual(new Uint8Array(png(1500, 700, 3)))
  expect(t.requests.every(r => r.types.join() === 'screen')).toBe(true)
})

test('no fallback to screens, ambiguous IDs, missing displays, or empty thumbnails', async () => {
  for (const [scope, list] of [
    ['window', [source()]], ['display', [source('screen:0:0', '')]], ['region', [source('screen:0:0', '8')]],
    ['display', [source(), source()]], ['display', [{ ...source(), thumbnail: { ...source().thumbnail, isEmpty: () => true } }]],
  ] as const) {
    const t = setup(scope, { sources: async () => [...list] })
    await expect(t.result).rejects.toThrow(/available/)
  }
})

test('invalid, empty or whole-display regions and unissued source IDs cannot yield an attachment', async () => {
  const t = setup('region')
  const { picker, token } = await t.ready()
  expect(() => picker.preview('screen:0:0')).toThrow()
  const image = picker.preview(token)
  for (const width of [0, -1, 0.5, NaN, 1600, 1601]) expect(() => picker.preview(token, { x: 0, y: 0, width, height: 900 })).toThrow()
  picker.confirm(image.ticket)
  await expect(t.result).rejects.toThrow()
  expect(t.closed()).toBe(1)
})

test('a previous confirmation ticket cannot approve a different preview', async () => {
  const t = setup('display')
  const { picker, token } = await t.ready()
  const old = picker.preview(token)
  picker.preview(token)
  picker.confirm(old.ticket)
  await expect(t.result).rejects.toThrow()
})

test('oversize encodings, mismatched crops and full images returned instead of a crop fail closed', async () => {
  for (const bad of [Buffer.alloc(0), png(4097, 900, 1), Buffer.concat([png(120, 80, 1), Buffer.alloc(8 * 1024 * 1024)])]) {
    const t = setup('display')
    const { picker, token } = await t.ready()
    const chosen = t.state.sources[0]
    if (!chosen) throw new Error('Missing fixture')
    chosen.thumbnail.toPNG = () => bad
    expect(() => picker.preview(token)).toThrow()
    picker.cancel()
    await expect(t.result).rejects.toThrow(/cancel/i)
  }
  const t = setup('region', { crop: bytes => bytes })
  const { picker, token } = await t.ready()
  picker.preview(token)
  expect(() => picker.preview(token, { x: 0, y: 0, width: 10, height: 10 })).toThrow()
  picker.confirm(null)
  await expect(t.result).rejects.toThrow()
})

test('a region is bound to the displayed source and no stale display can be cropped', async () => {
  const t = setup('region', { displays: () => [display, { ...display, id: 8 }] })
  t.state.sources.push(source('screen:1:0', '8', 2))
  const { picker, token } = await t.ready()
  const other = picker.model.sources[1]?.token
  const rect = { x: 0, y: 0, width: 10, height: 10 }
  picker.preview(token)
  expect(() => picker.preview(other, rect)).toThrow()
  picker.preview(other)
  expect(() => picker.preview(token, rect)).toThrow()
  picker.cancel()
  await expect(t.result).rejects.toThrow(/cancel/i)
  expect(() => picker.preview(token)).toThrow()
})

test('missing or renamed windows, display swaps, rotation and DPI changes abort confirmation', async () => {
  for (const change of ['missing', 'name', 'display', 'rotation', 'scale'] as const) {
    const t = setup(change === 'missing' || change === 'name' ? 'window' : 'display')
    const { picker, token } = await t.ready()
    const preview = picker.preview(token)
    if (change === 'missing') t.state.sources = []
    if (change === 'name') t.state.sources = [{ ...source('window:99:0', ''), name: 'Different' }]
    if (change === 'display') t.state.sources = [source('screen:0:0', '8')]
    if (change === 'rotation') t.state.displays = [{ ...display, rotation: 90 }]
    if (change === 'scale') t.state.displays = [{ ...display, scaleFactor: 1 }]
    picker.confirm(preview.ticket)
    await expect(t.result).rejects.toThrow(/changed/)
    expect(t.closed()).toBe(1)
  }
})

test('abort, close and late resolution never resurrect the picker or release a screenshot', async () => {
  for (const phase of ['initial', 'picker', 'checking'] as const) {
    let release: () => void = () => {}
    const wait = new Promise<void>(resolve => { release = resolve })
    const t = setup('display', { sources: async options => {
      if (phase === 'initial' || !options.thumbnailSize?.width) await wait
      return [source()]
    } })
    if (phase !== 'initial') {
      const { picker, token } = await t.ready()
      if (phase === 'checking') picker.confirm(picker.preview(token).ticket)
      else picker.cancel()
    }
    t.abort.abort()
    await expect(t.result).rejects.toThrow(/cancel/i)
    release(); await Bun.sleep(0)
    expect(t.closed()).toBe(phase === 'initial' ? 0 : 1)
  }
})
