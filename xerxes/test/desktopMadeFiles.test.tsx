// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, expect, test } from 'bun:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

import type { MadeFile } from '../src/client/madeFiles.js'
import { withoutSeen, type NotificationToastItem } from '../src/desktop/renderer/App.js'
import { blocksFromStoredMessages } from '../src/desktop/renderer/blocks.js'
import { createdArtifact, fileLookOf, MadeFiles, MadeFileView, opensFinishedFiles, placeOf, setOpensFinishedFiles, type FileLook } from '../src/desktop/renderer/MadeFiles.js'
import type { Block } from '../src/desktop/renderer/types.js'
import { expectMarkupContainsAll } from './support/desktopHarness.js'

const file = (path: string, over: Partial<MadeFile> = {}): MadeFile => ({ path, size: 2048, modified_at: 1, status: 'new', ...over })
const READY: FileLook = { state: 'ready', image: 'data:image/png;base64,AAAA', opensWith: 'PowerPoint' }
const nothing = (): void => {}
/** What ArtifactTool answers. */
const RESULT = (verb: string, title: string): string => `${verb} artifact "${title}" (id art-1, version 1).`
const card = (over: Partial<Parameters<typeof MadeFileView>[0]> = {}): string =>
  renderToStaticMarkup(createElement(MadeFileView, { file: file('Plan.pptx'), look: READY, wide: true, remote: false, failure: '', onPreview: nothing, onOpen: nothing, onShow: nothing, ...over }))

test('a card names the file in plain words, shows its first page and offers the app that opens it', () => {
  expectMarkupContainsAll(card(), ['aria-label="Preview Plan.pptx"', '<img src="data:image/png;base64,AAAA"', 'PowerPoint · 2.0 KB', 'Open in PowerPoint'])
  expect(card()).toMatch(/Show in (?:Finder|folder)/)
  expectMarkupContainsAll(card({ file: file('Pack/Plan.pptx', { status: 'updated' }), wide: false }), ['in Pack · updated', /* a row keeps one worded button */ 'madefile__show'])
  expect(card({ look: { ...READY, opensWith: '' } })).toContain('>Open</button>')
})

test('a file that is gone cannot be opened, and one on another computer offers only the preview', () => {
  const gone = card({ look: { state: 'missing', image: '', opensWith: '' } })
  expectMarkupContainsAll(gone, ['Moved or deleted', 'disabled=""', 'data-missing="true"'])
  expect(gone).not.toContain('Open in')
  expect(card({ remote: true })).not.toContain('Open in')
  expectMarkupContainsAll(card({ failure: 'No app opens this.' }), ['role="alert"', 'No app opens this.'])
})

test('up to four files are listed; more wait behind a button', () => {
  const list = (n: number): string => renderToStaticMarkup(createElement(MadeFiles, { files: Array.from({ length: n }, (_, i) => file(`File ${i}.pdf`)) }))
  expect(list(1)).toContain('aria-label="File made in this reply"')
  expect(list(4)).toContain('File 3.pdf'); expect(list(4)).not.toContain('more</button>')
  expect(list(6)).not.toContain('File 3.pdf'); expect(list(6)).toContain('Show 3 more')
})

test('what the runtime says about a file is read defensively', () => {
  expect(fileLookOf({ ok: true, kind: 'image', media_type: 'image/png', data: 'AAAA', opens_with: 'Word', size: 9 })).toEqual({ state: 'ready', image: 'data:image/png;base64,AAAA', opensWith: 'Word', size: 9 })
  expect(fileLookOf({ ok: true, media_type: 'image/svg+xml', data: 'AAAA' }).image).toBe('')
  expect(fileLookOf({ ok: false, reason: 'missing' }).state).toBe('missing')
  expect(() => fileLookOf(null)).toThrow('Invalid daemon response')
  expect([placeOf('Plan.pdf'), placeOf('out/2027/Plan.pdf'), placeOf('/Users/ana/Desktop/Plan.pdf')]).toEqual(['', 'in out/2027', 'in Desktop'])
})

test('a reopened chat shows the files under the reply that made them', () => {
  const blocks = blocksFromStoredMessages([{ role: 'user', content: 'Make it' }, { role: 'assistant', content: 'Done.' }, { role: 'assistant', content: '', made_files: [file('Plan.pptx')] }, { role: 'user', content: 'Thanks' }])
  expect(blocks.map(b => b.kind)).toEqual(['user', 'agent', 'files', 'user'])
})

test('an artifact the latest reply created is what opens; plans, changes and earlier replies are not', () => {
  const made = (title: string, verb = 'Created'): Block => blocksFromStoredMessages([
    { role: 'assistant', content: '', tool_calls: [{ id: 'c', function: { name: 'ArtifactTool', arguments: JSON.stringify({ title }) } }] },
    { role: 'tool', tool_call_id: 'c', content: RESULT(verb, title) },
  ])[0]!
  const user = blocksFromStoredMessages([{ role: 'user', content: 'Next' }])[0]!
  expect(createdArtifact([user, made('Budget page')])).toBe('art-1')
  expect(createdArtifact([made('Budget page'), user])).toBeUndefined()
  expect(createdArtifact([user, made('Plan: budget')])).toBeUndefined()
  expect(createdArtifact([user, made('Budget page', 'Updated')])).toBeUndefined()
})

const saved = globalThis.localStorage
afterEach(() => { Object.defineProperty(globalThis, 'localStorage', { value: saved, configurable: true, writable: true }) })
test('files open by themselves until the person turns it off', () => {
  const values = new Map<string, string>()
  Object.defineProperty(globalThis, 'localStorage', { value: { getItem: (k: string) => values.get(k) ?? null, setItem: (k: string, v: string) => { values.set(k, v) } }, configurable: true, writable: true })
  expect(opensFinishedFiles()).toBe(true)
  setOpensFinishedFiles(false); expect(opensFinishedFiles()).toBe(false)
  setOpensFinishedFiles(true); expect(opensFinishedFiles()).toBe(true)
})

test('"Task finished" is not announced for the chat already on screen; anything else is', () => {
  const toast = (id: string, kind: NonNullable<NotificationToastItem['kind']>, sessionId?: string): NotificationToastItem => ({ id, title: id, body: '', kind, ...(sessionId ? { target: { sessionId } } : {}) })
  const all = [toast('here', 'finished', 'a'), toast('there', 'finished', 'b'), toast('asks', 'attention', 'a'), toast('broke', 'failed', 'a'), toast('loose', 'finished')]
  expect(withoutSeen(all, 'a').map(t => t.id)).toEqual(['there', 'asks', 'broke', 'loose'])
})
