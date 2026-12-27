// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

import { FileActions, PDF_VIEW, PREVIEW_KINDS, previewReplyOf, renderedViewOf, requestKinds, requestPreview, RichFilePreview, shownNote, type RichPreview } from '../src/desktop/renderer/FilePreview.js'
import { paperPage, slidePage } from '../src/desktop/renderer/SlidesView.js'
import { expectMarkupContainsAll } from './support/desktopHarness.js'
import { previewImageRequests, readPreviewImages } from '../src/desktop/renderer/filePreviewImages.js'

const render = (preview: RichPreview, requestedSheet = 0) =>
  renderToStaticMarkup(createElement(RichFilePreview, { preview, requestedSheet, chooseSheet: () => {}, actions: createElement('button', null, 'Open in default app') }))

test('every request names the kinds the panel draws; Source view leaves the rendered kind out', async () => {
  expect(requestKinds('out/discrepancies.csv', false)).toEqual([...PREVIEW_KINDS])
  expect(requestKinds('out/discrepancies.csv', true)).not.toContain('table')
  expect(requestKinds('logo.svg', true)).not.toContain('image')
  expect(requestKinds('page.html', true)).not.toContain('html')
  expect(requestKinds('README.md', true)).toEqual([...PREVIEW_KINDS])
  expect(renderedViewOf('a.tsv')).toBe('table'); expect(renderedViewOf('a.xlsx')).toBeUndefined()
  const calls: unknown[] = []
  const reply = await requestPreview({ call: async (m, p) => { calls.push([m, p]); return { ok: true, kind: 'table', header: ['a'], rows: [['1']], total_rows: 1, total_columns: 1 } } }, 'key-1', 'b.xlsx', { source: false, sheet: 2 })
  expect(calls).toEqual([['workspace.filePreview', { path: 'b.xlsx', kinds: [...PREVIEW_KINDS], sheet: 2, session_key: 'key-1' }]])
  expect(reply.rich).toMatchObject({ kind: 'table', header: ['a'] })
})

test('replies are read defensively: text from older runtimes, typed unavailability, and real failures', () => {
  expect(previewReplyOf('a.ts', { ok: true, path: 'a.ts', content: 'x', truncated: false, version: 'v' })).toEqual({ file: { path: 'a.ts', content: 'x', version: 'v', truncated: false } })
  expect(previewReplyOf('p.html', { ok: true, kind: 'html', content: '<b>x</b>', truncated: false })).toMatchObject({ file: { content: '<b>x</b>', version: null }, rich: { kind: 'html', content: '<b>x</b>' } })
  expect(previewReplyOf('big.pdf', { ok: false, reason: 'too_large', error: 'This file is 48 MB.' })).toEqual({ rich: { kind: 'unavailable', path: 'big.pdf', reason: 'too_large', message: 'This file is 48 MB.' } })
  expect(() => previewReplyOf('x', { ok: false, error: 'File preview is limited to the selected workspace' })).toThrow('selected workspace')
  expect(() => previewReplyOf('x.png', { ok: true, kind: 'image', media_type: 'text/html', data: '' })).toThrow('image type')
  expect(previewReplyOf('x.new', { ok: true, kind: 'hologram' }).rich).toMatchObject({ kind: 'unavailable', message: expect.stringContaining('Update the app') })
  expect(previewReplyOf('a.csv', { ok: true, kind: 'table', header: ['h', 2], rows: [[null, '<b>']], total_rows: -4 }).rich).toMatchObject({ header: ['h', '2'], rows: [['', '<b>']], totalRows: 0 })
})

test('a capped table says how much it shows', () => {
  expect(shownNote(1000, 52340, 3, 3, true)).toBe('Showing 1,000 of 52,340 rows')
  expect(shownNote(5, 5, 100, 230, true)).toBe('Showing the first 100 of 230 columns')
  expect(shownNote(1000, 2000, 100, 230, true)).toBe('Showing 1,000 of 2,000 rows, first 100 of 230 columns')
  expect(shownNote(2, 2, 2, 2, true)).toBe('Long cells are shortened')
  expect(shownNote(2, 2, 2, 2, false)).toBe('')
  expectMarkupContainsAll(render({ kind: 'table', path: 'out/discrepancies.csv', header: ['id', 'amount'], rows: [['1', '<script>x</script>']], totalRows: 4000, totalColumns: 2, truncated: true, encoding: 'windows-1252' }), ['Showing 1 of 4,000 rows. Read as Windows-1252 text', '<th scope="col">amount</th>', '&lt;script&gt;x&lt;/script&gt;', 'aria-label="Table: discrepancies.csv"'])
})

test('a workbook shows sheet tabs, column letters and row numbers; a chart sheet explains itself', () => {
  const sheet: RichPreview = { kind: 'sheet', path: 'book.xlsx', sheets: [{ name: 'Data', hidden: false }, { name: 'Secret', hidden: true }], sheet: 0, rows: [['Item', '12.50%'], ['', '']], totalRows: 2, totalColumns: 2, truncated: false, notice: '' }
  expectMarkupContainsAll(render(sheet), ['role="tablist"', 'aria-selected="true"', 'title="Secret (hidden sheet)"', '<th scope="col">A</th><th scope="col">B</th>', '<th class="file-grid__index" scope="row">2</th>', 'class="is-number">12.50%'])
  expect(render(sheet, 1)).toContain('Loading Secret…')
  expect(render({ ...sheet, rows: [], notice: 'This sheet is a chart. Open the workbook to see it.' })).toContain('This sheet is a chart')
})

test('a Word document draws headings, emphasis, lists with their markers and tables', () => {
  const html = render({ kind: 'document', path: 'report.docx', truncated: true, blocks: [{ type: 'heading', level: 2, text: 'Findings' }, { type: 'paragraph', runs: [{ text: 'Revenue grew ' }, { text: '12%', bold: true }, { text: ' fast', italic: true, underline: true }] }, { type: 'list_item', ordered: true, level: 0, marker: '1.', runs: [{ text: 'Step one' }] }, { type: 'list_item', ordered: true, level: 1, marker: '1.a)', runs: [{ text: 'Sub step' }] }, { type: 'paragraph', runs: [{ text: 'After' }] }, { type: 'table', rows: [['Region', 'Revenue'], ['EMEA', '1,200']] }] })
  expectMarkupContainsAll(html, ['only its beginning is shown', '<h2>Findings</h2>', '<strong>12%</strong>', '<em><u> fast</u></em>', '>1.a)</span>', '<td>EMEA</td>'])
  expect(html.match(/<ul class="file-docx__list">/g)?.length).toBe(1)
})

test('a PDF fills the panel: page to width, no strip of small pages', () => {
  expect(render({ kind: 'pdf', path: 'out/Plan.pdf', data: btoa('%PDF-1.4') })).toMatch(new RegExp(`class="file-pdf" src="blob:[^"]+${PDF_VIEW.replace('&', '&amp;')}" title="PDF: Plan.pdf"`))
})

test('slides and pages are read defensively, and only pictures travel with them', () => {
  const images = { 'Attachment1.png': 'data:image/png;base64,AAAA', 'bad.png': 'https://example.com/x.png', 'worse.svg': 'data:text/html;base64,AAAA' }
  expect(previewReplyOf('a.pptx', { ok: true, kind: 'slides', width: 960, height: 540, css: '.s{}', slides: ['<div class="slide">One</div>'], images, total_slides: 3 }).rich)
    .toEqual({ kind: 'slides', path: 'a.pptx', width: 960, height: 540, css: '.s{}', slides: ['<div class="slide">One</div>'], images: { 'Attachment1.png': 'data:image/png;base64,AAAA' }, totalSlides: 3 })
  for (const bad of [{ slides: [] }, { slides: ['x'], width: 0, height: 5 }]) expect(() => previewReplyOf('a.pptx', { ok: true, kind: 'slides', width: 1, height: 1, ...bad })).toThrow('slides')
  expect(previewReplyOf('a.docx', { ok: true, kind: 'page', width: 612, css: '', html: '<body>Hi</body>', images }).rich).toMatchObject({ kind: 'page', width: 612, html: '<body>Hi</body>' })
  expect(previewReplyOf('a.pptx', { ok: true, kind: 'document', blocks: [], note: 'Only the words.' }).rich).toMatchObject({ kind: 'document', note: 'Only the words.' })
})

test('a slide or page is sealed: no scripts, nothing loaded, missing pictures hidden', () => {
  const page = slidePage({ width: 960, height: 540, css: '.a{color:red}</style><script>x</script>', images: { 'Attachment1.png': 'data:image/png;base64,AAAA' } }, '<div class="slide"><img src="Attachment1.png"><img src="https://example.com/track.png"></div>')
  expectMarkupContainsAll(page, ["default-src 'none'; img-src data:; style-src 'unsafe-inline'", ' src="data:image/png;base64,AAAA"', 'width:960px;height:540px'])
  for (const s of ['example.com', '</style><script>', '</script>']) expect(page).not.toContain(s)
  expect(paperPage({ width: 612, css: '', images: {}, html: '<body><p>Hi</p></body>' })).toContain('width:612px')
  const deck: RichPreview = { kind: 'slides', path: 'out/Plan.pptx', width: 960, height: 540, css: '', slides: ['a', 'b'], images: {}, totalSlides: 5 }
  expectMarkupContainsAll(render(deck), ['aria-label="Slides: Plan.pptx"', 'Showing the first 2 of 5 slides.', 'aspect-ratio:960 / 540'])
  expect(render({ kind: 'document', path: 'a.pptx', blocks: [], truncated: false, note: 'These are the words on the slides.' })).toContain('These are the words on the slides.')
})

test('local HTML starts in an isolated interactive frame while unscoped previews stay static', () => {
  const preview = { kind: 'html' as const, path: './gallery.html', content: '<div id="grid"></div><script>document.getElementById("grid").textContent="Ready"</script>' }
  const page = renderToStaticMarkup(createElement(RichFilePreview, { preview, localRoot: '/work', requestedSheet: 0, chooseSheet: () => {}, actions: null }))
  expectMarkupContainsAll(page, ['sandbox="allow-scripts"', 'srcDoc="', 'Opening preview…', 'Static preview'])
  expect(page).not.toContain('allow-same-origin')
  expect(page).not.toContain('allow-popups')
  expect(page).not.toContain('allow-forms')
  expect(page).not.toContain('getElementById')
})

test('gallery assets are explicit raster references confined to the workspace or temporary report tree', async () => {
  const source = `<script>const rows = ["shot.png", "../details/verified/light%20mode.jpg", "shot.png",
    "../../secret.png", "../.private/x.png", "../other.svg", "/etc/example.png", "file:///a.png",
    "https://example.com/image.jpg", "%2e%2e/%2e%2e/out.png","//server/share/test.png"]</script>`
  const gallery = previewImageRequests('/private/tmp/report-1/gallery.html', source, '/work')
  expect([...gallery.values()]).toEqual([
    { path: 'report-1/shot.png', cwd: '/private/tmp/' },
    { path: 'details/verified/light mode.jpg', cwd: '/private/tmp/' },
  ])
  expect([...previewImageRequests('./reports/index.html', source, '/work').values()]).toEqual([
    { path: 'reports/shot.png', cwd: '/work' },
    { path: 'details/verified/light mode.jpg', cwd: '/work' },
  ])
  expect([...previewImageRequests('/user/docs/test.html', source, '/work').values()]).toEqual([{ path: 'shot.png', cwd: '/user/docs/' }])
  const images = await readPreviewImages(gallery, async ({ path }) => path.endsWith('png')
    ? { ok: true, url: 'data:image/png;base64,IA==' } : { ok: false, error: 'missing' }, new AbortController().signal)
  expect([...images.keys()]).toEqual(['shot.png'])
  expect(images.get('shot.png')?.type).toBe('image/png')
  expect(images.get('shot.png')?.size).toBe(1)
  const stopped = await readPreviewImages(gallery, async () => { throw new Error('cancelled') }, AbortSignal.abort())
  expect(stopped.size).toBe(0)
})

test('unscoped HTML renders in an empty sandbox, images as data URLs, and unavailable files offer the actions', () => {
  const page = render({ kind: 'html', path: 'page.html', content: '<h1>Hi</h1><script>alert(1)</script>' })
  expectMarkupContainsAll(page, ['sandbox=""', 'Run interactive', 'srcDoc="&lt;h1&gt;Hi&lt;/h1&gt;&lt;script&gt;alert(1)&lt;/script&gt;"'])
  expect(page).not.toContain('allow-scripts'); expect(page).not.toContain('<script>')
  expectMarkupContainsAll(render({ kind: 'image', path: 'logo.svg', mediaType: 'image/svg+xml', data: 'PHN2Zy8+' }), ['src="data:image/svg+xml;base64,PHN2Zy8+"', 'alt="logo.svg"'])
  expectMarkupContainsAll(render({ kind: 'unavailable', path: 'big.pdf', reason: 'too_large', message: 'This file is 48 MB. Previews of PDFs are limited to 10 MB.' }), ['limited to 10 MB', 'Open in default app'])
})

test('Open and Show in Finder are offered on every file, and disabled with a reason on an SSH workspace', () => {
  const local = renderToStaticMarkup(createElement(FileActions, { path: './out/a.xlsx', cwd: '/work', remote: false }))
  expect(local).toContain('Open in default app'); expect(local).toMatch(/Show in (Finder|folder)/)
  expectMarkupContainsAll(renderToStaticMarkup(createElement(FileActions, { path: './out/a.xlsx', cwd: '/work', remote: true })), ['disabled=""', 'on the SSH host'])
})
