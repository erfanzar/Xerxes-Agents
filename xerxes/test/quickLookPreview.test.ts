// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'
import { mkdir, readdir } from 'node:fs/promises'
import { basename, join } from 'node:path'

import { previewWorkspaceFileRich, thumbnailWorkspaceFile, type PreviewKind } from '../src/daemon/filePreview.js'
import { pieSvg, withPieCharts } from '../src/daemon/previews/pieCharts.js'
import { paperOf, plainMarkup, readSlides, readThumbnail, slidesOf, type QuickLookOptions } from '../src/daemon/previews/quickLook.js'
import { readSlideText } from '../src/daemon/previews/slideText.js'
import { defaultSpaceAfter } from '../src/daemon/previews/wordDocument.js'
import { openOfficeZip } from '../src/skills/powerpoint/zip.js'
import { buildDeck } from '../src/tools/office/pptx.js'
import type { PdfCommandRunner } from '../src/tools/pdfRender.js'
import { deckFixture, documentFixture, workbookFixture } from './fixtures/officePreview.js'
import { withTempDir } from './support/tempWorkspace.js'

const PNG = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 0x0d, 0x49, 0x48, 0x44, 0x52])
/** The shape of what macOS writes: bare numbers for lengths, shared styles, one block per slide. */
const DECK = `<html><head><meta charset="utf-8"><style type="text/css">div.slide, div.loading-slide
{
width:960;
height:540;
}
@import url(https://example.com/a.css);
.bg { background-image:url("https://example.com/b.png") }</style></head><body onload="go()"><style type="text/css">.s2.s2.s2 {font-size:48;}</style>
<div class="slide" style="top:0; left:0;"><img src="Attachment1.pdf" style="top:66; width:270;"><script>alert(1)</script><p class="s2" onclick="x()">One</p></div>
<div class="slide" style="top:0; left:0;"><img src="Attachment2.png"><a href="https://example.com">Two</a></div></body></html>`
const PAPER = `<html><head><meta name="viewport" content="width=612, maximum-scale=4.0"><style>td{}</style></head><style type="text/css">.s3.s3.s3 {margin-bottom:0; margin-top:0; text-indent:0;}
.s4.s4.s4 {margin-bottom:0; margin-top:0; text-indent:-18;}
.s5.s5.s5 {margin-bottom:6; margin-top:24;}</style><body class="s0"><p class="s3">Hello</p><table><tr><td class="x"><div style="max-width:150;">Bed</div></td></tr></table><iframe src="https://example.com"></iframe></body></html>`

/** Stands in for the macOS programs, so the tests run anywhere. */
function mac(files: Readonly<Record<string, string | Uint8Array>>, over: Partial<QuickLookOptions> = {}, code = 0): { options: QuickLookOptions; calls: string[][] } {
  const calls: string[][] = []
  const runner: PdfCommandRunner = async argv => {
    calls.push([...argv])
    if (argv[0] === '/usr/bin/osascript') {
      if (argv.some(a => a.includes('URLForApplicationToOpenURL'))) return { code: 0, stdout: 'Microsoft PowerPoint.app\n', stderr: '', timedOut: false }
      for (const path of argv.slice(5)) await Bun.write(`${path}.shown`, PNG)
      return { code: 0, stdout: '', stderr: '', timedOut: false }
    }
    const out = argv[argv.indexOf('-o') + 1]!, name = basename(argv.at(-1)!)
    if (argv[1] === '-t') await Bun.write(join(out, `${name}.png`), PNG)
    else { await mkdir(join(out, `${name}.qlpreview`)); for (const [file, body] of Object.entries(files)) await Bun.write(join(out, `${name}.qlpreview`, file), body) }
    return { code, stdout: '', stderr: '', timedOut: false }
  }
  return { options: { platform: 'darwin', runner, ...over }, calls }
}
const kinds = (...all: PreviewKind[]) => ({ kinds: new Set(all), sheet: 0 })

describe('Quick Look pages', () => {
  test('slides keep their layout with real units, and nothing that runs or loads', () => {
    const deck = slidesOf(DECK)!
    expect([deck.width, deck.height, deck.slides.length, deck.totalSlides]).toEqual([960, 540, 2, 2])
    expect(deck.slides[0]).toContain('top:66px; width:270px;')
    expect(deck.css).toContain('font-size:48px;')
    for (const gone of ['script', 'alert', 'onclick', 'href', 'example.com', '@import']) expect(deck.css + deck.slides.join('')).not.toContain(gone)
    expect(slidesOf('<html><body>Not a deck</body></html>')).toBeUndefined()
    expect(slidesOf('<div class="slide">No size</div>')).toBeUndefined()
  })
  test('markup is stripped however it is written', () => {
    expect(plainMarkup('<P ONCLICK=x>a</P><ScRiPt src=x>b</sCrIpT><base href=x><img src=a.png onerror="b">')).toBe('<P>a</P><img src=a.png>')
  })
  test('a Word page gets the paragraph spacing its styles ask for, and tables their true width', () => {
    const page = paperOf(PAPER, 8)!
    expect(page.width).toBe(612)
    expect(page.css).toContain('p.s3.s3.s3.s3{margin-bottom:8px}')
    // Hanging lists and paragraphs with their own spacing are left alone.
    for (const other of ['p.s4.s4.s4.s4', 'p.s5.s5.s5.s5']) expect(page.css).not.toContain(other)
    expect(page.html).toContain('<div style="width:150px;">Bed</div>')
    expect(page.html).not.toContain('iframe')
    expect(paperOf(PAPER)!.css).not.toContain('p.s3.s3.s3.s3')
    expect(paperOf('<p>no body</p>')).toBeUndefined()
  })
  test('the pictures a deck uses travel with it; shapes are redrawn, unused files are not read, and nothing is left behind', () => withTempDir(async dir => {
    const { options, calls } = mac({ 'Preview.html': DECK, 'Attachment1.pdf': '%PDF', 'Attachment2.png': PNG, 'Attachment3.png': PNG, 'notes.txt': 'x' }, { tempRoot: dir })
    const deck = (await readSlides('/w/Plan.pptx', options))!
    expect(Object.keys(deck.images).sort()).toEqual(['Attachment1.pdf', 'Attachment2.png'])
    expect(deck.images['Attachment1.pdf']).toStartWith('data:image/png;base64,')
    expect(calls[1]!.slice(5).map(p => basename(p))).toEqual(['Attachment1.pdf'])
    expect(await readdir(dir)).toEqual([])
  }, 'quick-look-'))
  test('other systems, a refusal or a page it cannot use all mean no slides', async () => {
    const other = mac({ 'Preview.html': DECK }, { platform: 'linux' })
    expect(await readSlides('/w/a.pptx', other.options)).toBeUndefined()
    expect(await readThumbnail('/w/a.pptx', 100, other.options)).toBeUndefined()
    expect(other.calls).toEqual([])
    expect(await readSlides('/w/a.pptx', mac({ 'Preview.html': DECK }, {}, 1).options)).toBeUndefined()
    expect(await readSlides('/w/a.pptx', mac({ 'Preview.html': '<p>x</p>' }).options)).toBeUndefined()
    expect(await readSlides('/w/a.pptx', mac({}).options)).toBeUndefined()
  })
})

describe('previews of slides and Word files', () => {
  test('slides are drawn where the computer can, else their words are shown and say so', () => withTempDir(async dir => {
    await Bun.write(join(dir, 'Plan.pptx'), deckFixture())
    const look = mac({ 'Preview.html': DECK, 'Attachment2.png': PNG }).options, none: QuickLookOptions = { platform: 'linux' }
    expect(await previewWorkspaceFileRich(dir, 'Plan.pptx', { ...kinds('slides', 'document'), quickLook: look })).toMatchObject({ ok: true, kind: 'slides', width: 960, height: 540, total_slides: 2 })
    expect(await previewWorkspaceFileRich(dir, 'Plan.pptx', { ...kinds('slides', 'document'), quickLook: none })).toMatchObject({
      ok: true, kind: 'document', note: expect.stringContaining('words on the slides'),
      blocks: [{ type: 'heading', level: 2, text: '1. Budget & plan' }, { type: 'paragraph', runs: [{ text: 'Grouped words' }] }, { type: 'table', rows: [['Item', 'Cost'], ['Soil', '$420']] }, { type: 'heading', level: 2, text: '2. Slide' }, { type: 'paragraph', runs: [{ text: 'Thank you' }] }],
    })
    await Bun.write(join(dir, 'Broken.pptx'), 'not a deck')
    expect(await previewWorkspaceFileRich(dir, 'Broken.pptx', { ...kinds('slides', 'document'), quickLook: none })).toMatchObject({ ok: false, reason: 'unreadable', error: expect.stringContaining('default app') })
  }, 'slides-'))
  test('a Word file shows as a page only to an app that asks for one, and falls back to its text', () => withTempDir(async dir => {
    await Bun.write(join(dir, 'Memo.docx'), documentFixture())
    const look = mac({ 'Preview.html': PAPER }).options
    expect(await previewWorkspaceFileRich(dir, 'Memo.docx', { ...kinds('document', 'page'), quickLook: look })).toMatchObject({ ok: true, kind: 'page', width: 612 })
    expect(await previewWorkspaceFileRich(dir, 'Memo.docx', { ...kinds('document'), quickLook: look })).toMatchObject({ ok: true, kind: 'document' })
    expect(await previewWorkspaceFileRich(dir, 'Memo.docx', { ...kinds('document', 'page'), quickLook: { platform: 'linux' } })).toMatchObject({ ok: true, kind: 'document' })
    await Bun.write(join(dir, 'Old.doc'), 'x')
    expect(await previewWorkspaceFileRich(dir, 'Old.doc', { ...kinds('document', 'page'), quickLook: { platform: 'linux' } })).toMatchObject({ ok: false, reason: 'unreadable' })
  }, 'pages-'))
  test('a card gets one picture per version of a file, and hears when the file is gone', () => withTempDir(async dir => {
    await Bun.write(join(dir, 'Plan.pptx'), 'one')
    const { options, calls } = mac({}), drawn = () => calls.filter(c => c[1] === '-t').length
    const first = await thumbnailWorkspaceFile(dir, 'Plan.pptx', undefined, undefined, options)
    expect(first).toMatchObject({ ok: true, path: 'Plan.pptx', kind: 'image', media_type: 'image/png', size: 3, opens_with: 'PowerPoint' })
    await thumbnailWorkspaceFile(dir, 'Plan.pptx', undefined, undefined, options)
    expect(drawn()).toBe(1)
    await Bun.write(join(dir, 'Plan.pptx'), 'changed')
    await thumbnailWorkspaceFile(dir, 'Plan.pptx', undefined, undefined, options)
    expect(drawn()).toBe(2)
    expect(await thumbnailWorkspaceFile(dir, 'Gone.pptx', undefined, undefined, options)).toMatchObject({ ok: false, reason: 'missing' })
    await expect(thumbnailWorkspaceFile(dir, '../elsewhere.pptx', undefined, undefined, options)).rejects.toThrow()
    await Bun.write(join(dir, 'photo.png'), PNG)
    expect(await thumbnailWorkspaceFile(dir, 'photo.png', undefined, undefined, { platform: 'linux' })).toMatchObject({ ok: true, kind: 'image', media_type: 'image/png' })
    await Bun.write(join(dir, 'song.mp3'), 'x')
    expect('kind' in await thumbnailWorkspaceFile(dir, 'song.mp3', undefined, undefined, { platform: 'linux' })).toBe(false)
  }, 'cards-'))
})

test('slide words need a real deck, and default Word spacing comes from the styles', () => {
  expect(() => readSlideText(openOfficeZip(workbookFixture()))).toThrow('not a presentation')
  expect(defaultSpaceAfter(openOfficeZip(documentFixture()))).toBe(0)
})

test('a bullet keeps its words clear of the mark', () => {
  const css = slidesOf(DECK.replace('.s2.s2.s2 {font-size:48;}', '.b { margin-left:-20; padding-right:30; } .c { margin-left:-20; padding-right:12; }'))!.css
  expect(css).toContain('margin-left:0px; padding-right:10px'); expect(css).toContain('margin-left:0px; padding-right:4px')
})

test('share charts show their shares, which macOS leaves out', () => {
  const slide = (type: 'pie' | 'bar') => ({ layout: 'content' as const, title: 'Mix', chart: { kind: type, categories: ['Core & new', 'Other'], series: [{ name: 'Share', values: [75, 25] }] } })
  const { bytes } = buildDeck([slide('pie'), slide('bar')], new Map(), { title: 'Mix', author: 'Test', slideNumbers: false, font: 'Arial', accent: '2F6FB4', now: new Date(0), workbook: () => new Uint8Array([1]) })
  const xml = new TextDecoder().decode(openOfficeZip(bytes).read('ppt/slides/slide1.xml')!), at = /<p:graphicFrame>[\s\S]*?<a:off x="(\d+)" y="(\d+)"/u.exec(xml)!
  const image = (n: number) => `<img src="${n}.png" style="position:absolute; top:${Number(at[2]) / 12_700}px; left:${Number(at[1]) / 12_700}px;">`
  const deck = { width: 960, height: 540, css: '', slides: [image(1), image(2)], totalSlides: 2, images: { '1.png': 'circle', '2.png': 'bars' } }
  const drawn = withPieCharts(deck, bytes).images, svg = Buffer.from(drawn['1.png']!.split(',')[1]!, 'base64').toString()
  for (const text of ['75%', '25%', 'Core &amp; new', 'Other']) expect(svg).toContain(text)
  expect(drawn['2.png']).toBe('bars')
  // A deck whose slides were cut short is left as it came.
  expect(withPieCharts({ ...deck, totalSlides: 3 }, bytes).images['1.png']).toBe('circle')
  expect(pieSvg([{ name: 'All', value: 5, color: '123456' }], 300, 200, true)).toContain('100%')
})
