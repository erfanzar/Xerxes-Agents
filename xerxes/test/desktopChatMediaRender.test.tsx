// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

import { linkTargetOf, openExternalLink } from '../src/desktop/renderer/chatLinks.js'
import { ExecutionDetails, ToolCallRow } from '../src/desktop/renderer/Execution.js'
import { imageSourceOf, loadChatImage } from '../src/desktop/renderer/ImageView.js'
import { Markdown } from '../src/desktop/renderer/markdown.js'
import { toolImagesOf } from '../src/desktop/renderer/toolImages.js'
import type { ToolItem } from '../src/desktop/renderer/types.js'
import { expectMarkupContainsAll } from './support/desktopHarness.js'

const PNG = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACAAAAAQCAAAAABSayKFAAAAMElEQVR42mOQU9E2tLBz9Q6KiE/NLqqob+2ZNHP+0jWbdu4/dubyzQfPGEYVjCQFAOTZBBBEiOEqAAAAAElFTkSuQmCC'
const render = (text: string): string => renderToStaticMarkup(createElement(Markdown, { text }))
const tool = (o: Partial<ToolItem>): ToolItem => ({ id: 't1', verb: 'tool', arg: '', dur: '0.1s', state: 'done', name: 'computer_use', input: '{}', output: '', ...o })

test('a data-URL markdown image renders as a bounded, lazy, enlargeable image with its alt text', () => {
  expectMarkupContainsAll(render(`Here is the chart:\n\n![Weekly chart](${PNG} "title")`), [`<img class="chatimg__img" src="${PNG}" alt="Weekly chart" loading="lazy"`, 'aria-label="Enlarge image: Weekly chart"', '<button type="button" class="chatimg__open"'])
})

test('padded and angled image paths use the same grammar as links, including titles and spaces', () => {
  for (const target of [' ./shots/main.png ', ' <./shots/Main view (1).png> "Title" ']) {
    const html = render('![Screen](' + target + ')')
    expect(html).toContain('Loading image: Screen')
    expect(html).not.toContain('md__link--file')
  }
  expect(render('![External]( <https://example.com/image.png> )')).toContain('Web image (not loaded)')
})

test('a file-path image is never referenced by path: it waits for the host read', () => {
  for (const src of ['./out/shot.png', 'out/shot.png', '/tmp/shot.png', 'file:///tmp/shot.png']) {
    const html = render(`![shot](${src})`)
    expect(html).toContain('Loading image: shot'); expect(html).not.toContain('<img'); expect(html).not.toContain(`src="${src}"`)
  }
})

test('web images are not fetched: they show as a link', () => {
  const html = render('![logo](https://example.com/logo.png)')
  expect(html).not.toContain('<img')
  expectMarkupContainsAll(html, ['Web image (not loaded)', 'href="https://example.com/logo.png"'])
})

test('refused images say why in one inline line', () => {
  for (const [src, msg] of [['data:image/png;base64,abc', 'Image unavailable: the image data is not valid base64'], ['data:text/html;base64,PGI+', 'Image unavailable: not an image data URL'], ['notes.txt', 'Image unavailable: only PNG, JPEG, GIF, WebP and SVG images can be shown'], ['javascript:alert(1)', 'Image unavailable']] as const) {
    expect(render(`![x](${src})`)).toContain(msg)
  }
  expect(render('![x](javascript:alert(1))')).not.toContain('<img')
})

test('links: web and mail links keep their URL as tooltip, file paths open in Files, others are inert', () => {
  expectMarkupContainsAll(render('see [the docs](https://example.com/docs "Docs") and [mail](mailto:a@example.com)'), ['<a class="md__link" href="https://example.com/docs" title="https://example.com/docs" rel="noreferrer noopener">the docs</a>', 'href="mailto:a@example.com"'])
  const file = render('open [the runner](src/streaming/loop.ts:42)')
  expect(file).toContain('class="md__link md__link--file" role="link" tabindex="0" title="src/streaming/loop.ts:42">the runner</a>')
  expect(file).not.toContain('href=')
  const inert = render('[x](javascript:alert(1)) [y](#top) [z](ftp://host/file)')
  expect(inert).not.toContain('href='); expect(inert).toContain('md__link--inert')
})

test('bare URLs in prose become links, trailing punctuation stays prose, code is left alone', () => {
  expectMarkupContainsAll(render('Read https://example.com/a_(b). Then (https://example.com/c), done.'), ['href="https://example.com/a_(b)"', '</a>. Then (', 'href="https://example.com/c"', '</a>), done.'])
  const code = render('run `curl https://example.com/x` now\n\n```\nhttps://example.com/y\n```')
  expect(code).not.toContain('md__link'); expect(code).toContain('<code>curl https://example.com/x</code>')
  expect(render('bold **https://example.com/z** text')).toContain('<strong>https://example.com/z</strong>')
})

test('link and image targets are classified from text alone', () => {
  for (const [inp, exp] of [['https://example.com', { kind: 'external', url: 'https://example.com/' }], ['src/a.ts#L10', { kind: 'file', path: 'src/a.ts' }], ['/abs/My%20File.md:3:1', { kind: 'file', path: '/abs/My File.md' }], ['C:\\work\\a.ts', { kind: 'file', path: 'C:\\work\\a.ts' }], ['file:///etc/hosts', { kind: 'file', path: '/etc/hosts' }]] as const) {
    expect(linkTargetOf(inp)).toEqual(exp)
  }
  for (const inert of ['javascript:alert(1)', 'vbscript:x', '#anchor', '//evil.example', 'data:text/html,x', '']) expect(linkTargetOf(inert)).toEqual({ kind: 'inert' })
  expect(imageSourceOf(PNG)).toEqual({ kind: 'data', url: PNG })
  expect(imageSourceOf('https://example.com/a.png')).toEqual({ kind: 'web', url: 'https://example.com/a.png' })
  expect(imageSourceOf('out/a.webp')).toEqual({ kind: 'file', path: 'out/a.webp' })
  expect(imageSourceOf('ftp://x/a.png')).toEqual({ kind: 'refused', error: 'only file paths, data URLs and web links can be images' })
})

test('opening a link goes through the host and refuses other schemes before it', async () => {
  const opened: string[] = []
  await openExternalLink('https://example.com/x', { openExternal: async u => { opened.push(u); return true } })
  expect(opened).toEqual(['https://example.com/x'])
  await expect(openExternalLink('javascript:alert(1)', { openExternal: async () => true })).rejects.toThrow('Only http, https and mailto')
  await expect(openExternalLink('https://example.com/', { openExternal: async () => false })).rejects.toThrow('could not open')
})

test('image reads go through the bridge, never reject, and cache only successes', async () => {
  let reads = 0
  const bridge = { imageData: async () => (++reads === 1 ? { ok: false as const, error: 'the file does not exist' } : { ok: true as const, url: PNG }) }
  expect(await loadChatImage('pending.png', { cwd: '/w' }, bridge)).toEqual({ ok: false, error: 'the file does not exist' })
  expect(await loadChatImage('pending.png', { cwd: '/w' }, bridge)).toEqual({ ok: true, url: PNG })
  expect(await loadChatImage('pending.png', { cwd: '/w' }, bridge)).toEqual({ ok: true, url: PNG })
  expect(reads).toBe(2)
  expect(await loadChatImage('x.png', {}, { imageData: async () => { throw new Error('boom') } })).toEqual({ ok: false, error: 'boom' })
  expect(await loadChatImage('x.png', {}, {})).toEqual({ ok: false, error: 'this version of the app cannot read image files' })
})

test('tool steps carry their images: screenshots, MCP image blocks, saved files and image reads', () => {
  expect(toolImagesOf(tool({ output: JSON.stringify({ _multimodal: true, content: [{ type: 'text', text: 'Screen capture: 32 x 16' }, { type: 'image_url', image_url: { url: PNG } }], text_summary: 'Screen capture: 32 x 16' }) }))).toEqual([{ src: PNG, alt: 'Image from computer_use' }])
  expect(toolImagesOf(tool({ name: 'mcp.render', output: JSON.stringify({ content: [{ type: 'image', data: PNG.slice(22), mime_type: 'image/png' }] }) }))).toEqual([{ src: PNG, alt: 'Image from render' }])
  expect(toolImagesOf(tool({ name: 'generate_image', output: JSON.stringify({ saved: [{ path: 'out/cat.png', media_type: 'image/png', bytes: 10 }] }) }))).toEqual([{ src: 'out/cat.png', alt: 'cat.png' }])
  expect(toolImagesOf(tool({ name: 'ReadFile', input: JSON.stringify({ file_path: 'docs/diagram.svg' }), output: '<svg/>' }))).toEqual([{ src: 'docs/diagram.svg', alt: 'diagram.svg' }])
  expect(toolImagesOf(tool({ name: 'ReadFile', input: JSON.stringify({ file_path: 'a.ts' }), output: 'code' }))).toEqual([])
  expect(toolImagesOf(tool({ output: 'plain text, no picture' }))).toEqual([])
})

test('the opened tool step shows the pictures it carries, and a failed step does not', () => {
  const screenshot = tool({ output: JSON.stringify({ _multimodal: true, content: [{ type: 'image_url', image_url: { url: PNG } }], text_summary: 'capture' }) })
  expectMarkupContainsAll(renderToStaticMarkup(createElement(ExecutionDetails, { item: screenshot })), ['class="toolimages"', `<img class="chatimg__img" src="${PNG}" alt="Image from computer_use"`])
  expect(renderToStaticMarkup(createElement(ExecutionDetails, { item: { ...screenshot, state: 'failed', error: 'denied' } }))).not.toContain('toolimages')
  const row = renderToStaticMarkup(createElement(ToolCallRow, { item: tool({ name: 'ReadFile', input: JSON.stringify({ file_path: 'a.png' }), output: '' }), label: 'Read' }))
  expect(row).toContain('execution-row'); expect(row).not.toContain('filetool')
})
