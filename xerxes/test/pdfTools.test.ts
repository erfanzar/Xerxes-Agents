// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdir, readdir, readFile, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { expect, test } from 'bun:test'

import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { buildLeanSystemPrompt } from '../src/runtime/leanPrompt.js'
import { runResultChecks } from '../src/runtime/resultChecks.js'
import { DataBoundary, parseDataBoundaryConfig } from '../src/security/dataBoundary.js'
import { isWritingTool } from '../src/streaming/permissions.js'
import { documentImagePaths, inlineSvgAsImages, preparePdfHtml, sanitizeCss } from '../src/tools/pdfHtml.js'
import {
  createMacOSPdfRenderer, osascriptError, PDF_RENDER_JXA, type PdfCommandRunner, type PdfRenderPort, type PdfRenderRequest,
} from '../src/tools/pdfRender.js'
import { PDF_WRITER_DEFINITION, registerPdfTools, type PdfToolOptions } from '../src/tools/pdfTools.js'
import type { JsonObject, ToolCall } from '../src/types/toolCalls.js'
import { makeTempDir, withTempWorkspace } from './support/tempWorkspace.js'

const FAKE_PDF = '%PDF-1.3\n1 0 obj << /Type /Catalog >> endobj\ntrailer << /Root 1 0 R >>\n%%EOF\n'
const TOKEN = 'PAGEBREAKTOKEN01'
// 1x1 PNG.
const PNG = Uint8Array.from(atob('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=='), c => c.charCodeAt(0))
const call = (args: JsonObject): ToolCall => ({ id: crypto.randomUUID(), type: 'function', function: { name: 'PdfWriter', arguments: args } })

interface Rendered { readonly request: PdfRenderRequest; readonly html: string; readonly signal: AbortSignal | undefined }
interface FakeOptions { readonly pages?: number; readonly output?: string | null; readonly fail?: Error; readonly waitForAbort?: boolean }

function fakeRenderer(log: Rendered[], o: FakeOptions = {}): PdfRenderPort {
  return {
    async render(request, signal) {
      log.push({ request, html: await readFile(request.htmlPath, 'utf8'), signal })
      if (o.waitForAbort) await new Promise<void>((_, reject) => signal?.addEventListener('abort', () => reject(new Error('PDF rendering was cancelled')), { once: true }))
      if (o.fail) throw o.fail
      if (o.output !== null) await writeFile(request.pdfPath, o.output ?? FAKE_PDF)
      return { pages: o.pages ?? 1, images: 0, scaledImages: 0 }
    },
  }
}

interface PdfHarness {
  readonly dir: string; readonly scratch: string; readonly log: Rendered[]
  readonly exec: (args: JsonObject, signal?: AbortSignal) => Promise<string>
  readonly run: (args: JsonObject) => Promise<JsonObject>
  readonly write: (rel: string, content: string) => Promise<string>
}

const withPdf = (body: (h: PdfHarness) => Promise<void>, fake: FakeOptions = {}, extra: Partial<PdfToolOptions> = {}) =>
  withTempWorkspace(async ({ dir, paths, write }) => {
    const scratch = await makeTempDir('xerxes-pdf-scratch-'), log: Rendered[] = [], reg = new ToolRegistry()
    registerPdfTools(reg, {
      resolvePath: c => paths.resolve(c), resolveReadable: c => paths.resolveReadable(c), platform: 'darwin',
      renderer: fakeRenderer(log, fake), tempRoot: scratch, pageBreakToken: () => TOKEN, ...extra,
    })
    const exec = (args: JsonObject, signal?: AbortSignal) => reg.execute(call(args), { metadata: {} }, signal)
    await body({ dir, scratch, log, exec, run: async args => JSON.parse(await exec(args)) as JsonObject, write })
  }, 'xerxes-pdf-')

test('PdfWriter turns Markdown into a sanitized UTF-8 document, renders it and writes the PDF into the workspace', () =>
  withPdf(async ({ dir, scratch, log, run }) => {
    const result = await run({ path: 'out/report.pdf', markdown: '# Q4 ∈ τ ≈ → report\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n\\pagebreak\n\n- [x] shipped\n\n<script>alert(1)</script>' })
    expect(result).toMatchObject({ success: true, file_path: 'out/report.pdf', pages: 1, title: 'Q4 ∈ τ ≈ → report', page_size: 'letter', orientation: 'portrait' })
    expect(result.warnings).toBeUndefined()
    expect(new TextDecoder().decode((await readFile(join(dir, 'out/report.pdf'))).subarray(0, 5))).toBe('%PDF-')
    const [{ request, html }] = log as [Rendered]
    expect(request).toMatchObject({ pageWidth: 612, pageHeight: 792, margin: 54, title: 'Q4 ∈ τ ≈ → report', pageBreakMarker: TOKEN, maxPages: 500, pageNumbers: true })
    expect(html.startsWith('<!DOCTYPE html><meta charset="utf-8"><style>')).toBe(true)
    expect(html).toContain('<table>'); expect(html).toContain('∈ τ ≈ →'); expect(html).toContain('☑')
    expect(html).toContain(`<p>${TOKEN}</p>`)
    expect(html).not.toContain('<script')
    // The scratch folder is private to the call and removed afterwards.
    expect(await readdir(scratch)).toEqual([])
  }))

test('PdfWriter reads source_path documents, embeds their workspace images and reports what it left out', () =>
  withPdf(async ({ dir, log, run, write }) => {
    await mkdir(join(dir, 'docs/img'), { recursive: true })
    await writeFile(join(dir, 'docs/img/chart.png'), PNG)
    await write('docs/report.html', '<html><head><title>Sales &amp; Ops</title></head><body><h1>Other</h1><img src="img/chart.png"><img src="https://example.com/x.png"><img src="../../outside.png"><link rel="stylesheet" href="s.css"></body></html>')
    const result = await run({ path: 'docs/report.pdf', source_path: 'docs/report.html', page_numbers: false })
    expect(result.title).toBe('Sales & Ops')
    const warnings = result.warnings as string[]
    expect(warnings.some(w => w.includes('https://example.com/x.png') && w.includes('never fetched'))).toBe(true)
    expect(warnings.some(w => w.includes('../../outside.png'))).toBe(true)
    expect(warnings.some(w => w.includes('linked stylesheet'))).toBe(true)
    const [{ request, html }] = log as [Rendered]
    expect(request.pageNumbers).toBe(false)
    expect(html).toContain('src="data:image/png;base64,')
    expect(html).not.toContain('example.com'); expect(html).not.toContain('<link')
    // Styled? No: plain HTML gets the base stylesheet too.
    expect(html).toContain('font-family: "Helvetica Neue"')
  }))

test('PdfWriter refuses silent overwrite before rendering, and replaces with overwrite=true', () =>
  withPdf(async ({ dir, log, exec, run, write }) => {
    await write('a.pdf', 'old')
    await expect(exec({ path: 'a.pdf', markdown: '# one' })).rejects.toThrow('overwrite')
    expect(log).toHaveLength(0)
    expect(await readFile(join(dir, 'a.pdf'), 'utf8')).toBe('old')
    expect((await run({ path: 'a.pdf', markdown: '# two', overwrite: true })).success).toBe(true)
    expect((await readFile(join(dir, 'a.pdf'), 'utf8')).startsWith('%PDF-')).toBe(true)
  }))

test('PdfWriter validates its arguments and refuses paths outside the workspace', () =>
  withPdf(async ({ exec, write, log }) => {
    await write('notes.rtf', 'x')
    await write('blank.md', '   \n')
    for (const [args, needle] of [
      [{ path: 'a.txt', markdown: '# x' }, '.pdf'],
      [{ path: 'a.pdf' }, 'exactly one'],
      [{ path: 'a.pdf', markdown: '# x', html: '<p>x</p>' }, 'exactly one'],
      [{ path: 'a.pdf', markdown: '  ' }, 'empty'],
      [{ path: 'a.pdf', markdown: '# x', page_size: 'tabloid' }, 'page_size'],
      [{ path: 'a.pdf', markdown: '# x', orientation: 'sideways' }, 'orientation'],
      [{ path: 'a.pdf', markdown: '# x', margin: 4 }, 'margin'],
      [{ path: 'a.pdf', source_path: 'notes.rtf' }, 'source_path'],
      [{ path: 'a.pdf', source_path: 'missing.md' }, 'does not exist'],
      [{ path: 'a.pdf', source_path: 'blank.md' }, 'empty'],
      [{ path: '../escape.pdf', markdown: '# x' }, 'escapes workspace'],
      [{ path: 'a.pdf', source_path: '/etc/hosts.md' }, 'escapes workspace'],
    ] as const) await expect(exec(args as JsonObject)).rejects.toThrow(needle)
    expect(log).toHaveLength(0)
  }))

test('PdfWriter refuses clearly on hosts other than macOS without rendering or writing', () =>
  withPdf(async ({ dir, exec, log }) => {
    await expect(exec({ path: 'a.pdf', markdown: '# x' })).rejects.toThrow('works only on macOS, and this host is linux')
    await expect(exec({ path: 'a.pdf', markdown: '# x' })).rejects.toThrow('Do not install PDF libraries')
    expect(log).toHaveLength(0)
    expect(await readdir(dir)).toEqual([])
  }, {}, { platform: 'linux' }))

test('PdfWriter surfaces renderer failures and leaves no partial file', async () => {
  await withPdf(async ({ dir, scratch, exec }) => {
    await expect(exec({ path: 'a.pdf', markdown: '# x' })).rejects.toThrow('macOS could not render the PDF: boom')
    expect(await readdir(dir)).toEqual([])
    expect(await readdir(scratch)).toEqual([])
  }, { fail: new Error('macOS could not render the PDF: boom') })
  await withPdf(async ({ dir, exec }) => {
    await expect(exec({ path: 'a.pdf', markdown: '# x' })).rejects.toThrow('not a PDF')
    expect(await readdir(dir)).toEqual([])
  }, { output: 'plain text' })
  await withPdf(async ({ exec }) => {
    await expect(exec({ path: 'a.pdf', markdown: '# x' })).rejects.toThrow('without writing a file')
  }, { output: null })
})

test('PdfWriter passes cancellation to the renderer', () =>
  withPdf(async ({ dir, exec, log }) => {
    const controller = new AbortController()
    const pending = exec({ path: 'a.pdf', markdown: '# x' }, controller.signal)
    while (log.length === 0) await Bun.sleep(1)
    expect(log[0]!.signal).toBe(controller.signal)
    controller.abort()
    await expect(pending).rejects.toThrow('cancelled')
    expect(await readdir(dir)).toEqual([])
  }, { waitForAbort: true }))

test('PdfWriter sizes the page from page_size, orientation and margin', () =>
  withPdf(async ({ log, run }) => {
    await run({ path: 'a.pdf', markdown: '# x', page_size: 'a4', orientation: 'landscape', margin: 36, title: 'Explicit' })
    expect(log[0]!.request).toMatchObject({ pageWidth: 841.89, pageHeight: 595.28, margin: 36, title: 'Explicit' })
    await run({ path: 'b.pdf', markdown: 'no heading here' })
    expect(log[1]!.request.title).toBe('b')
  }))

test('the PdfWriter description names its footguns and stays long enough to act on', () => {
  const description = PDF_WRITER_DEFINITION.function.description
  expect(description.length).toBeGreaterThan(240)
  for (const needle of ['only on macOS', 'never install PDF libraries', 'never fetched', '\\pagebreak', 'overwrite=true']) expect(description).toContain(needle)
})

const prepare = (kind: 'markdown' | 'html' | 'text', text: string) =>
  preparePdfHtml({ kind, text, pageBreakMarker: TOKEN }, { resolveReadable: async c => { throw new Error(`no access to ${c}`) } })

test('preparePdfHtml strips active and remote content, forces UTF-8 and marks page breaks', async () => {
  const out = await prepare('html', [
    '<!doctype html><html><head><meta charset="windows-1252"><meta http-equiv="refresh" content="0;url=http://x"><base href="http://x/">',
    '<style>@import url("http://x/a.css"); body { background: url(http://x/bg.png) } p { color: red }</style></head>',
    '<body onload="steal()"><a href="javascript:alert(1)">js</a> <a href="https://ok.example/">ok</a>',
    '<iframe src="http://x"></iframe><object data="x.swf"></object><video src="v.mp4"></video>',
    '<p style="color: blue; background-image: url(http://x/p.png)">styled</p>',
    '<h2 style="page-break-before: always">Two</h2><div style="break-after: page">end</div><hr class="page-break">',
    '<input type="checkbox"> todo</body></html>',
  ].join(''))
  for (const gone of ['windows-1252', 'refresh', '<base', '@import', 'http://x', 'onload', 'javascript:', '<iframe', '<object', '<video']) expect(out.html).not.toContain(gone)
  expect(out.html.startsWith('<!doctype html><meta charset="utf-8">')).toBe(true)
  expect(out.html).toContain('<a href="https://ok.example/">ok</a>')
  expect(out.html).toContain('color: blue')
  expect(out.html).toMatch(/☐\s+todo/u)
  expect(out.pageBreaks).toBe(3)
  expect(out.html.split(`<p>${TOKEN}</p>`)).toHaveLength(4)
  expect(out.warnings).toEqual(['A CSS @import was dropped; put the CSS in the document.', 'A CSS url() was dropped; only inline data: images are allowed in CSS.'])
})

test('preparePdfHtml gives Markdown, text and unstyled HTML the base stylesheet but leaves styled HTML alone', async () => {
  expect((await prepare('markdown', '# Hi')).html).toContain('font-family: "Helvetica Neue"')
  expect((await prepare('html', '<p>plain</p>')).html).toContain('font-family: "Helvetica Neue"')
  expect((await prepare('html', '<p style="font-size: 9pt">mine</p>')).html).not.toContain('Helvetica Neue')
  const text = await prepare('text', 'a < b & "c"\n\tindented')
  expect(text.html).toContain('<pre class="xerxes-plain-text">a &lt; b &amp; &quot;c&quot;\n\tindented</pre>')
  expect(text.title).toBeUndefined()
  // A Markdown \pagebreak line becomes a break; the same text inside a sentence does not.
  expect((await prepare('markdown', 'one\n\n\\pagebreak\n\ntwo \\pagebreak inline')).pageBreaks).toBe(1)
  // An injected converter replaces Bun.markdown.
  const injected = await preparePdfHtml({ kind: 'markdown', text: 'x', pageBreakMarker: TOKEN }, { resolveReadable: async c => c, markdownToHtml: () => '<h1>From port</h1>' })
  expect(injected.title).toBe('From port')
  await expect(preparePdfHtml({ kind: 'html', text: 'x', pageBreakMarker: 'bad marker' }, { resolveReadable: async c => c })).rejects.toThrow('pageBreakMarker')
})

test('inline svg becomes an image AppKit can draw, with a namespace and a size taken from its viewBox', () => {
  const { html, converted } = inlineSvgAsImages('<p>a</p><svg viewBox="0 0 120 40"><svg x="1"><rect/></svg><use href="#d"/></svg><svgx></svgx><SVG width="5"></SVG>')
  expect(converted).toBe(2)
  const images = [...html.matchAll(/base64,([A-Za-z0-9+/=]+)/gu)].map(m => atob(m[1]!))
  expect(images[0]).toBe('<svg height="40" width="120" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 40"><svg x="1"><rect/></svg><use href="#d"/></svg>')
  expect(images[1]).toContain('xmlns="http://www.w3.org/2000/svg"')
  expect(html).toContain('<svgx></svgx>')
  expect(inlineSvgAsImages('<svg><rect/>').converted).toBe(0)
})

test('documentImagePaths lists only local images, from HTML and Markdown', () => {
  expect(documentImagePaths('<img src="a.png"> <IMG alt=x src=\'b%20c.png?v=1\'> <img src=d.png> ![x](e.png) ![y](<f g.png>) <img src="https://h/i.png"> ![z](//cdn/j.png) <img src="data:image/png;base64,AA"> <img src="file:///tmp/k.png">'))
    .toEqual(['a.png', 'b c.png', 'd.png', '/tmp/k.png', 'e.png', 'f g.png'])
  expect(sanitizeCss('a { background: url("data:image/png;base64,AA") } b { background: url(x.png) }')).toBe('a { background: url("data:image/png;base64,AA") } b { background: none }')
})

test('the macOS renderer runs osascript with argv only and parses its reply', async () => {
  const seen: (readonly string[])[] = []
  const reply = (r: Partial<Awaited<ReturnType<PdfCommandRunner>>>): PdfCommandRunner => async argv => { seen.push(argv); return { code: 0, stdout: '', stderr: '', timedOut: false, ...r } }
  const request: PdfRenderRequest = { htmlPath: '/t/doc.html', pdfPath: '/t/doc.pdf', pageWidth: 612, pageHeight: 792, margin: 54, title: 'T "x"; rm -rf', pageBreakMarker: TOKEN, maxPages: 500, pageNumbers: true }
  const ok = createMacOSPdfRenderer({ runner: reply({ stdout: 'noise\n{"pages":3,"images":2,"scaled":1}\n' }) })
  expect(await ok.render(request)).toEqual({ pages: 3, images: 2, scaledImages: 1 })
  expect(seen[0]).toEqual(['/usr/bin/osascript', '-l', 'JavaScript', '-e', PDF_RENDER_JXA, '/t/doc.html', '/t/doc.pdf', '612', '792', '54', 'T "x"; rm -rf', TOKEN, '500', '1'])
  // The script reads only argv; no request value is spliced into its source.
  expect(PDF_RENDER_JXA).not.toContain('/t/doc')
  await expect(createMacOSPdfRenderer({ runner: reply({ code: 1, stderr: 'osascript: execution error: Error: the document is longer than 500 pages (-2700)\n' }) }).render(request))
    .rejects.toThrow('macOS could not render the PDF: the document is longer than 500 pages')
  await expect(createMacOSPdfRenderer({ runner: reply({ code: null, timedOut: true }), timeoutMs: 5000 }).render(request)).rejects.toThrow('longer than 5 seconds')
  await expect(createMacOSPdfRenderer({ runner: reply({ stdout: 'not json' }) }).render(request)).rejects.toThrow('unexpected reply')
  await expect(createMacOSPdfRenderer({ runner: reply({ stdout: '{"pages":-1,"images":0,"scaled":0}' }) }).render(request)).rejects.toThrow('unexpected reply')
  const missing: PdfCommandRunner = async () => { throw Object.assign(new Error('spawn failed'), { code: 'ENOENT' }) }
  await expect(createMacOSPdfRenderer({ runner: missing, osascriptPath: '/nope/osascript' }).render(request)).rejects.toThrow('/nope/osascript was not found')
  expect(osascriptError('some other failure\n')).toBe('some other failure')
})

test('result checks flag a .pdf that holds text or junk, and accept a real PDF header', () =>
  withTempWorkspace(async ({ dir, write }) => {
    await write('text.pdf', '# Report\nplain markdown saved with a .pdf name\n')
    await writeFile(join(dir, 'junk.pdf'), Uint8Array.from([0, 159, 146, 150, 0, 1]))
    await write('empty.pdf', '')
    await write('ok.pdf', FAKE_PDF)
    const codes = async (file: string) => (await runResultChecks({ workspaceRoot: dir, changedFiles: [file] })).map(f => f.code)
    expect(await codes('text.pdf')).toEqual(['pdf_is_text'])
    expect(await codes('junk.pdf')).toEqual(['pdf_invalid'])
    expect(await codes('empty.pdf')).toEqual(['pdf_invalid'])
    expect(await codes('ok.pdf')).toEqual([])
  }, 'xerxes-pdf-checks-'))

test('PdfWriter is a writing tool, and the data boundary sees what it reads and writes', () =>
  withTempWorkspace(async ({ dir, write }) => {
    await write('secret/plan.md', '# private')
    await write('secret/photo.png', 'x')
    await write('report.pdf', FAKE_PDF)
    expect(isWritingTool('PdfWriter')).toBe(true)
    const gate = new DataBoundary(parseDataBoundaryConfig({ data_boundary: 'hybrid', boundary: { private_paths: ['secret/**'] } }, {}), dir)
    const verdict = (args: JsonObject, trust: 'local' | 'cloud') => gate.toolVerdict({ function: { name: 'PdfWriter', arguments: args } }, { trust })
    expect(verdict({ path: 'new.pdf', source_path: 'secret/plan.md' }, 'cloud')?.disposition).toBe('deny')
    expect(verdict({ path: 'new.pdf', markdown: '![p](secret/photo.png)' }, 'cloud')?.disposition).toBe('deny')
    expect(verdict({ path: 'new.pdf', html: '<img src="secret/photo.png">' }, 'cloud')?.disposition).toBe('deny')
    expect(verdict({ path: 'new.pdf', markdown: '# public' }, 'cloud')).toBeUndefined()
    // Inputs are read-only: replacing an existing file is refused, a new file or the output folder is fine.
    expect(verdict({ path: 'report.pdf', markdown: '# x', overwrite: true }, 'local')?.code).toBe('DATA_BOUNDARY_READ_ONLY')
    expect(verdict({ path: 'out/report.pdf', markdown: '# x' }, 'local')).toBeUndefined()
  }, 'xerxes-pdf-boundary-'))

test('the lean prompt points local models at PdfWriter, whether it is loaded or loadable', () => {
  const base = { cwd: '/w', model: 'bonsai', date: 'd' }
  expect(buildLeanSystemPrompt({ ...base, toolNames: ['ReadFile', 'PdfWriter'] })).toContain('- For PDFs, call PdfWriter with Markdown; never install PDF libraries.')
  const loadable = buildLeanSystemPrompt({ ...base, toolNames: ['ReadFile', 'ToolSearchTool'], loadableToolNames: ['PdfWriter'] })
  expect(loadable).toContain('- For PDFs, load PdfWriter with Markdown; never install PDF libraries.')
  expect(loadable).toContain('data (JSON, CSV, text, dates, encodings, Excel, PDF): ')
  expect(buildLeanSystemPrompt({ ...base, toolNames: ['ReadFile'] })).not.toContain('PdfWriter')
})

// Opt-in end-to-end check of the real AppKit renderer: XERXES_PDF_LIVE=1 bun test xerxes/test/pdfTools.test.ts
test.skipIf(!(process.platform === 'darwin' && process.env.XERXES_PDF_LIVE === '1'))('live: macOS renders Markdown with a page break, a table and an image into a real PDF', () =>
  withTempWorkspace(async ({ dir, paths }) => {
    await writeFile(join(dir, 'chart.png'), PNG)
    const reg = new ToolRegistry()
    registerPdfTools(reg, { resolvePath: c => paths.resolve(c), resolveReadable: c => paths.resolveReadable(c), platform: 'darwin' })
    const markdown = '# Live ∈ − τ ≈ × →\n\n**Bold** and *italic*.\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n![chart](chart.png)\n\n\\pagebreak\n\n## Page two\n'
    const result = JSON.parse(await reg.execute(call({ path: 'live.pdf', markdown }), { metadata: {} })) as JsonObject
    expect(result).toMatchObject({ success: true, pages: 2, images: 1, title: 'Live ∈ − τ ≈ × →' })
    const bytes = await readFile(join(dir, 'live.pdf'))
    expect(new TextDecoder().decode(bytes.subarray(0, 5))).toBe('%PDF-')
  }, 'xerxes-pdf-live-'), 60_000)

// Read a PDF's text back with PDFKit, to prove no page lost its text.
async function pdfText(file: string): Promise<{ readonly pages: number; readonly text: string }> {
  const script = "ObjC.import('Quartz'); function run(argv) { var d = $.PDFDocument.alloc.initWithURL($.NSURL.fileURLWithPath(argv[0])); return JSON.stringify({ pages: Number(d.pageCount), text: d.string.js }) }"
  const proc = Bun.spawn(['/usr/bin/osascript', '-l', 'JavaScript', '-e', script, file], { stdin: 'ignore', stdout: 'pipe', stderr: 'pipe' })
  const [stdout, code] = await Promise.all([new Response(proc.stdout).text(), proc.exited])
  expect(code).toBe(0)
  return JSON.parse(stdout) as { pages: number; text: string }
}

test.skipIf(!(process.platform === 'darwin' && process.env.XERXES_PDF_LIVE === '1'))('live: a long document keeps every section\'s text across all its pages', () =>
  withTempWorkspace(async ({ dir, paths }) => {
    const reg = new ToolRegistry()
    registerPdfTools(reg, { resolvePath: c => paths.resolve(c), resolveReadable: c => paths.resolveReadable(c), platform: 'darwin' })
    const sections = Array.from({ length: 60 }, (_, i) => `## Section ${i + 1}\n\n**Bold lead ${i + 1}.** ${'Body text that wraps across the line and fills the page. '.repeat(4)}End of section ${i + 1}.\n`)
    const result = JSON.parse(await reg.execute(call({ path: 'long.pdf', markdown: `# Long\n\n${sections.join('\n')}` }), { metadata: {} })) as JsonObject
    const { pages, text } = await pdfText(join(dir, 'long.pdf'))
    expect(result.pages).toBe(pages)
    expect(pages).toBeGreaterThanOrEqual(4)
    for (let i = 1; i <= 60; i++) expect(text).toContain(`End of section ${i}.`)
    // Page numbers are drawn on every page.
    expect(text).toContain(`${pages} / ${pages}`)
  }, 'xerxes-pdf-live-long-'), 60_000)
