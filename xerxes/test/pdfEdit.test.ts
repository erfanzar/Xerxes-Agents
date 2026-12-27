// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { join } from 'node:path'

import { expect, test } from 'bun:test'

import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { DataBoundary, parseDataBoundaryConfig } from '../src/security/dataBoundary.js'
import { readFile } from '../src/tools/fileTools.js'
import { parsePages, registerPdfEditTools } from '../src/tools/pdfEdit.js'
import { pdfTextView, readPdfText } from '../src/tools/pdfText.js'
import type { JsonObject } from '../src/types/toolCalls.js'
import { withTempWorkspace } from './support/tempWorkspace.js'

const pdf = (objects: readonly string[], root = 1): string => {
  let body = '%PDF-1.4\n'
  const offsets = objects.map((object, i) => { const at = body.length; body += `${i + 1} 0 obj\n${object}\nendobj\n`; return at }), start = body.length
  return `${body}xref\n0 ${objects.length + 1}\n0000000000 65535 f \n${offsets.map(o => `${String(o).padStart(10, '0')} 00000 n \n`).join('')}trailer << /Size ${objects.length + 1} /Root ${root} 0 R >>\nstartxref\n${start}\n%%EOF\n`
}
const FONT = '<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>', stream = (text: string): string => { const s = `BT /F1 18 Tf 72 700 Td (${text}) Tj ET`; return `<< /Length ${s.length} >>\nstream\n${s}\nendstream` }
/** A PDF with one line of text on each page. */
const pages = (...texts: string[]): string => pdf(['<< /Type /Catalog /Pages 2 0 R >>', `<< /Type /Pages /Kids [${texts.map((_, i) => `${4 + i * 2} 0 R`).join(' ')}] /Count ${texts.length} >>`, FONT,
  ...texts.flatMap((text, i) => [`<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents ${5 + i * 2} 0 R /Resources << /Font << /F1 3 0 R >> >> >>`, stream(text)])])
const box = (name: string, y: number): string => `<< /Type /Annot /Subtype /Widget /FT /Btn /T (${name}) /V /Off /AS /Off /Rect [72 ${y} 90 ${y + 18}] /P 4 0 R /AP << /N << /Yes 8 0 R /Off 8 0 R >> >> >>`
const form = (): string => pdf(['<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [6 0 R 7 0 R] /DR << /Font << /Helv 3 0 R >> >> /DA (/Helv 12 Tf 0 g) >> >>', '<< /Type /Pages /Kids [4 0 R] /Count 1 >>', FONT,
  '<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 5 0 R /Resources << /Font << /F1 3 0 R >> >> /Annots [6 0 R 7 0 R] >>', stream('Expense form'),
  '<< /Type /Annot /Subtype /Widget /FT /Tx /T (Full name) /V () /DA (/Helv 12 Tf 0 g) /Rect [72 600 300 620] /P 4 0 R >>', box('Approved', 560), '<< /Type /XObject /Subtype /Form /BBox [0 0 18 18] /Length 0 >>\nstream\n\nendstream'])

const withPdfs = (body: (run: (inputs: JsonObject) => Promise<JsonObject>, read: (path: string) => Promise<string>, write: (path: string, content: string) => Promise<string>) => Promise<void>): Promise<void> => withTempWorkspace(async ({ paths, write }) => {
  const registry = new ToolRegistry()
  registerPdfEditTools(registry, { resolvePath: p => paths.resolve(p), platform: process.platform })
  await body(async inputs => { const out = await registry.execute({ id: '1', type: 'function', function: { name: 'PdfEditor', arguments: inputs } }, { metadata: {} }); return (typeof out === 'string' ? JSON.parse(out) : out) as JsonObject }, path => readFile({ file_path: path, limit: -1 }, paths), write)
}, 'xrx-pdf-edit-')
const onMac = process.platform === 'darwin' ? test : test.skip

test('page lists are read as people write them', () => {
  expect(parsePages('1-3, 7,9-', 'pages')).toEqual([[1, 3], [7, 7], [9, 0]])
  for (const bad of ['0', 'a', '1-0', '1--3']) expect(() => parsePages(bad, 'pages')).toThrow('page numbers')
})

onMac('joins, splits, reorders and turns pages', () => withPdfs(async (run, read, write) => {
  await write('a.pdf', pages('Alpha one', 'Alpha two', 'Alpha three')); await write('b.pdf', pages('Beta one'))
  expect(await run({ output_path: 'out/all.pdf', sources: [{ path: 'a.pdf' }, { path: 'b.pdf' }] })).toMatchObject({ success: true, pages: 4 })
  expect((await run({ output_path: 'some.pdf', sources: [{ path: 'a.pdf', pages: '3, 1', rotate: 90 }] })).pages).toBe(2)
  const text = await read('some.pdf')
  expect(text.indexOf('Alpha three')).toBeLessThan(text.indexOf('Alpha one')); expect(text).not.toContain('Alpha two')
  await expect(run({ output_path: 'x.pdf', sources: [{ path: 'b.pdf', pages: '2' }] })).rejects.toThrow('b.pdf has 1 page, so page 2 is not there')
  await expect(run({ output_path: 'some.pdf', sources: [{ path: 'a.pdf' }] })).rejects.toThrow('overwrite')
}), 60_000)

onMac('reads a form, fills it and locks it', () => withPdfs(async (run, read, write) => {
  await write('form.pdf', form())
  expect(await read('form.pdf')).toMatch(/Full name: \(empty\)\nApproved: \(empty\) \[Yes\]/u)
  const done = await run({ output_path: 'filled.pdf', sources: [{ path: 'form.pdf' }], fields: { 'Full name': 'Zoë Ångström', Approved: true } })
  expect(done.fields).toEqual({ 'Full name': 'Zoë Ångström', Approved: 'Yes' }); expect(await read('filled.pdf')).toContain('Full name: Zoë Ångström')
  await expect(run({ output_path: 'x.pdf', sources: [{ path: 'form.pdf' }], fields: { Surname: 'x' } })).rejects.toThrow('the fields are Full name, Approved')
  await run({ output_path: 'locked.pdf', sources: [{ path: 'filled.pdf' }], lock_form: true })
  expect(await read('locked.pdf')).not.toContain('Form fields')
}), 60_000)

onMac('sets a password, asks for it, and takes it off', () => withPdfs(async (run, read, write) => {
  await write('a.pdf', pages('Payroll'))
  expect(await run({ output_path: 'shut.pdf', sources: [{ path: 'a.pdf' }], set_password: 'test-only' })).toMatchObject({ protected: true, pages: 1 })
  await expect(read('shut.pdf')).rejects.toThrow('password')
  await expect(run({ output_path: 'x.pdf', sources: [{ path: 'shut.pdf' }] })).rejects.toThrow('shut.pdf needs a password to open')
  await expect(run({ output_path: 'x.pdf', sources: [{ path: 'shut.pdf', password: 'wrong' }] })).rejects.toThrow('does not open with that password')
  await run({ output_path: 'open.pdf', sources: [{ path: 'shut.pdf', password: 'test-only', pages: 'all' }] })
  expect(await read('open.pdf')).toContain('Payroll')
}), 60_000)

test('other systems are told plainly, and private PDFs stay private', async () => {
  const registry = new ToolRegistry()
  registerPdfEditTools(registry, { resolvePath: async p => p, platform: 'linux' })
  await expect(registry.execute({ id: '1', type: 'function', function: { name: 'PdfEditor', arguments: { output_path: 'a.pdf', sources: [{ path: 'b.pdf' }] } } }, { metadata: {} })).rejects.toThrow('works only on macOS')
  await withTempWorkspace(async ({ dir, write }) => {
    await write(join('private', 'pay.pdf'), 'x')
    const boundary = new DataBoundary(parseDataBoundaryConfig({ data_boundary: 'hybrid', boundary: { private_paths: ['private/**'] } }, {}), dir)
    const verdict = (sources: JsonObject['sources']) => boundary.toolVerdict({ function: { name: 'PdfEditor', arguments: { output_path: 'a.pdf', sources: sources! } } }, { trust: 'cloud' })?.disposition
    expect(verdict([{ path: 'open.pdf' }, { path: 'private/pay.pdf' }])).toBe('deny'); expect(verdict([{ path: 'open.pdf' }])).toBeUndefined()
  })
})

test('a form is announced with its fields', async () => {
  const reply = JSON.stringify({ count: 1, pages: ['Form'], fields: [{ name: 'Size', value: '', options: ['S', 'M'] }] })
  const view = pdfTextView(await readPdfText('/a.pdf', { platform: 'darwin', runner: async () => ({ code: 0, stdout: reply, stderr: '', timedOut: false }) }))
  expect(view.text).toEndWith('--- Form fields ---\nSize: (empty) [S | M]'); expect(view.note).toContain('PdfEditor fills its fields')
})
