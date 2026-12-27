// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { readFile, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { describe, expect, test } from 'bun:test'

import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { runResultChecks } from '../src/runtime/resultChecks.js'
import { DataBoundary, parseDataBoundaryConfig } from '../src/security/dataBoundary.js'
import { isWritingTool } from '../src/streaming/permissions.js'
import { calculate, type CellValue } from '../src/tools/office/formula.js'
import { OoxmlPackage } from '../src/tools/office/package.js'
import { makeRoom, shiftFormula } from '../src/tools/office/xlsx.js'
import { registerOfficeTools } from '../src/tools/officeTools.js'
import { registerXlsxTools } from '../src/tools/xlsxTools.js'
import type { JsonObject } from '../src/types/toolCalls.js'
import { withTempWorkspace } from './support/tempWorkspace.js'

const PNG = Uint8Array.from(atob('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=='), c => c.charCodeAt(0))

interface Office {
  readonly dir: string
  readonly run: (name: string, inputs: JsonObject) => Promise<JsonObject>
  readonly open: (path: string) => Promise<OoxmlPackage>
}
const withOffice = (body: (office: Office) => Promise<void>): Promise<void> => withTempWorkspace(async ({ dir, paths }) => {
  const registry = new ToolRegistry(), resolvePath = (p: string): Promise<string> => paths.resolve(p)
  registerOfficeTools(registry, { resolvePath, now: () => new Date('2027-01-04T09:00:00Z') }); registerXlsxTools(registry, { resolvePath })
  await body({
    dir, open: async path => OoxmlPackage.open(new Uint8Array(await readFile(join(dir, path)))),
    run: async (name, inputs) => { const out = await registry.execute({ id: crypto.randomUUID(), type: 'function', function: { name, arguments: inputs } }, { metadata: {} }); return (typeof out === 'string' ? JSON.parse(out) : out) as JsonObject },
  })
}, 'xrx-office-')
const words = (xml: string): string => xml.replace(/<w:del\b[\s\S]*?<\/w:del>/gu, '').replace(/<\/w:p>/gu, '\n').replace(/<[^>]+>/gu, '')

const CONTRACT = `# Mutual NDA

This Agreement is between **Northwind Traders** and Contoso Ltd.

## 1. Term

The duties last for five (5) years from the **date of disclosure**, and survive termination.

This sentence goes away.

| Item | Due |
| --- | ---: |
| Sign | 15 |

1. First
2. Second
`

describe('DocxWriter', () => {
  test('makes real headings, lists, tables, pictures and page numbers from Markdown', () => withOffice(async ({ dir, run, open }) => {
    await writeFile(join(dir, 'logo.png'), PNG)
    const out = await run('DocxWriter', { path: 'nda.docx', markdown: `${CONTRACT}\n![Logo](logo.png)\n\n![Gone](missing.png)`, header: 'Draft', footer: 'Private & confidential', font: 'Georgia' })
    expect(out).toMatchObject({ success: true, title: 'Mutual NDA', images: 1 })
    expect(String((out.warnings as string[])[0])).toContain('missing.png')
    const pkg = await open('nda.docx'), xml = pkg.text('word/document.xml')!
    // The document's own title is used once, as the title.
    expect(xml.match(/Mutual NDA/gu)).toHaveLength(1)
    for (const part of ['w:val="Title"', 'w:val="Heading2"', '<w:numPr>', '<w:tbl>', '<w:tblHeader/>', '<pic:pic', '<w:b/>']) expect(xml).toContain(part)
    expect(pkg.text('word/styles.xml')).toContain('Georgia')
    const beside = pkg.names().filter(n => /word\/(?:header|footer)\d*\.xml$/u.test(n)).map(n => pkg.text(n)).join('')
    expect(beside).toContain('Draft'); expect(beside).toContain('Private &amp; confidential'); expect(beside).toContain('NUMPAGES')
  }))
  test('refuses an existing file, a wrong ending and more than one source', () => withOffice(async ({ run }) => {
    await run('DocxWriter', { path: 'a.docx', markdown: 'Hello' })
    await expect(run('DocxWriter', { path: 'a.docx', markdown: 'Hello' })).rejects.toThrow('overwrite')
    await expect(run('DocxWriter', { path: 'a.doc', markdown: 'Hello' })).rejects.toThrow('.docx')
    await expect(run('DocxWriter', { path: 'b.docx', markdown: 'x', html: '<p>x</p>' })).rejects.toThrow()
    await expect(run('DocxWriter', { path: '../b.docx', markdown: 'x' })).rejects.toThrow()
  }))
})

describe('OfficeEditor on Word files', () => {
  test('a tracked change marks only the words that differ, keeps the look, and carries its note', () => withOffice(async ({ run, open }) => {
    await run('DocxWriter', { path: 'nda.docx', markdown: CONTRACT })
    await run('OfficeEditor', { path: 'nda.docx', output_path: 'redline.docx', track_changes: true, author: 'Tara Quill', edits: [
      { action: 'replace', find: 'last for five (5) years from the date of disclosure', replace: 'last for two (2) years from the date of disclosure', comment: 'Our standard is two.' },
      { action: 'comment', find: 'Contoso Ltd', comment: 'Full legal name?' }, { action: 'insert_after', find: 'survive termination.', text: 'Either side may ask for its papers back.' },
      { action: 'replace', find: 'This sentence goes away.', replace: '' },
    ] })
    const pkg = await open('redline.docx'), xml = pkg.text('word/document.xml')!, gone = [...xml.matchAll(/<w:delText[^>]*>([^<]*)</gu)].map(m => m[1])
    expect(gone).toEqual(['five (5)', 'This sentence goes away.'])
    expect(xml.match(/<w:ins [^>]*w:author="Tara Quill"/gu)!.length).toBeGreaterThanOrEqual(2)
    expect(words(xml)).toContain('last for two (2) years from the date of disclosure, and survive termination.\nEither side may ask for its papers back.')
    // The bold words around the change stay bold.
    expect(xml).toMatch(/<w:b\/>[\s\S]{0,200}date of disclosure/u)
    const notes = pkg.text('word/comments.xml')!
    expect(notes).toContain('Our standard is two.'); expect(notes).toContain('w:initials="TQ"'); expect(notes.match(/<w:comment /gu)).toHaveLength(2)
  }))
  test('a plain change rewrites the words, and deleting a whole paragraph leaves no gap', () => withOffice(async ({ run, open }) => {
    await run('DocxWriter', { path: 'nda.docx', markdown: CONTRACT, footer: 'Private' })
    await run('OfficeEditor', { path: 'nda.docx', output_path: 'nda.docx', overwrite: true, edits: [{ action: 'replace', find: 'years from the date', replace: 'months from the date' }, { action: 'replace', find: 'This sentence goes away.', replace: '' }, { action: 'replace', find: 'Private', replace: 'Secret' }] })
    const pkg = await open('nda.docx'), xml = pkg.text('word/document.xml')!
    expect(words(xml)).toContain('five (5) months from the date of disclosure'); expect(xml).not.toContain('goes away'); expect(xml).not.toContain('<w:ins ')
    expect(pkg.names().filter(n => n.includes('footer')).map(n => pkg.text(n)).join('')).toContain('Secret')
  }))
  test('straight quotes find curly ones, and words that are missing or repeated are refused with help', () => withOffice(async ({ dir, run, open }) => {
    await run('DocxWriter', { path: 'q.docx', markdown: 'The “Buyer” pays the Seller’s costs.\n\nThe Buyer signs. The Buyer pays.' })
    await run('OfficeEditor', { path: 'q.docx', output_path: 'r.docx', edits: [{ action: 'replace', find: 'The "Buyer" pays the Seller\'s costs', replace: 'Each side pays its own costs' }] })
    expect(words((await open('r.docx')).text('word/document.xml')!)).toContain('Each side pays its own costs.')
    const edit = (find: string, more: JsonObject = {}): Promise<JsonObject> => run('OfficeEditor', { path: 'q.docx', output_path: 'no.docx', edits: [{ action: 'replace', find, replace: 'x', ...more }] })
    await expect(edit('The Buyer')).rejects.toThrow('is in 2 places')
    await expect(edit('The Buyer signs the deed')).rejects.toThrow('the closest text is: The Buyer signs. The Buyer pays.')
    await expect(edit('zebra crossing')).rejects.toThrow('was not found')
    expect(await Bun.file(join(dir, 'no.docx')).exists()).toBe(false)
    expect((await edit('The Buyer', { all: true })).edits).toEqual([{ action: 'replace', changed: 2 }])
  }))
  test('refuses other files, unknown actions and actions of another file kind', () => withOffice(async ({ dir, run }) => {
    await run('DocxWriter', { path: 'a.docx', markdown: 'Hello' }); await writeFile(join(dir, 'fake.docx'), 'just text')
    const go = (path: string, output_path: string, edit: JsonObject, more: JsonObject = {}): Promise<JsonObject> => run('OfficeEditor', { path, output_path, edits: [edit], ...more })
    await expect(go('a.txt', 'b.txt', { action: 'replace', find: 'a', replace: 'b' })).rejects.toThrow('.docx, .pptx or .xlsx')
    await expect(go('fake.docx', 'b.docx', { action: 'replace', find: 'a', replace: 'b' })).rejects.toThrow('cannot be opened')
    await expect(go('a.docx', 'b.docx', { action: 'delete_slides', slides: [1] })).rejects.toThrow('does not work on a .docx file')
    await expect(go('a.docx', 'b.docx', { action: 'explode' })).rejects.toThrow('must be one of')
    await expect(go('a.docx', 'a.docx', { action: 'replace', find: 'Hello', replace: 'Hi' })).rejects.toThrow('overwrite')
  }))
})

describe('SlidesWriter and OfficeEditor on decks', () => {
  const slides: JsonObject[] = [
    { title: 'Quarterly review', subtitle: 'January 2027' },
    { title: 'Renewals drove the growth', bullets: ['Renewals rose **38%**', '  mostly in the East'], chart: { type: 'column', categories: ['Q1', 'Q2'], series: [{ name: 'Sales', values: [3, 4.5] }], format: 'currency' }, notes: 'Pause here.' },
    { title: 'Two options', columns: [{ heading: 'Build', bullets: ['Slow'] }, { heading: 'Buy', table: { columns: ['Item', 'Cost'], rows: [['Licence', 12000]] } }] },
    { title: 'The numbers', stats: [{ value: '38%', label: 'Growth' }, { value: '12', label: 'New clients' }] },
  ]
  test('makes editable text, charts with their data, tables and notes', () => withOffice(async ({ run, open }) => {
    expect(await run('SlidesWriter', { path: 'deck.pptx', slides, footer: 'Northwind' })).toMatchObject({ success: true, slides: 4 })
    const pkg = await open('deck.pptx'), names = pkg.names()
    expect(names.filter(n => /^ppt\/slides\/slide\d+\.xml$/u.test(n))).toHaveLength(4)
    expect(names.some(n => /^ppt\/charts\/[^/]+\.xml$/u.test(n))).toBe(true); expect(names.some(n => /^ppt\/embeddings\/.*\.xlsx$/u.test(n))).toBe(true)
    expect(pkg.text('ppt/slides/slide3.xml')).toContain('<a:tbl>'); expect(pkg.text('ppt/slides/slide3.xml')).toContain('12,000')
    expect(names.filter(n => n.includes('notesSlides/')).map(n => pkg.text(n)).join('')).toContain('Pause here.')
  }))
  test('warns when a slide holds more than fits, and says which', () => withOffice(async ({ run }) => {
    const out = await run('SlidesWriter', { path: 'long.pptx', slides: [slides[0]!, { title: 'Too much', bullets: Array.from({ length: 40 }, (_, i) => `Point ${i} with a good many words that need a whole line and then a little more of the next one`) }] })
    expect(String((out.warnings as string[])[0])).toStartWith('Slide 2')
  }))
  test('refuses uneven chart data and a title slide with content', () => withOffice(async ({ run }) => {
    await expect(run('SlidesWriter', { path: 'x.pptx', slides: [{ title: 'A', chart: { type: 'pie', categories: ['a', 'b'], series: [{ name: 's', values: [1] }] } }] })).rejects.toThrow('has 1 values for 2 categories')
    await expect(run('SlidesWriter', { path: 'x.pptx', slides: [{ title: 'A', layout: 'title', bullets: ['b'] }] })).rejects.toThrow('use "content"')
    await expect(run('SlidesWriter', { path: 'x.pptx', slides: [] })).rejects.toThrow('slides')
  }))
  test('adds slides to a deck, reuses its look, removes, reorders and rewords', () => withOffice(async ({ run, open }) => {
    await run('SlidesWriter', { path: 'deck.pptx', slides })
    const titles = async (path: string): Promise<string[]> => {
      const pkg = await open(path), rels = new Map(pkg.relationsOf('ppt/presentation.xml').map(r => [r.id, r.target]))
      return [...pkg.text('ppt/presentation.xml')!.matchAll(/<p:sldId\b[^>]*r:id="([^"]+)"/gu)].map(m => /<a:t>([^<]*)</u.exec(pkg.text(rels.get(m[1]!)!)!)![1]!)
    }
    await run('SlidesWriter', { path: 'more.pptx', append_to: 'deck.pptx', slides: [{ title: 'Next steps', bullets: ['Sign'] }] })
    expect(await titles('more.pptx')).toEqual(['Quarterly review', 'Renewals drove the growth', 'Two options', 'The numbers', 'Next steps'])
    await run('SlidesWriter', { path: 'new.pptx', template_path: 'deck.pptx', slides: [{ title: 'Fresh start' }] })
    expect(await titles('new.pptx')).toEqual(['Fresh start'])
    await run('OfficeEditor', { path: 'more.pptx', output_path: 'more.pptx', overwrite: true, edits: [{ action: 'delete_slides', slides: [3] }, { action: 'order_slides', slides: [1, 4] }, { action: 'replace', find: 'Next steps', replace: 'What we need' }] })
    expect(await titles('more.pptx')).toEqual(['Quarterly review', 'What we need', 'Renewals drove the growth', 'The numbers'])
    expect((await open('more.pptx')).names()).not.toContain('ppt/slides/slide3.xml')
    await expect(run('OfficeEditor', { path: 'deck.pptx', output_path: 'e.pptx', edits: [{ action: 'delete_slides', slides: [1, 2, 3, 4] }] })).rejects.toThrow('would leave no slides')
    await expect(run('OfficeEditor', { path: 'deck.pptx', output_path: 'e.pptx', edits: [{ action: 'delete_slides', slides: [9] }] })).rejects.toThrow('from 1 to 4')
  }))
})

describe('spreadsheets', () => {
  const invoice: JsonObject = { path: 'inv.xlsx', sheets: [
    { name: 'Invoice', formats: { 'A:A': 'date', 'E:E': 'currency_cents' }, totals: ['A5:E5'], rows: [['Date', 'Item', 'Qty', 'Price', 'Amount'], ['2027-01-05', 'Design', 2, 500, '=C2*D2'], ['2027-01-09', 'Build', 10, 120, '=C3*D3'], ['2027-01-12', 'Support', 1, 300, '=C4*D4'], [null, 'Subtotal', null, null, '=SUM(E2:E4)'], [null, 'Tax', null, null, '=E5*10%'], [null, 'Total', null, null, '=E5+E6']] },
    { name: 'Summary', rows: [['Due', '=Invoice!E7'], ['Lines', '=COUNTA(Invoice!B2:B4)']] },
  ] }
  test('formulas are stored with their results, and dates read back as dates', () => withOffice(async ({ run }) => {
    expect(await run('XlsxWriter', invoice)).toMatchObject({ success: true, formulas: 8 })
    const read = await run('XlsxReader', { path: 'inv.xlsx' })
    expect((read.rows as JsonObject[][])[1]).toEqual(['2027-01-05', 'Design', 2, 500, 1000] as never)
    expect((read.rows as unknown[][])[6]).toEqual([null, 'Total', null, null, 2750])
    expect((await run('XlsxReader', { path: 'inv.xlsx', sheet: 'Summary', formulas: true })).rows).toEqual([['Due', '=Invoice!E7'], ['Lines', '=COUNTA(Invoice!B2:B4)']])
  }))
  test('new rows go above the totals, formulas are copied down, and every sheet follows', () => withOffice(async ({ run }) => {
    await run('XlsxWriter', invoice)
    await run('OfficeEditor', { path: 'inv.xlsx', output_path: 'inv.xlsx', overwrite: true, edits: [{ action: 'append_rows', rows: [['2027-01-20', 'Travel', 3, 40], ['2027-01-22', 'Print', 5, 10, null]] }] })
    const formulas = (await run('XlsxReader', { path: 'inv.xlsx', formulas: true })).rows as unknown[][]
    expect(formulas.slice(4)).toEqual([['2027-01-20', 'Travel', 3, 40, '=C5*D5'], ['2027-01-22', 'Print', 5, 10, '=C6*D6'], [null, 'Subtotal', null, null, '=SUM(E2:E6)'], [null, 'Tax', null, null, '=E7*10%'], [null, 'Total', null, null, '=E7+E8']])
    expect((await run('XlsxReader', { path: 'inv.xlsx', sheet: 'Summary' })).rows).toEqual([['Due', 2937], ['Lines', 5]])
  }))
  test('a changed cell updates what depends on it, and only new errors are reported', () => withOffice(async ({ run }) => {
    await run('XlsxWriter', { path: 'm.xlsx', sheets: [{ name: 'S', rows: [['Rate', 0.5], ['Sales', 200], ['Result', '=B1*B2'], ['Old error', '=1/0']] }] })
    const out = await run('OfficeEditor', { path: 'm.xlsx', output_path: 'n.xlsx', edits: [{ action: 'set_cells', cells: { B1: 0.25, B5: '=B3/B6' } }] })
    expect(out.formula_problems).toEqual([{ cell: 'S!B5', formula: '=B3/B6', problem: '#DIV/0!' }])
    expect(((await run('XlsxReader', { path: 'n.xlsx' })).rows as unknown[][])[2]).toEqual(['Result', 50])
    await expect(run('OfficeEditor', { path: 'm.xlsx', output_path: 'o.xlsx', edits: [{ action: 'set_cells', sheet: 'Nope', cells: { B1: 1 } }] })).rejects.toThrow('the sheets are S')
  }))
  test('formulas that reach other computers or programs never go into a file', () => withOffice(async ({ run }) => {
    const out = await run('XlsxWriter', { path: 'm.xlsx', sheets: [{ name: 'S', rows: [['=WEBSERVICE("https://example.com")', "=cmd|'/c calc'!A1", 5]] }] })
    expect(out.formula_problem_count).toBe(2); expect(out.formulas ?? 0).toBe(0)
    for (const value of ['=WEBSERVICE("https://example.com")', "=cmd|'/c calc'!A1"]) await expect(run('OfficeEditor', { path: 'm.xlsx', output_path: 'n.xlsx', edits: [{ action: 'set_cells', cells: { A1: value } }] })).rejects.toThrow('holds a formula that')
  }))
  test('known answers', () => {
    const at = (formula: string, rows: CellValue[][] = [[1, 2, 3], ['a', 'b', 'a'], [10, 20, 30]]): CellValue | string => {
      const x = calculate([{ name: 'S', rows: 9, columns: 9, cell: (r, c) => r === 8 && c === 8 ? formula : rows[r]?.[c] ?? null }], new Date('2027-01-04T00:00:00Z'))('S', 8, 8)
      return x.error ?? (typeof x.value === 'number' ? Number(x.value.toFixed(4)) : x.value ?? null)
    }
    const answers: [string, CellValue][] = [
      ['=SUM(A1:C1)*2^3', 48], ['=SUMIF(A2:C2,"a",A3:C3)', 40], ['=SUMPRODUCT(A1:C1,A3:C3)', 140], ['=AVERAGE(A3:C3)', 20], ['=IF(A1>1,"big","small")', 'small'],
      ['=NPV(0.1,100,100)', 173.5537], ['=PMT(0.06/12,360,-100000)', 599.5505], ['=IPMT(0.1/12,1,36,8000)', -66.6667], ['=IPMT(0.1,3,3,8000)', -292.4471], ['=PPMT(0.1/12,1,24,2000)', -75.6232], ['=PPMT(0.06/12,12,12,-10000)+IPMT(0.06/12,12,12,-10000)-PMT(0.06/12,12,-10000)', 0], ['=IPMT(0.1,4,3,8000)', '#NUM!'], ['=IRR(D1:F1)', '#NUM!'], ['=VLOOKUP(2,A1:C3,1,FALSE)', '#N/A'], ['=INDEX(A3:C3,MATCH(3,A1:C1,0))', 30],
      ['=IFERROR(1/0,"none")', 'none'], ['=YEAR(TODAY())', 2027], ['="Q"&A1', 'Q1'], ['=ROUND(2.345,2)', 2.35], ['=-2^2', 4], ['=XLOOKUP("b",A2:C2,A3:C3)', 20], ['=NOPE(1)', null],
    ]
    expect(answers.map(([f]) => [f, at(f)])).toEqual(answers)
  })
  test('copied and moved formulas point at the right cells', () => {
    expect(shiftFormula('=$A1+B$2&"A1"+LOG10(C3)', 2, 1)).toBe('=$A3+C$2&"A1"+LOG10(D5)')
    const move = { sheet: 'My Data', last: 4, added: 2 }
    expect(makeRoom("=SUM('My Data'!B2:B4)+'My Data'!B5+Other!B9", move, false, 0)).toBe("=SUM('My Data'!B2:B6)+'My Data'!B7+Other!B9")
    // A running total on the last row, or a sum across it, stays as it was.
    expect(makeRoom('=SUM(D$2:D4)+SUM(A4:C4)', move, true, 4)).toBe('=SUM(D$2:D4)+SUM(A4:C4)')
  })
})

test('the new tools count as writers, and private pictures and templates stay private', async () => {
  for (const name of ['DocxWriter', 'SlidesWriter', 'OfficeEditor']) expect(isWritingTool(name)).toBe(true)
  await withTempWorkspace(async ({ dir, write }) => {
    await write('private/logo.png', 'x'); await write('private/deck.pptx', 'x')
    await write('logo.png', 'x')
    const boundary = new DataBoundary(parseDataBoundaryConfig({ data_boundary: 'hybrid', boundary: { private_paths: ['private/**'] } }, {}), dir)
    const verdict = (name: string, inputs: JsonObject): string | undefined => boundary.toolVerdict({ function: { name, arguments: inputs } }, { trust: 'cloud' })?.disposition
    expect(verdict('SlidesWriter', { path: 'a.pptx', slides: [{ title: 'A', columns: [{ image: 'private/logo.png' }] }] })).toBe('deny')
    expect(verdict('SlidesWriter', { path: 'a.pptx', slides: [{ title: 'A' }], template_path: 'private/deck.pptx' })).toBe('deny')
    expect(verdict('DocxWriter', { path: 'a.docx', markdown: '![x](private/logo.png)' })).toBe('deny')
    expect(verdict('OfficeEditor', { path: 'private/deck.pptx', output_path: 'b.pptx', edits: [] })).toBe('deny')
    expect(verdict('SlidesWriter', { path: 'a.pptx', slides: [{ title: 'A', image: 'logo.png' }] })).toBeUndefined()
  })
})

test('text saved under a Word or PowerPoint name is caught', () => withTempWorkspace(async ({ dir, write }) => {
  await write('report.docx', '# Report\n\nHello'); await write('deck.pptx', ''); await write('odd.docx', 'PK\u0003\u0004\u0000\u0000')
  const found = await runResultChecks({ workspaceRoot: dir, changedFiles: ['report.docx', 'deck.pptx', 'odd.docx'] })
  expect(found.map(f => [f.path, f.code])).toEqual([['report.docx', 'office_is_text'], ['deck.pptx', 'office_invalid'], ['odd.docx', 'office_invalid']])
  expect(found[0]!.message).toContain('DocxWriter')
}))
