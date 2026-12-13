// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { join } from 'node:path'

import { expect, test } from 'bun:test'

import { ValidationError } from '../src/core/errors.js'
import { createOfficeZip } from '../src/skills/powerpoint/zip.js'
import { readFile } from '../src/tools/fileTools.js'
import { withTempWorkspace } from './support/tempWorkspace.js'

const enc = (s: string) => new TextEncoder().encode(s)
const docx = (bodyXml: string) => createOfficeZip([
  { name: '[Content_Types].xml', data: enc('<Types/>') },
  { name: 'word/document.xml', data: enc(`<w:document><w:body>${bodyXml}</w:body></w:document>`) },
])

test('ReadFile returns the paragraphs and table cells of a .docx, without field codes or deleted text', () =>
  withTempWorkspace(async ({ dir, paths }) => {
    await Bun.write(join(dir, 'memo.docx'), docx(
      '<w:p><w:r><w:t>Quarterly &amp; annual</w:t></w:r><w:r><w:tab/><w:t xml:space="preserve"> review</w:t></w:r></w:p>'
      + '<w:p><w:r><w:instrText>PAGE \\* MERGEFORMAT</w:instrText></w:r><w:r><w:delText>removed</w:delText></w:r><w:r><w:t>Kept</w:t></w:r></w:p>'
      + '<w:tbl><w:tr><w:tc><w:p><w:r><w:t>Region</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Revenue</w:t></w:r></w:p></w:tc></w:tr></w:tbl>',
    ))
    const text = await readFile({ file_path: 'memo.docx' }, paths)
    for (const s of ['[ReadFile] Text extracted from a .docx document', 'Quarterly & annual\t review', 'Kept', 'Region', 'Revenue']) expect(text).toContain(s)
    expect(text).not.toContain('MERGEFORMAT')
    expect(text).not.toContain('removed')
  }, 'xerxes-office-text-'))

test('ReadFile returns .pptx slide text in slide order', () =>
  withTempWorkspace(async ({ dir, paths }) => {
    const slide = (t: string) => enc(`<p:sld><p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>${t}</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>`)
    await Bun.write(join(dir, 'deck.pptx'), createOfficeZip([
      { name: 'ppt/slides/slide10.xml', data: slide('Ten') },
      { name: 'ppt/slides/slide2.xml', data: slide('Two') },
      { name: 'ppt/slides/slide1.xml', data: slide('One') },
    ]))
    const text = await readFile({ file_path: 'deck.pptx', limit: -1 }, paths)
    expect(text.indexOf('--- Slide 1 ---\nOne')).toBeGreaterThan(-1)
    expect(text.indexOf('Slide 1')).toBeLessThan(text.indexOf('Slide 2'))
    expect(text.indexOf('Slide 2')).toBeLessThan(text.indexOf('Slide 10'))
  }, 'xerxes-office-text-'))

test('ReadFile refuses binary files with a hint instead of returning noise', () =>
  withTempWorkspace(async ({ dir, paths }) => {
    await Bun.write(join(dir, 'report.pdf'), new Uint8Array([0x25, 0x50, 0x44, 0x46, 0x00, 0x01, 0x02]))
    await Bun.write(join(dir, 'book.xlsx'), new Uint8Array([0x50, 0x4b, 0x03, 0x04, 0x00, 0x00]))
    await expect(readFile({ file_path: 'report.pdf' }, paths)).rejects.toThrow(/is a PDF/)
    await expect(readFile({ file_path: 'book.xlsx' }, paths)).rejects.toThrow(/XlsxReader/)
    await expect(readFile({ file_path: 'book.xlsx' }, paths)).rejects.toBeInstanceOf(ValidationError)
    await Bun.write(join(dir, 'broken.docx'), enc('not a zip'))
    await expect(readFile({ file_path: 'broken.docx' }, paths)).rejects.toThrow(/is not a readable \.docx document/)
    await Bun.write(join(dir, 'notes.txt'), 'naïve café\nline two\n')
    expect(await readFile({ file_path: 'notes.txt' }, paths)).toBe('naïve café\nline two\n')
  }, 'xerxes-office-text-'))
