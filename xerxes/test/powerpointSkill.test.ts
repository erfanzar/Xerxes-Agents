// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { readFile, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { runBundledSkillCli } from '../src/skills/cli.js'
import {
  BunOfficePackageDirectory, cleanUnusedFiles, createOfficeZip, createSlideFromLayout, duplicateSlide,
  getTrackedChangeAuthorsXml, inferTrackedChangeAuthor, mergeDocumentRuns, mergeDocumentRunsXml,
  packOfficeDirectory, packOfficePackage, readOfficeZip, runPowerPointCli,
  simplifyDocumentRedlines, simplifyDocumentRedlinesXml, type OfficePackagePort,
} from '../src/skills/powerpoint/index.js'
import { normalizeOfficePartName } from '../src/skills/powerpoint/package.js'
import { withTempDir } from './support/tempWorkspace.js'

const enc = (s: string) => new TextEncoder().encode(s)
const dec = (b: Uint8Array) => new TextDecoder().decode(b)
const rels = (...items: readonly string[]) => `<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">${items.join('')}</Relationships>`

class MemoryOfficePackage implements OfficePackagePort {
  private readonly parts = new Map<string, Uint8Array>()
  constructor(entries: Readonly<Record<string, string | Uint8Array>>) {
    for (const [k, v] of Object.entries(entries)) this.parts.set(normalizeOfficePartName(k), typeof v === 'string' ? enc(v) : new Uint8Array(v))
  }
  async deletePart(n: string) { this.parts.delete(normalizeOfficePartName(n)) }
  async hasPart(n: string) { return this.parts.has(normalizeOfficePartName(n)) }
  async listParts() { return [...this.parts.keys()].sort() }
  async readBytes(n: string) { const v = this.parts.get(normalizeOfficePartName(n)); if (!v) throw new Error(`Missing test package part: ${n}`); return new Uint8Array(v) }
  async readText(n: string) { return dec(await this.readBytes(n)) }
  async writeBytes(n: string, c: Uint8Array) { this.parts.set(normalizeOfficePartName(n), new Uint8Array(c)) }
  async writeText(n: string, c: string) { await this.writeBytes(n, enc(c)) }
  text(n: string) { const v = this.parts.get(normalizeOfficePartName(n)); if (!v) throw new Error(`Missing test package part: ${n}`); return dec(v) }
}

const deckFixture = (overrides: Readonly<Record<string, string | Uint8Array>> = {}) => new MemoryOfficePackage({
  '[Content_Types].xml': '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Override PartName="/ppt/slides/slide1.xml" ContentType="slide"/></Types>',
  '_rels/.rels': rels('<Relationship Id="rId1" Type="officeDocument" Target="ppt/presentation.xml"/>'),
  'ppt/_rels/presentation.xml.rels': rels('<Relationship Id="rId1" Type="slide" Target="slides/slide1.xml"/>'),
  'ppt/presentation.xml': '<p:presentation xmlns:p="presentation" xmlns:r="relationships"><p:sldIdLst><p:sldId id="256" r:id="rId1"/></p:sldIdLst></p:presentation>',
  'ppt/slideLayouts/slideLayout1.xml': '<p:sldLayout xmlns:p="presentation"/>',
  'ppt/slides/_rels/slide1.xml.rels': rels('<Relationship Id="rId1" Type="slideLayout" Target="../slideLayouts/slideLayout1.xml"/>', '<Relationship Id="rId2" Type="notesSlide" Target="../notesSlides/notesSlide1.xml"/>'),
  'ppt/slides/slide1.xml': '<p:sld xmlns:p="presentation"><p:cSld/></p:sld>',
  ...overrides,
})

test('native PowerPoint slide insertion creates and registers layout-based and duplicated slides', async () => {
  const layoutDeck = deckFixture()
  expect(await createSlideFromLayout(layoutDeck, 'slideLayout1.xml')).toEqual({
    presentationEntry: '<p:sldId id="257" r:id="rId2"/>', relationshipId: 'rId2', slideFileName: 'slide2.xml', slideId: 257, source: { fileName: 'slideLayout1.xml', kind: 'layout' },
  })
  expect(layoutDeck.text('ppt/slides/slide2.xml')).toContain('<p:sld')
  expect(layoutDeck.text('ppt/slides/_rels/slide2.xml.rels')).toContain('../slideLayouts/slideLayout1.xml')
  expect(layoutDeck.text('[Content_Types].xml')).toContain('/ppt/slides/slide2.xml')
  expect(layoutDeck.text('ppt/presentation.xml')).toContain('<p:sldId id="257" r:id="rId2"/>')
  expect(layoutDeck.text('ppt/_rels/presentation.xml.rels')).toContain('Target="slides/slide2.xml"')

  const dupDeck = deckFixture()
  expect((await duplicateSlide(dupDeck, 'slide1.xml')).source).toEqual({ fileName: 'slide1.xml', kind: 'slide' })
  expect(dupDeck.text('ppt/slides/slide2.xml')).toBe(dupDeck.text('ppt/slides/slide1.xml'))
  expect(dupDeck.text('ppt/slides/_rels/slide2.xml.rels')).not.toContain('notesSlide')
  expect(dupDeck.text('ppt/slides/_rels/slide2.xml.rels')).toContain('slideLayout')
})

test('native PowerPoint cleanup follows OOXML relationships and removes orphan parts and content types', async () => {
  const deck = deckFixture({
    '[Content_Types].xml': '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Override PartName="/ppt/slides/slide1.xml" ContentType="slide"/><Override PartName="/ppt/slides/slide2.xml" ContentType="slide"/><Override PartName="/ppt/media/image2.png" ContentType="image"/><Override PartName="/ppt/charts/chart2.xml" ContentType="chart"/></Types>',
    '[trash]/nested/temp.txt': 'remove me',
    'ppt/charts/_rels/chart2.xml.rels': rels('<Relationship Id="rId1" Type="chart" Target="../drawings/drawing2.xml"/>'),
    'ppt/charts/chart1.xml': '<c:chartSpace xmlns:c="chart"/>',
    'ppt/charts/chart2.xml': '<c:chartSpace xmlns:c="chart"/>',
    'ppt/media/image1.png': new Uint8Array([1]),
    'ppt/media/image2.png': new Uint8Array([2]),
    'ppt/slides/_rels/slide1.xml.rels': rels('<Relationship Id="rId1" Type="image" Target="../media/image1.png"/>', '<Relationship Id="rId2" Type="chart" Target="../charts/chart1.xml"/>'),
    'ppt/slides/_rels/slide2.xml.rels': rels('<Relationship Id="rId1" Type="image" Target="../media/image2.png"/>'),
    'ppt/slides/slide2.xml': '<p:sld xmlns:p="presentation"/>',
  })
  expect(await cleanUnusedFiles(deck)).toEqual(expect.arrayContaining([
    '[trash]/nested/temp.txt', 'ppt/charts/_rels/chart2.xml.rels', 'ppt/charts/chart2.xml', 'ppt/media/image2.png', 'ppt/slides/_rels/slide2.xml.rels', 'ppt/slides/slide2.xml',
  ]))
  for (const kept of ['ppt/slides/slide1.xml', 'ppt/media/image1.png', 'ppt/charts/chart1.xml']) expect(await deck.hasPart(kept)).toBeTrue()
  for (const gone of ['ppt/slides/slide2.xml', 'ppt/media/image2.png']) expect(await deck.hasPart(gone)).toBeFalse()
  expect(deck.text('[Content_Types].xml')).not.toContain('slide2.xml')
  expect(deck.text('[Content_Types].xml')).not.toContain('image2.png')
  expect(deck.text('ppt/_rels/presentation.xml.rels')).not.toContain('slide2.xml')
})

test('native Office redline helpers merge runs, reduce revisions, and infer authors from a native ZIP baseline', async () => {
  const runXml = '<w:document xmlns:w="word"><w:body><w:p><w:proofErr w:type="spellStart"/><w:r w:rsidR="001"><w:t>Hello</w:t></w:r> <w:r><w:t> </w:t></w:r><w:r><w:t>world</w:t></w:r></w:p></w:body></w:document>'
  const merged = mergeDocumentRunsXml(runXml)
  expect(merged.count).toBe(2)
  expect(merged.xml).toContain('<w:t>Hello world</w:t>')
  expect(merged.xml).not.toContain('proofErr')
  expect(merged.xml).not.toContain('rsid')

  const revXml = '<w:document xmlns:w="word"><w:body><w:p><w:ins w:author="Ada"><w:r/></w:ins> <w:ins w:author="Ada"><w:r/></w:ins><w:del w:author="Grace"><w:r/></w:del></w:p></w:body></w:document>'
  const simplified = simplifyDocumentRedlinesXml(revXml)
  expect(simplified.count).toBe(1)
  expect((simplified.xml.match(/<w:ins\b/g) ?? []).length).toBe(1)
  expect(getTrackedChangeAuthorsXml(revXml)).toEqual(new Map([['Ada', 2], ['Grace', 1]]))

  const pkg = new MemoryOfficePackage({ 'word/document.xml': revXml })
  const baseline = createOfficeZip([{ data: enc('<w:document xmlns:w="word"><w:body><w:p><w:ins w:author="Ada"><w:r/></w:ins><w:ins w:author="Ada"><w:r/></w:ins></w:p></w:body></w:document>'), name: 'word/document.xml' }])
  expect(await inferTrackedChangeAuthor(pkg, baseline)).toBe('Grace')
  expect((await simplifyDocumentRedlines(pkg)).count).toBe(1)

  const runPkg = new MemoryOfficePackage({ 'word/document.xml': runXml })
  expect(await mergeDocumentRuns(runPkg)).toEqual({ count: 2, message: 'Merged 2 runs' })
  expect(runPkg.text('word/document.xml')).toContain('Hello world')
})

test('native packer condenses OOXML text safely and round-trips it through its native ZIP implementation', async () => {
  const pkg = new MemoryOfficePackage({
    '[Content_Types].xml': '<Types/>',
    '_rels/.rels': rels('<Relationship Id="rId1" Type="officeDocument" Target="ppt/presentation.xml"/>'),
    'ppt/presentation.xml': '<?xml version="1.0"?>\n<p:presentation xmlns:p="presentation" xmlns:a="drawing"><!-- drop this comment --><a:t> keep this whitespace </a:t></p:presentation>',
    'ppt/media/image.bin': new Uint8Array([0, 255, 1]),
  })
  const packed = await packOfficePackage(pkg, { kind: 'pptx' })
  expect(packed.validation).toEqual({ message: 'Native OOXML structural validation passed', valid: true })
  const entries = readOfficeZip(packed.bytes)
  const pres = dec(entries.get('ppt/presentation.xml')!)
  expect(pres).not.toContain('drop this comment')
  expect(pres).toContain('<a:t> keep this whitespace </a:t>')
  expect(entries.get('ppt/media/image.bin')).toEqual(new Uint8Array([0, 255, 1]))
  expect(dec(readOfficeZip(createOfficeZip([{ name: 'word/document.xml', data: enc('<w:document/>') }])).get('word/document.xml')!)).toBe('<w:document/>')
})

test('Bun Office directory adapter writes a real native PPTX without a subprocess boundary', () => withTempDir(async dir => {
  const pkg = new BunOfficePackageDirectory(dir)
  await Promise.all([
    pkg.writeText('[Content_Types].xml', '<Types/>'),
    pkg.writeText('_rels/.rels', rels('<Relationship Id="rId1" Type="officeDocument" Target="ppt/presentation.xml"/>')),
    pkg.writeText('ppt/presentation.xml', '<p:presentation xmlns:p="presentation"/>'),
  ])
  const out = join(dir, 'deck.pptx')
  await packOfficeDirectory(dir, out)
  expect(readOfficeZip(new Uint8Array(await readFile(out))).has('ppt/presentation.xml')).toBeTrue()
}, 'xerxes-powerpoint-'))

test('PowerPoint skill CLI reaches every migrated script workflow through Bun-native package ports', () => withTempDir(async dir => {
  const output: string[] = []
  const io = { writeLine: (l: string) => { output.push(l) } }
  const deck = new BunOfficePackageDirectory(dir)
  await Promise.all([
    deck.writeText('[Content_Types].xml', '<Types></Types>'),
    deck.writeText('_rels/.rels', rels('<Relationship Id="rId1" Type="officeDocument" Target="ppt/presentation.xml"/>')),
    deck.writeText('ppt/_rels/presentation.xml.rels', rels('<Relationship Id="rId1" Type="slide" Target="slides/slide1.xml"/>')),
    deck.writeText('ppt/presentation.xml', '<p:presentation xmlns:p="presentation" xmlns:r="relationships"><p:sldIdLst><p:sldId id="256" r:id="rId1"/></p:sldIdLst></p:presentation>'),
    deck.writeText('ppt/slideLayouts/slideLayout1.xml', '<p:sldLayout xmlns:p="presentation"/>'),
    deck.writeText('ppt/slides/slide1.xml', '<p:sld xmlns:p="presentation"/>'),
  ])

  expect(await runBundledSkillCli(['powerpoint', '--help'], io)).toBe(0)
  expect(output[0]).toContain('add-slide')

  output.length = 0
  expect(await runPowerPointCli(['add-slide', dir, 'slideLayout1.xml'], io)).toBe(0)
  expect(output).toEqual(['Created slide2.xml from slideLayout1.xml', 'Add to presentation.xml <p:sldIdLst>: <p:sldId id="257" r:id="rId2"/>'])

  output.length = 0
  expect(await runPowerPointCli(['clean', dir], io)).toBe(0)
  expect(output).toEqual(['No unreferenced files found'])

  const baseline = join(dir, 'baseline.pptx'), packedPath = join(dir, 'native.pptx')
  await writeFile(baseline, createOfficeZip([
    { data: enc('<Types/>'), name: '[Content_Types].xml' },
    { data: enc(rels('<Relationship Id="rId1" Type="officeDocument" Target="ppt/presentation.xml"/>')), name: '_rels/.rels' },
    { data: enc('<p:presentation xmlns:p="presentation"/>'), name: 'ppt/presentation.xml' },
  ]))
  output.length = 0
  expect(await runPowerPointCli(['pack', dir, packedPath, '--original', baseline], io)).toBe(0)
  expect(readOfficeZip(new Uint8Array(await readFile(packedPath))).has('ppt/presentation.xml')).toBeTrue()
  expect(output.at(-1)).toContain('package and baseline')

  const docDir = join(dir, 'document')
  await new BunOfficePackageDirectory(docDir).writeText('word/document.xml', '<w:document xmlns:w="word"><w:body><w:p><w:r><w:t>Hello</w:t></w:r><w:r><w:t> world</w:t></w:r><w:ins w:author="Ada"><w:r/></w:ins><w:ins w:author="Ada"><w:r/></w:ins></w:p></w:body></w:document>')
  output.length = 0
  expect(await runPowerPointCli(['merge-runs', docDir], io)).toBe(0)
  expect(output).toEqual(['Merged 1 runs'])
  output.length = 0
  expect(await runPowerPointCli(['simplify-redlines', docDir], io)).toBe(0)
  expect(output).toEqual(['Simplified 1 tracked changes'])
}, 'xerxes-powerpoint-cli-'))
