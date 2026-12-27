// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { descend, parseXmlTree, childElement, childElements, type XmlNode } from '../../daemon/previews/xmlTree.js'
import { isNumericColumn, type Inline } from './blocks.js'
import { CHART_TYPE, chartFrame, chartXml, type ChartSpec } from './chart.js'
import { addCoreProperties, DRAWING_NS, OoxmlPackage, PICTURE_TYPES, REL_NS, tint, xmlText, type PictureInfo } from './package.js'

export interface SlideContent {
  readonly heading?: string; readonly text?: string; readonly bullets?: readonly string[]; readonly image?: string; readonly caption?: string
  readonly chart?: ChartSpec; readonly table?: { readonly columns: readonly string[]; readonly rows: readonly (readonly string[])[] }
  readonly stats?: readonly { readonly value: string; readonly label: string }[]; readonly quote?: { readonly text: string; readonly by?: string }
}
export interface SlideSpec extends SlideContent {
  readonly layout: 'title' | 'section' | 'content'; readonly title: string; readonly subtitle?: string
  readonly columns?: readonly SlideContent[]; readonly notes?: string; readonly source?: string
}
export interface DeckOptions {
  readonly title: string; readonly author: string; readonly footer?: string; readonly slideNumbers: boolean
  readonly font: string; readonly accent: string; readonly now: Date
  /** An existing deck or template whose look is kept; its own slides are left out. */
  readonly template?: Uint8Array
  /** Keep the template's slides and add these after them. */
  readonly append?: boolean
  /** Builds the small workbook behind a chart, so its numbers open in Excel. */
  readonly workbook: (rows: (string | number | null)[][]) => Uint8Array
}
export interface DeckResult { readonly bytes: Uint8Array; readonly warnings: string[] }

interface Box { readonly x: number; readonly y: number; readonly w: number; readonly h: number }
interface Stage { readonly layouts: Readonly<Record<'title' | 'section' | 'content' | 'plain', string>>; readonly body: Box; readonly width: number; readonly height: number; readonly own: boolean }
interface Line { readonly inlines: readonly Inline[]; readonly level?: number; readonly bullet?: boolean; readonly bold?: boolean; readonly color?: string; readonly scale?: number; readonly align?: 'l' | 'ctr' | 'r' }
interface Slide { readonly pkg: OoxmlPackage; readonly part: string; readonly shapes: string[]; readonly pictures: ReadonlyMap<string, PictureInfo>; readonly options: DeckOptions; readonly warn: (message: string) => void; id: number }

const IN = 914_400, PT = 12_700, WIDTH = 12_192_000, HEIGHT = 6_858_000, GAP = 0.35 * IN
const PRESENTATION = 'ppt/presentation.xml', PML = 'http://schemas.openxmlformats.org/presentationml/2006/main', PML_TYPE = 'application/vnd.openxmlformats-officedocument.presentationml'
const NAMESPACES = `xmlns:a="${DRAWING_NS}" xmlns:r="${REL_NS}" xmlns:p="${PML}"`
const MUTED = '<a:schemeClr val="tx1"><a:lumMod val="65000"/><a:lumOff val="35000"/></a:schemeClr>', INK = '<a:schemeClr val="tx1"/>', ACCENT = '<a:schemeClr val="accent1"/>'
const HAIRLINE = '<a:srgbClr val="D0D5DB"/>', CARD = '<a:schemeClr val="accent1"><a:lumMod val="10000"/><a:lumOff val="90000"/></a:schemeClr>'
/** Distinct in hue and in lightness, so neighbours stay apart in print and for colour-blind readers. */
const SERIES = ['E08A3C', '3F9C8E', 'A8425A', '8C7AB8', '7C8794']
const MASTER = 'ppt/slideMasters/slideMaster1.xml', THEME_TYPE = 'application/vnd.openxmlformats-officedocument.theme+xml'

/** Build a PowerPoint deck. Titles and lists use the layout's own boxes, and charts and tables are real ones, so all of it can be edited. */
export function buildDeck(slides: readonly SlideSpec[], pictures: ReadonlyMap<string, PictureInfo>, options: DeckOptions): DeckResult {
  const pkg = options.template ? OoxmlPackage.open(options.template) : new OoxmlPackage()
  const stage = options.template ? readStage(pkg, options.append === true) : makeStage(pkg, options), warnings: string[] = [], ids: string[] = []
  const kept = [...(pkg.text(PRESENTATION) ?? '').matchAll(/<p:sldId\b[^>]*?\sid="(\d+)"/gu)].map(m => Number(m[1])), before = options.append ? kept.length : 0, nextId = options.append ? Math.max(255, ...kept) + 1 : 256
  slides.forEach((spec, i) => {
    const part = pkg.freshName('ppt/slides/slide', '.xml'), slide: Slide = { pkg, part, shapes: [], pictures, options, warn: m => warnings.push(`Slide ${i + 1}: ${m}`), id: 1 }
    const plainText = spec.layout === 'content' && isTextOnly(spec), layout = spec.layout === 'content' ? stage.layouts[plainText ? 'content' : 'plain'] : stage.layouts[spec.layout]
    pkg.relate(part, 'slideLayout', layout)
    if (spec.layout === 'content') contentSlide(slide, spec, stage, plainText)
    else coverSlide(slide, spec, stage)
    if (spec.layout === 'content' && options.slideNumbers) slide.shapes.push(`<p:sp><p:nvSpPr><p:cNvPr id="${++slide.id}" name="Slide Number"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr><p:ph type="sldNum" sz="quarter" idx="12"/></p:nvPr></p:nvSpPr><p:spPr/><p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:fld id="{B6F15528-21DE-4FAA-801E-634DDDAF4B2B}" type="slidenum"><a:rPr lang="en-US"/><a:t>${before + i + 1}</a:t></a:fld><a:endParaRPr lang="en-US"/></a:p></p:txBody></p:sp>`)
    if (spec.layout === 'content' && options.footer) slide.shapes.push(`<p:sp><p:nvSpPr><p:cNvPr id="${++slide.id}" name="Footer"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr><p:ph type="ftr" sz="quarter" idx="11"/></p:nvPr></p:nvSpPr><p:spPr/><p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:r><a:rPr lang="en-US"/><a:t>${xmlText(options.footer)}</a:t></a:r></a:p></p:txBody></p:sp>`)
    pkg.xml(part, `<p:sld ${NAMESPACES}><p:cSld>${tree(slide.shapes.join(''))}</p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>`, `${PML_TYPE}.slide+xml`)
    if (spec.notes) addNotes(pkg, part, spec.notes, options)
    ids.push(`<p:sldId id="${nextId + i}" r:id="${pkg.relate(PRESENTATION, 'slide', part)}"/>`)
  })
  writePresentation(pkg, ids.join(''), stage, options.append === true)
  addCoreProperties(pkg, options.title, options.author, options.now)
  return { bytes: pkg.bytes(), warnings }
}

const isTextOnly = (c: SlideSpec): boolean => !c.columns && !c.chart && !c.table && !c.image && !c.stats && !c.quote
const tree = (shapes: string): string => `<p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>${shapes}</p:spTree>`
const place = (b: Box, tag = 'a'): string => `<${tag}:xfrm><a:off x="${Math.round(b.x)}" y="${Math.round(b.y)}"/><a:ext cx="${Math.max(1, Math.round(b.w))}" cy="${Math.max(1, Math.round(b.h))}"/></${tag}:xfrm>`

function coverSlide(slide: Slide, spec: SlideSpec, stage: Stage): void {
  const cover = spec.layout === 'title', big = cover ? 44 : 36, roomy = estimate([{ inlines: parseInline(spec.title), bold: true }], stage.width * 0.8, big).height <= 2.4 * IN
  placeholder(slide, cover ? 'ctrTitle' : 'title', undefined, 'Title', [{ inlines: parseInline(spec.title) }], roomy ? undefined : 32)
  const under = spec.subtitle ?? spec.text
  if (under) placeholder(slide, cover ? 'subTitle' : 'body', 1, 'Subtitle', under.split('\n').map(line => ({ inlines: parseInline(line) })))
}

function contentSlide(slide: Slide, spec: SlideSpec, stage: Stage, plainText: boolean): void {
  const titleLines = estimate([{ inlines: parseInline(spec.title), bold: true }], stage.body.w, 26).lines
  placeholder(slide, 'title', undefined, 'Title', [{ inlines: parseInline(spec.title) }], stage.own && titleLines > 2 ? 22 : undefined)
  if (titleLines > 3) slide.warn('the title is too long; keep it to two lines')
  let area = stage.body
  if (spec.source) {
    const h = 0.3 * IN
    textBox(slide, 'Source', { x: area.x, y: area.y + area.h - h, w: area.w, h }, [{ inlines: parseInline(spec.source), color: MUTED }], 10, 'b')
    area = { ...area, h: area.h - h - 0.1 * IN }
  }
  if (spec.subtitle) {
    const h = estimate([{ inlines: parseInline(spec.subtitle) }], area.w, 18).height + 0.05 * IN
    textBox(slide, 'Subtitle', { ...area, h }, [{ inlines: parseInline(spec.subtitle), color: MUTED }], 18)
    area = { ...area, y: area.y + h + 0.1 * IN, h: area.h - h - 0.1 * IN }
  }
  if (plainText) {
    const lines = textLines(spec)
    if (!lines.length) return
    const size = fit(slide, lines, area, 20)
    placeholder(slide, undefined, 1, 'Content', lines, size, spec.subtitle || spec.source ? area : undefined)
    return
  }
  if (spec.columns?.length) {
    const lead = textLines(spec)
    if (lead.length) { const h = Math.min(area.h * 0.3, estimate(lead, area.w, 16).height); textBox(slide, 'Text', { ...area, h }, lead, fit(slide, lead, { ...area, h }, 16)); area = below(area, h) }
    const n = spec.columns.length, w = (area.w - GAP * (n - 1)) / n
    // Columns share one text size, or side-by-side lists look like different slides.
    const size = Math.min(...spec.columns.map(c => estimateSize(textLines(c), { ...area, w, h: area.h * (hasVisual(c) ? 0.4 : 1) }, 18)))
    spec.columns.forEach((column, i) => arrange(slide, column, { ...area, x: area.x + i * (w + GAP), w }, size))
    return
  }
  arrange(slide, spec, area, 18)
}

const hasVisual = (c: SlideContent): boolean => Boolean(c.chart || c.table || c.image || c.stats || c.quote)
const below = (box: Box, used: number): Box => ({ ...box, y: box.y + used + GAP * 0.6, h: box.h - used - GAP * 0.6 })

/** Lay one block of content out: numbers on top, then words beside (or above) the chart, table or picture. */
function arrange(slide: Slide, content: SlideContent, box: Box, size: number): void {
  let area = box
  if (content.stats?.length) {
    const only = !content.chart && !content.table && !content.image && !content.quote && !textLines(content).length, h = only ? Math.min(area.h * 0.55, 2.4 * IN) : Math.min(area.h * 0.34, 1.5 * IN)
    statCards(slide, content.stats, { ...area, h })
    area = below(area, h)
  }
  const visuals = [content.chart, content.table, content.image, content.quote].filter(Boolean).length, lines = textLines(content)
  if (lines.length && !visuals) { textBox(slide, 'Text', area, lines, fit(slide, lines, area, size)); return }
  if (lines.length) {
    const wide = area.w > area.h * 1.3 && !(content.table && content.table.columns.length > 4)
    if (wide) {
      const w = area.w * 0.36, left = { ...area, w }
      textBox(slide, 'Text', left, lines, fit(slide, lines, left, size))
      area = { ...area, x: area.x + w + GAP, w: area.w - w - GAP }
    } else {
      const h = Math.min(area.h * 0.42, estimate(lines, area.w, Math.min(size, 16)).height)
      textBox(slide, 'Text', { ...area, h }, lines, fit(slide, lines, { ...area, h }, Math.min(size, 16)))
      area = below(area, h)
    }
  }
  const each = (area.h - GAP * (visuals - 1)) / Math.max(1, visuals)
  let y = area.y
  const next = (): Box => { const b = { ...area, y, h: each }; y += each + GAP; return b }
  if (content.quote) quote(slide, content.quote, next())
  if (content.chart) chart(slide, content.chart, next())
  if (content.table) table(slide, content.table, next())
  if (content.image) picture(slide, content.image, content.caption, next())
}

function textLines(c: SlideContent): Line[] {
  const lines: Line[] = []
  if (c.heading) lines.push({ inlines: parseInline(c.heading), bold: true, color: ACCENT })
  for (const t of c.text?.split(/\n+/u) ?? []) if (t.trim()) lines.push({ inlines: parseInline(t.trim()) })
  for (const b of c.bullets ?? []) {
    const lead = /^(\s*)(?:[-*•]\s+)?/u.exec(b)!, spaces = lead[1]!.replaceAll('\t', '  ').length, words = b.slice(lead[0].length).trim()
    if (words) lines.push({ inlines: parseInline(words), bullet: true, level: Math.min(2, Math.ceil(spaces / 4)) })
  }
  return lines
}

/** **bold**, *italic*, `code` and [links](https://…) inside one line. */
export function parseInline(text: string): Inline[] {
  const out: Inline[] = []
  let at = 0
  for (const m of text.matchAll(/\*\*(.+?)\*\*|(?<![\w*])\*([^*\s](?:[^*]*[^*\s])?)\*(?![\w*])|`([^`]+)`|\[([^\]]+)\]\((https?:[^)\s]+|mailto:[^)\s]+)\)/gu)) {
    if (m.index > at) out.push({ text: text.slice(at, m.index) })
    if (m[1] !== undefined) out.push({ text: m[1], bold: true })
    else if (m[2] !== undefined) out.push({ text: m[2], italic: true })
    else if (m[3] !== undefined) out.push({ text: m[3], code: true })
    else out.push({ text: m[4]!, link: m[5]! })
    at = m.index + m[0].length
  }
  if (at < text.length) out.push({ text: text.slice(at) })
  return out
}

/** Rough text measure for a sans-serif font: average letter widths, whole-word wrapping slack, and paragraph gaps. */
function estimate(lines: readonly Line[], width: number, size: number): { readonly lines: number; readonly height: number } {
  let count = 0, height = 0
  for (const line of lines) {
    const own = size * (line.scale ?? 1), indent = line.bullet ? (0.25 + 0.25 * (line.level ?? 0)) * IN : 0
    let em = 0
    for (const item of line.inlines) for (const ch of item.text) em += (/[A-Z@%&mwMW—]/u.test(ch) ? 0.7 : /[iljt.,:;'!|()[\] ]/u.test(ch) ? 0.29 : ch.codePointAt(0)! > 0x2e80 ? 1 : 0.53) * (item.bold || line.bold ? 1.06 : 1)
    const rows = Math.max(1, Math.ceil(em * own * PT * 1.04 / Math.max(1, width - indent)))
    count += rows; height += (rows * own * 1.2 + own * 0.45) * PT
  }
  return { lines: count, height }
}

function estimateSize(lines: readonly Line[], box: Box, start: number): number {
  for (let size = start; size > 12; size -= 1) if (estimate(lines, box.w, size).height <= box.h) return size
  return 12
}

function fit(slide: Slide, lines: readonly Line[], box: Box, start: number): number {
  const size = estimateSize(lines, box, start)
  if (size === 12 && estimate(lines, box.w, 12).height > box.h * 1.05) slide.warn('there is more text than fits, even at 12 pt; shorten it or split the slide')
  return size
}

function paragraphs(slide: Slide, lines: readonly Line[], size: number | undefined, inherit: boolean): string {
  return lines.map(line => {
    const own = size === undefined ? undefined : Math.round(size * (line.scale ?? 1) * ((line.level ?? 0) > 0 ? 0.92 : 1) * 100), level = line.level ?? 0, left = Math.round((0.25 + 0.25 * level) * IN)
    const space = `<a:spcBef><a:spcPts val="0"/></a:spcBef><a:spcAft><a:spcPts val="${Math.round((size ?? 18) * 45)}"/></a:spcAft>`
    const properties = line.bullet ? `<a:pPr marL="${left}" indent="-${Math.round(0.25 * IN)}"${level ? ` lvl="${level}"` : ''}>${space}<a:buFont typeface="Arial"/><a:buChar char="${level ? '–' : '•'}"/></a:pPr>`
      : inherit ? '' : `<a:pPr marL="0" indent="0"${line.align ? ` algn="${line.align}"` : ''}>${space}<a:buNone/></a:pPr>`
    const runs = line.inlines.map(item => {
      const attributes = `lang="en-US"${own === undefined ? '' : ` sz="${own}"`}${item.bold || line.bold ? ' b="1"' : ''}${item.italic ? ' i="1"' : ''} dirty="0"`
      const link = item.link ? `<a:hlinkClick r:id="${slide.pkg.relate(slide.part, 'hyperlink', item.link, true)}"/>` : ''
      return `<a:r><a:rPr ${attributes}>${line.color ? `<a:solidFill>${line.color}</a:solidFill>` : ''}${item.code ? '<a:latin typeface="Courier New"/>' : ''}${link}</a:rPr><a:t>${xmlText(item.text)}</a:t></a:r>`
    }).join('')
    return `<a:p>${properties}${runs}</a:p>`
  }).join('')
}

function placeholder(slide: Slide, type: string | undefined, index: number | undefined, name: string, lines: readonly Line[], size?: number, box?: Box): void {
  const id = ++slide.id, plain = type !== undefined
  slide.shapes.push(`<p:sp><p:nvSpPr><p:cNvPr id="${id}" name="${name} ${id}"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr><p:ph${type ? ` type="${type}"` : ''}${index === undefined ? '' : ` idx="${index}"`}/></p:nvPr></p:nvSpPr><p:spPr>${box ? place(box) : ''}</p:spPr><p:txBody><a:bodyPr${plain ? '' : ' lIns="0" rIns="0"'}><a:normAutofit/></a:bodyPr><a:lstStyle/>${paragraphs(slide, lines, size, plain)}</p:txBody></p:sp>`)
}

function textBox(slide: Slide, name: string, box: Box, lines: readonly Line[], size: number, anchor: 't' | 'ctr' | 'b' = 't', shape = '<a:noFill/>', inset = 0): void {
  const id = ++slide.id, pad = Math.round(inset)
  slide.shapes.push(`<p:sp><p:nvSpPr><p:cNvPr id="${id}" name="${name} ${id}"/><p:cNvSpPr${shape === '<a:noFill/>' ? ' txBox="1"' : ''}/><p:nvPr/></p:nvSpPr><p:spPr>${place(box)}<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>${shape}</p:spPr><p:txBody><a:bodyPr wrap="square" lIns="${pad}" tIns="${pad}" rIns="${pad}" bIns="${pad}" anchor="${anchor}"><a:noAutofit/></a:bodyPr><a:lstStyle/>${paragraphs(slide, lines.map(l => l.color ? l : { ...l, color: INK }), size, false)}</p:txBody></p:sp>`)
}

function statCards(slide: Slide, stats: readonly { readonly value: string; readonly label: string }[], box: Box): void {
  const gap = 0.2 * IN, w = (box.w - gap * (stats.length - 1)) / stats.length, pad = 0.15 * IN
  let value = Math.min(48, box.h / PT * 0.36)
  while (value > 16 && stats.some(s => estimate([{ inlines: [{ text: s.value }], bold: true }], w - 2 * pad, value).lines > 1)) value -= 2
  const label = Math.max(11, Math.min(16, value * 0.42))
  stats.forEach((s, i) => textBox(slide, 'Figure', { ...box, x: box.x + i * (w + gap), w }, [
    { inlines: [{ text: s.value }], bold: true, color: ACCENT }, { inlines: parseInline(s.label), color: INK, scale: label / value },
  ], value, 'ctr', `<a:solidFill>${CARD}</a:solidFill>`, pad))
}

function quote(slide: Slide, q: { readonly text: string; readonly by?: string }, box: Box): void {
  const bar = 0.06 * IN, inner = { ...box, x: box.x + 0.35 * IN, w: Math.min(box.w - 0.35 * IN, 10 * IN) }
  const lines: Line[] = [{ inlines: parseInline(q.text) }, ...(q.by ? [{ inlines: parseInline(`— ${q.by}`), color: MUTED, scale: 0.62 }] : [])]
  const size = fit(slide, lines, inner, 28), h = Math.min(box.h, estimate(lines, inner.w, size).height + 0.1 * IN), y = box.y + (box.h - h) * 0.35, id = ++slide.id
  slide.shapes.push(`<p:sp><p:nvSpPr><p:cNvPr id="${id}" name="Bar ${id}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:spPr>${place({ x: box.x, y, w: bar, h })}<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:solidFill>${ACCENT}</a:solidFill><a:ln><a:noFill/></a:ln></p:spPr></p:sp>`)
  textBox(slide, 'Quote', { ...inner, y, h }, lines, size, 'ctr')
}

function picture(slide: Slide, src: string, caption: string | undefined, box: Box): void {
  const info = slide.pictures.get(src), foot = caption ? 0.35 * IN : 0
  if (!info) return
  let part = slide.pkg.names().find(n => n.startsWith('ppt/media/') && slide.pkg.data(n) === info.bytes)
  if (!part) { part = slide.pkg.freshName('ppt/media/picture', `.${info.extension}`); slide.pkg.binary(part, info.bytes, PICTURE_TYPES[info.extension]) }
  const scale = Math.min(box.w / info.width, (box.h - foot) / info.height), w = info.width * scale, h = info.height * scale, id = ++slide.id, y = box.y + (box.h - foot - h) / 2
  slide.shapes.push(`<p:pic><p:nvPicPr><p:cNvPr id="${id}" name="Picture ${id}" descr="${xmlText(caption ?? '')}"/><p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr><p:blipFill><a:blip r:embed="${slide.pkg.relate(slide.part, 'image', part)}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill><p:spPr>${place({ x: box.x + (box.w - w) / 2, y, w, h })}<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic>`)
  if (caption) textBox(slide, 'Caption', { ...box, y: y + h + 0.05 * IN, h: foot }, [{ inlines: parseInline(caption), color: MUTED, align: 'ctr' }], 12)
}

function chart(slide: Slide, spec: ChartSpec, box: Box): void {
  const { pkg } = slide, part = pkg.freshName('ppt/charts/chart', '.xml'), book = pkg.freshName('ppt/embeddings/Microsoft_Excel_Sheet', '.xlsx'), last = spec.categories.length + 1, id = ++slide.id
  const letter = (i: number): string => i < 25 ? String.fromCharCode(66 + i) : `A${String.fromCharCode(65 + i - 25)}`
  pkg.binary(book, slide.options.workbook([['', ...spec.series.map(s => s.name)], ...spec.categories.map((c, i) => [c, ...spec.series.map(s => s.values[i] ?? null)])]), 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
  pkg.xml(part, chartXml(spec, { categories: `Data!$A$2:$A$${last}`, name: i => `Data!$${letter(i)}$1`, values: i => `Data!$${letter(i)}$2:$${letter(i)}$${last}` },
    { fill: i => `<a:schemeClr val="accent${i % 6 + 1}"/>`, ink: INK, line: HAIRLINE, size: box.w < 5 * IN ? 1100 : 1300, workbook: pkg.relate(part, 'package', book) }), CHART_TYPE)
  slide.shapes.push(`<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id="${id}" name="Chart ${id}" descr="${xmlText(spec.title ?? `Chart of ${spec.series.map(s => s.name).join(', ')}`)}"/><p:cNvGraphicFramePr><a:graphicFrameLocks noGrp="1"/></p:cNvGraphicFramePr><p:nvPr/></p:nvGraphicFramePr>${place(box, 'p')}${chartFrame(pkg.relate(slide.part, 'chart', part))}</p:graphicFrame>`)
}

function table(slide: Slide, spec: { readonly columns: readonly string[]; readonly rows: readonly (readonly string[])[] }, box: Box): void {
  const n = Math.max(spec.columns.length, ...spec.rows.map(r => r.length), 1), all = [spec.columns, ...spec.rows]
  const weights = Array.from({ length: n }, (_, c) => Math.max(5, Math.max(...all.map(r => Math.min(48, (r[c] ?? '').length))) ** 0.8)), sum = weights.reduce((a, b) => a + b, 0)
  const width = Math.min(box.w, Math.max(sum * 0.28 * IN, box.w * 0.6)), widths = weights.map(w => Math.floor(width * w / sum)), pad = 0.08 * IN
  const rowHeights = (size: number): number[] => all.map((r, i) => Math.max(...Array.from({ length: n }, (_, c) => estimate([{ inlines: parseInline(r[c] ?? ''), bold: i === 0 }], widths[c]! - 2 * pad, size).lines)) * size * 1.2 * PT + (size >= 13 ? 0.16 : 0.1) * IN)
  let size = 16
  while (size > 9 && rowHeights(size).reduce((a, b) => a + b, 0) > box.h) size -= 1
  const heights = rowHeights(size), total = heights.reduce((a, b) => a + b, 0), id = ++slide.id
  if (total > box.h * 1.03) slide.warn('the table is too tall for the slide; keep the rows that matter or split it')
  const none = (side: string): string => `<a:ln${side} w="0"><a:noFill/></a:ln${side}>`, border = (w: number, fill: string): string => `<a:lnB w="${w}"><a:solidFill>${fill}</a:solidFill></a:lnB>`
  const cell = (value: string, r: number, c: number): string => `<a:tc><a:txBody><a:bodyPr/><a:lstStyle/>${value ? paragraphs(slide, [{ inlines: parseInline(value), bold: r === 0, color: r === 0 ? ACCENT : INK, align: isNumericColumn(spec.rows, c) ? 'r' : 'l' }], size, false).replace(/<a:spcAft>.*?<\/a:spcAft>/u, '<a:spcAft><a:spcPts val="0"/></a:spcAft>') : `<a:p><a:endParaRPr lang="en-US" sz="${size * 100}"/></a:p>`}</a:txBody><a:tcPr marL="${pad}" marR="${pad}" marT="${Math.round(0.03 * IN)}" marB="${Math.round(0.03 * IN)}" anchor="${r === 0 ? 'b' : 'ctr'}">${none('L')}${none('R')}${none('T')}${r === 0 ? border(19050, ACCENT) : border(6350, HAIRLINE)}<a:noFill/></a:tcPr></a:tc>`
  slide.shapes.push(`<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id="${id}" name="Table ${id}"/><p:cNvGraphicFramePr><a:graphicFrameLocks noGrp="1"/></p:cNvGraphicFramePr><p:nvPr/></p:nvGraphicFramePr>${place({ ...box, w: widths.reduce((a, b) => a + b, 0), h: total }, 'p')}<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/table"><a:tbl><a:tblPr firstRow="1"/><a:tblGrid>${widths.map(w => `<a:gridCol w="${w}"/>`).join('')}</a:tblGrid>${all.map((row, r) => `<a:tr h="${Math.round(heights[r]!)}">${Array.from({ length: n }, (_, c) => cell(row[c] ?? '', r, c)).join('')}</a:tr>`).join('')}</a:tbl></a:graphicData></a:graphic></p:graphicFrame>`)
}

function addNotes(pkg: OoxmlPackage, slide: string, notes: string, options: DeckOptions): void {
  let master = pkg.target(PRESENTATION, 'notesMaster')
  if (!master) {
    master = 'ppt/notesMasters/notesMaster1.xml'
    const theme = pkg.freshName('ppt/theme/theme', '.xml')
    pkg.xml(theme, themeXml(options), THEME_TYPE)
    pkg.xml(master, `<p:notesMaster ${NAMESPACES}><p:cSld><p:bg><p:bgRef idx="1001"><a:schemeClr val="bg1"/></p:bgRef></p:bg>${tree(notesShapes('', true))}</p:cSld><p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/></p:notesMaster>`, `${PML_TYPE}.notesMaster+xml`)
    pkg.relate(master, 'theme', theme)
    pkg.relate(PRESENTATION, 'notesMaster', master)
  }
  const part = pkg.freshName('ppt/notesSlides/notesSlide', '.xml')
  pkg.xml(part, `<p:notes ${NAMESPACES}><p:cSld>${tree(notesShapes(notes, false))}</p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:notes>`, `${PML_TYPE}.notesSlide+xml`)
  pkg.relate(part, 'notesMaster', master)
  pkg.relate(part, 'slide', slide)
  pkg.relate(slide, 'notesSlide', part)
}

const notesShapes = (notes: string, master: boolean): string =>
  `<p:sp><p:nvSpPr><p:cNvPr id="2" name="Slide Image"/><p:cNvSpPr><a:spLocks noGrp="1" noRot="1" noChangeAspect="1"/></p:cNvSpPr><p:nvPr><p:ph type="sldImg"${master ? ' idx="2"' : ''}/></p:nvPr></p:nvSpPr><p:spPr>${master ? `${place({ x: 685_800, y: 1_143_000, w: 5_486_400, h: 3_086_100 })}<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>` : ''}</p:spPr></p:sp><p:sp><p:nvSpPr><p:cNvPr id="3" name="Notes"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr><p:ph type="body"${master ? ' sz="quarter" idx="3"' : ' idx="1"'}/></p:nvPr></p:nvSpPr><p:spPr>${master ? `${place({ x: 685_800, y: 4_400_550, w: 5_486_400, h: 3_600_450 })}<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>` : ''}</p:spPr><p:txBody><a:bodyPr/><a:lstStyle/>${notes.split('\n').map(line => line ? `<a:p><a:r><a:rPr lang="en-US"/><a:t>${xmlText(line)}</a:t></a:r></a:p>` : '<a:p><a:endParaRPr lang="en-US"/></a:p>').join('')}</p:txBody></p:sp>`

function writePresentation(pkg: OoxmlPackage, slideIds: string, stage: Stage, append: boolean): void {
  const notes = pkg.target(PRESENTATION, 'notesMaster'), notesXml = notes ? `<p:notesMasterIdLst><p:notesMasterId r:id="${pkg.relate(PRESENTATION, 'notesMaster', notes)}"/></p:notesMasterIdLst>` : ''
  const old = pkg.text(PRESENTATION)
  if (old === undefined) {
    pkg.xml(PRESENTATION, `<p:presentation ${NAMESPACES} saveSubsetFonts="1"><p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="${pkg.relate(PRESENTATION, 'slideMaster', MASTER)}"/></p:sldMasterIdLst>${notesXml}<p:sldIdLst>${slideIds}</p:sldIdLst><p:sldSz cx="${stage.width}" cy="${stage.height}"/><p:notesSz cx="6858000" cy="9144000"/></p:presentation>`, `${PML_TYPE}.presentation.main+xml`)
    pkg.relate('', 'officeDocument', PRESENTATION)
    return
  }
  if (append) slideIds = (/<p:sldIdLst\b[^>]*>([\s\S]*?)<\/p:sldIdLst>/u.exec(old)?.[1] ?? '') + slideIds
  let xml = old.replace(/<p:sldIdLst\s*\/>|<p:sldIdLst\b[\s\S]*?<\/p:sldIdLst>/u, '').replace(/<p:extLst>(?:(?!<\/p:extLst>)[\s\S])*sectionLst[\s\S]*?<\/p:extLst>(?=\s*<\/p:presentation>)/u, '')
  if (notesXml && !/<p:notesMasterIdLst\b/u.test(xml)) xml = xml.replace(/<\/p:sldMasterIdLst>/u, m => m + notesXml)
  const anchor = /<\/p:handoutMasterIdLst>/u.test(xml) ? '</p:handoutMasterIdLst>' : /<\/p:notesMasterIdLst>/u.test(xml) ? '</p:notesMasterIdLst>' : '</p:sldMasterIdLst>'
  pkg.xml(PRESENTATION, xml.replace(anchor, m => `${m}<p:sldIdLst>${slideIds}</p:sldIdLst>`), `${PML_TYPE}.presentation.main+xml`)
}

const boxOf = (shape: XmlNode | undefined): Box | undefined => {
  const at = descend(shape, 'spPr', 'xfrm'), off = childElement(at, 'off')?.attributes, ext = childElement(at, 'ext')?.attributes
  return off && ext ? { x: Number(off['x']), y: Number(off['y']), w: Number(ext['cx']), h: Number(ext['cy']) } : undefined
}

/** Learn an existing deck's layouts and free space, and take its slides out unless they stay. */
function readStage(pkg: OoxmlPackage, keep: boolean): Stage {
  const presentation = pkg.text(PRESENTATION)
  if (presentation === undefined) throw new Error('the template is not a PowerPoint file')
  const size = descend(parseXmlTree(presentation), 'presentation', 'sldSz')?.attributes, width = Number(size?.['cx'] ?? WIDTH), height = Number(size?.['cy'] ?? HEIGHT)
  const master = pkg.target(PRESENTATION, 'slideMaster')
  if (!master) throw new Error('the template has no slide master')
  const found = new Map<string, string>(), shapesOf = (part: string, root: string): XmlNode[] => childElements(descend(parseXmlTree(pkg.text(part) ?? ''), root, 'cSld', 'spTree'), 'sp')
  const holder = (shapes: readonly XmlNode[], match: (type: string, index: string) => boolean): XmlNode | undefined => shapes.find(s => { const ph = descend(s, 'nvSpPr', 'nvPr', 'ph')?.attributes; return ph && match(ph['type'] ?? 'obj', ph['idx'] ?? '') })
  const parts = pkg.relationsOf(master).filter(r => r.type.endsWith('/slideLayout')).map(r => r.target)
  for (const part of parts) { const type = descend(parseXmlTree(pkg.text(part) ?? ''), 'sldLayout')?.attributes['type'] ?? ''; if (!found.has(type)) found.set(type, part) }
  const first = parts[0]
  if (!first) throw new Error('the template has no slide layouts')
  const content = found.get('obj') ?? found.get('tx') ?? found.get('titleOnly') ?? first
  const body = boxOf(holder(shapesOf(content, 'sldLayout'), (type, index) => index === '1' && (type === 'obj' || type === 'body'))) ?? boxOf(holder(shapesOf(master, 'sldMaster'), type => type === 'body'))
  if (!keep) for (const relation of pkg.relationsOf(PRESENTATION).filter(r => r.type.endsWith('/slide'))) {
    for (const owned of pkg.relationsOf(relation.target).filter(r => !r.external && /\/(?:notesSlide|chart|comments|package|tags|vmlDrawing)$/u.test(r.type))) pkg.remove(owned.target)
    pkg.remove(relation.target)
  }
  if (!keep) pkg.setRelations(PRESENTATION, pkg.relationsOf(PRESENTATION).filter(r => !r.type.endsWith('/slide')))
  return {
    width, height, own: false, body: body ?? { x: width * 0.05, y: height * 0.23, w: width * 0.9, h: height * 0.67 },
    layouts: { title: found.get('title') ?? first, section: found.get('secHead') ?? found.get('title') ?? first, content, plain: found.get('titleOnly') ?? content },
  }
}

function themeXml(options: DeckOptions): string {
  const font = xmlText(options.font), color = (name: string, value: string): string => `<a:${name}><a:srgbClr val="${value}"/></a:${name}>`, solid = '<a:solidFill><a:schemeClr val="phClr"/></a:solidFill>'
  const accents = [options.accent, ...SERIES]
  return `<a:theme xmlns:a="${DRAWING_NS}" name="Xerxes"><a:themeElements><a:clrScheme name="Xerxes">${color('dk1', '22272E')}${color('lt1', 'FFFFFF')}${color('dk2', tint(options.accent, -0.35))}${color('lt2', tint(options.accent, 0.92))}${accents.map((c, i) => color(`accent${i + 1}`, c)).join('')}${color('hlink', '0563C1')}${color('folHlink', '6B4E9B')}</a:clrScheme><a:fontScheme name="Xerxes"><a:majorFont><a:latin typeface="${font}"/><a:ea typeface=""/><a:cs typeface=""/></a:majorFont><a:minorFont><a:latin typeface="${font}"/><a:ea typeface=""/><a:cs typeface=""/></a:minorFont></a:fontScheme><a:fmtScheme name="Xerxes"><a:fillStyleLst>${solid.repeat(3)}</a:fillStyleLst><a:lnStyleLst>${`<a:ln w="9525">${solid}</a:ln>`.repeat(3)}</a:lnStyleLst><a:effectStyleLst>${'<a:effectStyle><a:effectLst/></a:effectStyle>'.repeat(3)}</a:effectStyleLst><a:bgFillStyleLst>${solid.repeat(3)}</a:bgFillStyleLst></a:fmtScheme></a:themeElements></a:theme>`
}

const TITLE_BOX: Box = { x: 0.6 * IN, y: 0.45 * IN, w: WIDTH - 1.2 * IN, h: 0.95 * IN }, BODY_BOX: Box = { x: 0.6 * IN, y: 1.55 * IN, w: WIDTH - 1.2 * IN, h: 5.15 * IN }

function makeStage(pkg: OoxmlPackage, options: DeckOptions): Stage {
  const holder = (id: number, name: string, ph: string, box: Box | undefined, body: string, style: string, prompt: string): string =>
    `<p:sp><p:nvSpPr><p:cNvPr id="${id}" name="${name}"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr><p:ph ${ph}/></p:nvPr></p:nvSpPr><p:spPr>${box ? `${place(box)}<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>` : ''}</p:spPr><p:txBody><a:bodyPr${body}/><a:lstStyle>${style}</a:lstStyle><a:p>${prompt}</a:p></p:txBody></p:sp>`
  const say = (text: string): string => `<a:r><a:rPr lang="en-US"/><a:t>${text}</a:t></a:r>`, number = '<a:fld id="{B6F15528-21DE-4FAA-801E-634DDDAF4B2B}" type="slidenum"><a:rPr lang="en-US"/><a:t>‹#›</a:t></a:fld>'
  const small = (align: string): string => `<a:lvl1pPr algn="${align}"><a:defRPr sz="1000"><a:solidFill>${MUTED}</a:solidFill></a:defRPr></a:lvl1pPr>`
  const feet = (placed: boolean): string => holder(8, 'Footer', 'type="ftr" sz="quarter" idx="11"', placed ? { x: 0.6 * IN, y: 6.95 * IN, w: 8 * IN, h: 0.3 * IN } : undefined, placed ? ' lIns="0" anchor="ctr"' : '', placed ? small('l') : '', '<a:endParaRPr lang="en-US"/>')
    + holder(9, 'Slide Number', 'type="sldNum" sz="quarter" idx="12"', placed ? { x: WIDTH - 1.6 * IN, y: 6.95 * IN, w: IN, h: 0.3 * IN } : undefined, placed ? ' rIns="0" anchor="ctr"' : '', placed ? small('r') : '', number)
  const level = (n: number, size: number): string => `<a:lvl${n}pPr marL="${Math.round((0.25 + 0.25 * (n - 1)) * IN)}" indent="-${Math.round(0.25 * IN)}" algn="l" defTabSz="914400" rtl="0" eaLnBrk="1" latinLnBrk="0" hangingPunct="1"><a:spcBef><a:spcPts val="0"/></a:spcBef><a:spcAft><a:spcPts val="800"/></a:spcAft><a:buFont typeface="Arial"/><a:buChar char="${n === 1 ? '•' : '–'}"/><a:defRPr sz="${size}" kern="1200"><a:solidFill>${INK}</a:solidFill><a:latin typeface="+mn-lt"/><a:ea typeface="+mn-ea"/><a:cs typeface="+mn-cs"/></a:defRPr></a:lvl${n}pPr>`
  const plain = (n: number): string => `<a:lvl${n}pPr marL="${(n - 1) * 457_200}" algn="l" defTabSz="914400" rtl="0" eaLnBrk="1" latinLnBrk="0" hangingPunct="1"><a:defRPr sz="1800" kern="1200"><a:solidFill>${INK}</a:solidFill><a:latin typeface="+mn-lt"/><a:ea typeface="+mn-ea"/><a:cs typeface="+mn-cs"/></a:defRPr></a:lvl${n}pPr>`
  const cover = (size: number, sub: number): readonly [string, string] => [
    `<a:lvl1pPr algn="l"><a:defRPr sz="${size}" b="1"><a:solidFill><a:schemeClr val="bg1"/></a:solidFill></a:defRPr></a:lvl1pPr>`,
    `<a:lvl1pPr marL="0" indent="0" algn="l"><a:buNone/><a:defRPr sz="${sub}"><a:solidFill><a:schemeClr val="bg1"><a:lumMod val="85000"/></a:schemeClr></a:solidFill></a:defRPr></a:lvl1pPr>`,
  ]
  const dark = '<p:bg><p:bgPr><a:solidFill><a:schemeClr val="tx2"/></a:solidFill><a:effectLst/></p:bgPr></p:bg>', [bigTitle, bigSub] = cover(4400, 2000), [midTitle, midSub] = cover(3600, 1800)
  const layouts = [
    ['title', 'Title Slide', dark, holder(2, 'Title', 'type="ctrTitle"', { x: 0.9 * IN, y: 1.5 * IN, w: 10.6 * IN, h: 2.6 * IN }, ' lIns="0" anchor="b"', bigTitle, say('Title')) + holder(3, 'Subtitle', 'type="subTitle" idx="1"', { x: 0.9 * IN, y: 4.35 * IN, w: 10.6 * IN, h: 1.4 * IN }, ' lIns="0"', bigSub, say('Subtitle'))],
    ['secHead', 'Section Header', dark, holder(2, 'Title', 'type="title"', { x: 0.9 * IN, y: 2.2 * IN, w: 10.6 * IN, h: 1.9 * IN }, ' lIns="0" anchor="b"', midTitle, say('Section')) + holder(3, 'Text', 'type="body" idx="1"', { x: 0.9 * IN, y: 4.3 * IN, w: 10.6 * IN, h: 1.2 * IN }, ' lIns="0"', midSub, say('Text'))],
    ['obj', 'Title and Content', '', holder(2, 'Title', 'type="title"', undefined, '', '', say('Title')) + holder(3, 'Content', 'idx="1"', undefined, '', '', say('Text')) + feet(false)],
    ['titleOnly', 'Title Only', '', holder(2, 'Title', 'type="title"', undefined, '', '', say('Title')) + feet(false)],
  ] as const
  const names = layouts.map(([type, name, background, shapes], i) => {
    const part = `ppt/slideLayouts/slideLayout${i + 1}.xml`
    pkg.xml(part, `<p:sldLayout ${NAMESPACES} type="${type}" preserve="1"><p:cSld name="${name}">${background}${tree(shapes)}</p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sldLayout>`, `${PML_TYPE}.slideLayout+xml`)
    pkg.relate(part, 'slideMaster', MASTER)
    return part
  })
  pkg.xml(MASTER, `<p:sldMaster ${NAMESPACES}><p:cSld><p:bg><p:bgPr><a:solidFill><a:schemeClr val="bg1"/></a:solidFill><a:effectLst/></p:bgPr></p:bg>${tree(holder(2, 'Title', 'type="title"', TITLE_BOX, ' vert="horz" lIns="0" tIns="0" rIns="0" bIns="0" rtlCol="0" anchor="t"', '', say('Title')) + holder(3, 'Text', 'type="body" idx="1"', BODY_BOX, ' vert="horz" lIns="0" tIns="0" rIns="0" bIns="0" rtlCol="0"', '', say('Text')) + feet(true))}</p:cSld><p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/><p:sldLayoutIdLst>${names.map((part, i) => `<p:sldLayoutId id="${2_147_483_649 + i}" r:id="${pkg.relate(MASTER, 'slideLayout', part)}"/>`).join('')}</p:sldLayoutIdLst><p:txStyles><p:titleStyle><a:lvl1pPr algn="l" defTabSz="914400" rtl="0" eaLnBrk="1" latinLnBrk="0" hangingPunct="1"><a:lnSpc><a:spcPct val="95000"/></a:lnSpc><a:spcBef><a:spcPct val="0"/></a:spcBef><a:buNone/><a:defRPr sz="2600" b="1" kern="1200"><a:solidFill><a:schemeClr val="tx2"/></a:solidFill><a:latin typeface="+mj-lt"/><a:ea typeface="+mj-ea"/><a:cs typeface="+mj-cs"/></a:defRPr></a:lvl1pPr></p:titleStyle><p:bodyStyle>${[2000, 1800, 1600, 1600, 1600, 1600, 1600, 1600, 1600].map((s, i) => level(i + 1, s)).join('')}</p:bodyStyle><p:otherStyle>${Array.from({ length: 9 }, (_, i) => plain(i + 1)).join('')}</p:otherStyle></p:txStyles></p:sldMaster>`, `${PML_TYPE}.slideMaster+xml`)
  pkg.xml('ppt/theme/theme1.xml', themeXml(options), THEME_TYPE)
  pkg.relate(MASTER, 'theme', 'ppt/theme/theme1.xml')
  pkg.relate(PRESENTATION, 'slideMaster', MASTER)
  pkg.relate(PRESENTATION, 'theme', 'ppt/theme/theme1.xml')
  return { width: WIDTH, height: HEIGHT, own: true, body: BODY_BOX, layouts: { title: names[0]!, section: names[1]!, content: names[2]!, plain: names[3]! } }
}
