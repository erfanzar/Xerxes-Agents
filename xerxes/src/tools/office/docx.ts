// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { inlineText, isNumericColumn, type Align, type Block, type Cell, type Inline } from './blocks.js'
import { addCoreProperties, DRAWING_NS, OoxmlPackage, PICTURE_TYPES, REL_NS, tint, xmlText, type PictureInfo } from './package.js'

export const WORD_NS = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
const WORD_TYPE = 'application/vnd.openxmlformats-officedocument.wordprocessingml', NAMESPACES = `xmlns:w="${WORD_NS}" xmlns:r="${REL_NS}" xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"`
const DOCUMENT = 'word/document.xml', TWIPS = 1440, EMU_PER_TWIP = 635, EMU_PER_PIXEL = 9525
const LIST_INDENT = 360, MAX_LEVEL = 8

export interface DocxOptions {
  readonly title: string; readonly author: string
  /** Show the title at the top. Off when the text already starts with its own title. */
  readonly showTitle: boolean; readonly subtitle?: string
  readonly header?: string; readonly footer?: string; readonly pageNumbers: boolean
  readonly pageSize: 'letter' | 'a4' | 'legal'; readonly landscape: boolean; readonly margin: number
  readonly font: string; readonly accent: string; readonly now: Date
}

export const WORD_PAGES: Readonly<Record<DocxOptions['pageSize'], readonly [number, number]>> = { letter: [12240, 15840], a4: [11906, 16838], legal: [12240, 20160] }

interface Context {
  readonly pkg: OoxmlPackage; readonly pictures: ReadonlyMap<string, PictureInfo>; readonly width: number; readonly height: number; readonly accent: string
  /** One numbered list per entry, so every list starts at its own number. */
  readonly numbered: { level: number; start: number }[]
  drawings: number
}
interface Place { readonly level: number; readonly quote: boolean; readonly indent: number }
const TOP: Place = { level: 0, quote: false, indent: 0 }

/** Build a Word file. Text styles are named Word styles, so its outline, contents list and style menu work. */
export function buildDocx(blocks: readonly Block[], pictures: ReadonlyMap<string, PictureInfo>, options: DocxOptions): Uint8Array {
  const pkg = new OoxmlPackage(), [w, h] = WORD_PAGES[options.pageSize], [pageWidth, pageHeight] = options.landscape ? [h, w] : [w, h]
  const context: Context = { pkg, pictures, width: pageWidth - 2 * options.margin, height: pageHeight - 2 * options.margin, accent: options.accent, numbered: [], drawings: 0 }
  pkg.relate('', 'officeDocument', DOCUMENT)
  const body = [
    ...(options.showTitle ? [paragraph([{ text: options.title }], context, '<w:pStyle w:val="Title"/>')] : []),
    ...(options.subtitle ? [paragraph([{ text: options.subtitle }], context, '<w:pStyle w:val="Subtitle"/>')] : []),
    blocksXml(blocks, context, TOP),
  ].join('')
  const edges: string[] = []
  const edge = (kind: 'header' | 'footer', content: string): void => {
    const part = `word/${kind}1.xml`
    pkg.xml(part, `<w:${kind === 'header' ? 'hdr' : 'ftr'} ${NAMESPACES}>${content}</w:${kind === 'header' ? 'hdr' : 'ftr'}>`, `${WORD_TYPE}.${kind}+xml`)
    edges.push(`<w:${kind}Reference w:type="default" r:id="${pkg.relate(DOCUMENT, kind, part)}"/>`)
  }
  if (options.header) edge('header', `<w:p><w:pPr><w:pStyle w:val="Header"/></w:pPr>${run({ text: options.header })}</w:p>`)
  if (options.footer || options.pageNumbers) {
    const right = options.pageNumbers ? `<w:r><w:tab/></w:r>${run({ text: 'Page ' })}${field('PAGE')}${run({ text: ' of ' })}${field('NUMPAGES')}` : ''
    edge('footer', `<w:p><w:pPr><w:pStyle w:val="Footer"/><w:tabs><w:tab w:val="right" w:pos="${context.width}"/></w:tabs></w:pPr>${options.footer ? run({ text: options.footer }) : ''}${right}</w:p>`)
  }
  const m = options.margin
  pkg.xml(DOCUMENT, `<w:document ${NAMESPACES}><w:body>${body}<w:sectPr>${edges.join('')}<w:pgSz w:w="${pageWidth}" w:h="${pageHeight}"${options.landscape ? ' w:orient="landscape"' : ''}/><w:pgMar w:top="${m}" w:right="${m}" w:bottom="${m}" w:left="${m}" w:header="${Math.round(m / 2)}" w:footer="${Math.round(m / 2)}" w:gutter="0"/></w:sectPr></w:body></w:document>`, `${WORD_TYPE}.document.main+xml`)
  pkg.xml('word/styles.xml', stylesXml(options), `${WORD_TYPE}.styles+xml`)
  pkg.relate(DOCUMENT, 'styles', 'word/styles.xml')
  pkg.xml('word/numbering.xml', numberingXml(context.numbered), `${WORD_TYPE}.numbering+xml`)
  pkg.relate(DOCUMENT, 'numbering', 'word/numbering.xml')
  pkg.xml('word/settings.xml', `<w:settings xmlns:w="${WORD_NS}"><w:zoom w:percent="100"/><w:defaultTabStop w:val="720"/><w:characterSpacingControl w:val="doNotCompress"/><w:compat><w:compatSetting w:name="compatibilityMode" w:uri="http://schemas.microsoft.com/office/word" w:val="15"/></w:compat></w:settings>`, `${WORD_TYPE}.settings+xml`)
  pkg.relate(DOCUMENT, 'settings', 'word/settings.xml')
  addCoreProperties(pkg, options.title, options.author, options.now)
  return pkg.bytes()
}

function blocksXml(blocks: readonly Block[], context: Context, place: Place): string {
  return blocks.map((block, i) => {
    switch (block.kind) {
      case 'heading': return paragraph(block.inlines, context, `<w:pStyle w:val="Heading${Math.min(block.level, 4)}"/>`)
      case 'paragraph': return paragraph(block.inlines, context, `${place.quote ? '<w:pStyle w:val="Quote"/>' : ''}${indent(place)}${block.align && block.align !== 'left' ? `<w:jc w:val="${block.align}"/>` : ''}`)
      case 'quote': return blocksXml(block.blocks, context, { ...place, quote: true })
      case 'list': return listXml(block, context, place)
      case 'table': return tableXml(block.header, block.rows, context) + (blocks[i + 1] === undefined || blocks[i + 1]!.kind === 'table' ? '<w:p><w:pPr><w:spacing w:after="0"/></w:pPr></w:p>' : '<w:p><w:pPr><w:spacing w:before="0" w:after="60" w:line="120" w:lineRule="exact"/></w:pPr></w:p>')
      case 'code': return block.text.split('\n').map(line => `<w:p><w:pPr><w:pStyle w:val="Code"/>${indent(place)}</w:pPr>${textRun('', line)}</w:p>`).join('')
      case 'image': return imageXml(block.src, block.alt, context, place)
      case 'rule': return `<w:p><w:pPr><w:pBdr><w:bottom w:val="single" w:sz="6" w:space="1" w:color="BFBFBF"/></w:pBdr><w:spacing w:before="60" w:after="180"/></w:pPr></w:p>`
      case 'pageBreak': return '<w:p><w:r><w:br w:type="page"/></w:r></w:p>'
    }
  }).join('')
}

const indent = (place: Place): string => place.indent ? `<w:ind w:left="${place.indent}"/>` : ''

function listXml(list: Extract<Block, { kind: 'list' }>, context: Context, place: Place): string {
  const level = Math.min(place.level, MAX_LEVEL)
  let id = 1
  if (list.ordered) { context.numbered.push({ level, start: list.start }); id = context.numbered.length + 1 }
  const inner: Place = { ...place, level: level + 1, indent: LIST_INDENT * 2 + level * LIST_INDENT }
  return list.items.map(item => {
    const [first, ...rest] = item, lead = first?.kind === 'paragraph' ? first.inlines : []
    const line = paragraph(lead, context, `<w:pStyle w:val="ListParagraph"/><w:numPr><w:ilvl w:val="${level}"/><w:numId w:val="${id}"/></w:numPr>`)
    return line + blocksXml(first?.kind === 'paragraph' ? rest : item, context, inner)
  }).join('')
}

const TABLE_LINES = ['top', 'left', 'bottom', 'right', 'insideH', 'insideV'].map(side => `<w:${side} w:val="single" w:sz="4" w:space="0" w:color="BFBFBF"/>`).join('')
/** How the page is shared between a table's columns, in the unit of `width`. */
export function columnWidths(header: readonly Cell[], rows: readonly (readonly Cell[])[], width: number): number[] {
  const columns = Math.max(header.length, ...rows.map(r => r.length), 1), texts = rows.map(r => r.map(c => inlineText(c.inlines)))
  // A column is as wide as its longest word needs and its typical text deserves.
  const weights = Array.from({ length: columns }, (_, c) => {
    const cells = [inlineText(header[c]?.inlines ?? []), ...texts.map(r => r[c] ?? '')]
    const longest = Math.max(...cells.map(t => t.length)), word = Math.max(...cells.flatMap(t => t.split(/\s+/u)).map(t => t.length))
    return Math.max(6, Math.min(word, 24), Math.min(longest, 60) ** 0.85)
  })
  const sum = weights.reduce((a, b) => a + b, 0)
  return weights.map(v => Math.floor(width * v / sum))
}

function tableXml(header: readonly Cell[], rows: readonly (readonly Cell[])[], context: Context): string {
  const widths = columnWidths(header, rows, context.width), columns = widths.length, texts = rows.map(r => r.map(c => inlineText(c.inlines)))
  const aligns = Array.from({ length: columns }, (_, c): Align => header[c]?.align ?? rows[0]?.[c]?.align ?? (isNumericColumn(texts, c) ? 'right' : 'left'))
  const cellXml = (cell: Cell | undefined, c: number, head: boolean): string =>
    `<w:tc><w:tcPr><w:tcW w:w="${widths[c]}" w:type="dxa"/>${head ? `<w:shd w:val="clear" w:color="auto" w:fill="${tint(context.accent, 0.88)}"/>` : ''}<w:vAlign w:val="${head ? 'bottom' : 'top'}"/></w:tcPr>${
      paragraph(head ? (cell?.inlines ?? []).map(i => ({ ...i, bold: true })) : cell?.inlines ?? [], context, `<w:pStyle w:val="TableText"/>${head ? '<w:keepNext/>' : ''}${aligns[c] === 'left' ? '' : `<w:jc w:val="${aligns[c]}"/>`}`)}</w:tc>`
  const rowXml = (cells: readonly Cell[], head: boolean): string =>
    `<w:tr><w:trPr><w:cantSplit/>${head ? '<w:tblHeader/>' : ''}</w:trPr>${Array.from({ length: columns }, (_, c) => cellXml(cells[c], c, head)).join('')}</w:tr>`
  return `<w:tbl><w:tblPr><w:tblStyle w:val="TableGrid"/><w:tblW w:w="${widths.reduce((a, b) => a + b, 0)}" w:type="dxa"/><w:tblBorders>${TABLE_LINES}</w:tblBorders><w:tblLayout w:type="fixed"/><w:tblLook w:val="0420" w:firstRow="1" w:lastRow="0" w:firstColumn="0" w:lastColumn="0" w:noHBand="0" w:noVBand="1"/></w:tblPr><w:tblGrid>${widths.map(v => `<w:gridCol w:w="${v}"/>`).join('')}</w:tblGrid>${header.length ? rowXml(header, true) : ''}${rows.map(r => rowXml(r, false)).join('')}</w:tbl>`
}

function imageXml(src: string, alt: string, context: Context, place: Place): string {
  const picture = context.pictures.get(src)
  if (!picture) return alt ? paragraph([{ text: `[Picture: ${alt}]`, italic: true }], context, indent(place)) : ''
  const id = ++context.drawings, part = `word/media/image${[...context.pictures.keys()].indexOf(src) + 1}.${picture.extension}`
  if (!context.pkg.has(part)) context.pkg.binary(part, picture.bytes, PICTURE_TYPES[picture.extension])
  const scale = Math.min(1, (context.width - place.indent) * EMU_PER_TWIP / (picture.width * EMU_PER_PIXEL), context.height * 0.8 * EMU_PER_TWIP / (picture.height * EMU_PER_PIXEL))
  const cx = Math.max(1, Math.round(picture.width * EMU_PER_PIXEL * scale)), cy = Math.max(1, Math.round(picture.height * EMU_PER_PIXEL * scale)), name = xmlText(alt || `Picture ${id}`)
  return `<w:p><w:pPr>${indent(place)}<w:jc w:val="center"/></w:pPr><w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="${cx}" cy="${cy}"/><wp:docPr id="${id}" name="Picture ${id}" descr="${name}"/><wp:cNvGraphicFramePr><a:graphicFrameLocks xmlns:a="${DRAWING_NS}" noChangeAspect="1"/></wp:cNvGraphicFramePr><a:graphic xmlns:a="${DRAWING_NS}"><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:nvPicPr><pic:cNvPr id="${id}" name="Picture ${id}" descr="${name}"/><pic:cNvPicPr/></pic:nvPicPr><pic:blipFill><a:blip r:embed="${context.pkg.relate(DOCUMENT, 'image', part)}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill><pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="${cx}" cy="${cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>`
}

function paragraph(inlines: readonly Inline[], context: Context, properties: string): string {
  const parts = inlines.map(item => item.link === undefined ? run(item) : `<w:hyperlink r:id="${context.pkg.relate(DOCUMENT, 'hyperlink', item.link, true)}" w:history="1">${run(item)}</w:hyperlink>`)
  return `<w:p>${properties ? `<w:pPr>${properties}</w:pPr>` : ''}${parts.join('')}</w:p>`
}

/** Text of a run, with tabs and line breaks as Word stores them. */
export function textRun(properties: string, text: string): string {
  const pieces = text.split(/(\t|\n)/u).filter(Boolean).map(t => t === '\t' ? '<w:tab/>' : t === '\n' ? '<w:br/>' : `<w:t xml:space="preserve">${xmlText(t)}</w:t>`)
  return pieces.length ? `<w:r>${properties ? `<w:rPr>${properties}</w:rPr>` : ''}${pieces.join('')}</w:r>` : ''
}

function run(item: Inline): string {
  if (item.lineBreak) return '<w:r><w:br/></w:r>'
  const properties = [
    item.link ? '<w:rStyle w:val="Hyperlink"/>' : item.code ? '<w:rStyle w:val="CodeText"/>' : '', item.bold ? '<w:b/>' : '', item.italic ? '<w:i/>' : '',
    item.strike ? '<w:strike/>' : '', item.underline ? '<w:u w:val="single"/>' : '', item.raised ? `<w:vertAlign w:val="${item.raised}"/>` : '',
  ].join('')
  return textRun(properties, item.text)
}

const field = (name: string): string =>
  `<w:r><w:fldChar w:fldCharType="begin"/></w:r><w:r><w:instrText xml:space="preserve"> ${name} </w:instrText></w:r><w:r><w:fldChar w:fldCharType="separate"/></w:r><w:r><w:t>1</w:t></w:r><w:r><w:fldChar w:fldCharType="end"/></w:r>`

function numberingXml(numbered: readonly { level: number; start: number }[]): string {
  const levels = (format: (level: number) => string): string => Array.from({ length: MAX_LEVEL + 1 }, (_, l) =>
    `<w:lvl w:ilvl="${l}"><w:start w:val="1"/>${format(l)}<w:lvlJc w:val="left"/><w:pPr><w:ind w:left="${LIST_INDENT * 2 + l * LIST_INDENT}" w:hanging="${LIST_INDENT}"/></w:pPr></w:lvl>`).join('')
  const bullets = ['•', '◦', '▪'], numbers = ['decimal', 'lowerLetter', 'lowerRoman']
  return `<w:numbering xmlns:w="${WORD_NS}"><w:abstractNum w:abstractNumId="0"><w:multiLevelType w:val="hybridMultilevel"/>${levels(l => `<w:numFmt w:val="bullet"/><w:lvlText w:val="${bullets[l % 3]}"/>`)}</w:abstractNum><w:abstractNum w:abstractNumId="1"><w:multiLevelType w:val="multilevel"/>${levels(l => `<w:numFmt w:val="${numbers[l % 3]}"/><w:lvlText w:val="%${l + 1}."/>`)}</w:abstractNum><w:num w:numId="1"><w:abstractNumId w:val="0"/></w:num>${
    numbered.map((n, i) => `<w:num w:numId="${i + 2}"><w:abstractNumId w:val="1"/><w:lvlOverride w:ilvl="${n.level}"><w:startOverride w:val="${n.start}"/></w:lvlOverride></w:num>`).join('')}</w:numbering>`
}

function stylesXml(options: DocxOptions): string {
  const font = xmlText(options.font), dark = tint(options.accent, -0.15), page = WORD_PAGES[options.pageSize][options.landscape ? 1 : 0] - 2 * options.margin
  const style = (id: string, name: string, paragraphXml: string, runXml: string, extra = '<w:qFormat/>', next = 'Normal'): string =>
    `<w:style w:type="paragraph" w:styleId="${id}"><w:name w:val="${name}"/><w:basedOn w:val="Normal"/><w:next w:val="${next}"/>${extra}<w:pPr>${paragraphXml}</w:pPr><w:rPr>${runXml}</w:rPr></w:style>`
  // Some readers skip the document defaults, so the everyday style names the font as well.
  const typeface = `<w:rPr><w:rFonts w:ascii="${font}" w:hAnsi="${font}" w:eastAsia="${font}" w:cs="${font}"/><w:sz w:val="22"/><w:szCs w:val="22"/></w:rPr>`
  const heading = (level: number, before: number, after: number, size: number, more = ''): string =>
    style(`Heading${level}`, `heading ${level}`, `<w:keepNext/><w:keepLines/><w:spacing w:before="${before}" w:after="${after}" w:line="252" w:lineRule="auto"/><w:outlineLvl w:val="${level - 1}"/>`, `<w:b/>${more}<w:color w:val="${level < 3 ? options.accent : dark}"/><w:sz w:val="${size}"/><w:szCs w:val="${size}"/>`)
  return `<w:styles xmlns:w="${WORD_NS}"><w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="${font}" w:hAnsi="${font}" w:eastAsia="${font}" w:cs="${font}"/><w:sz w:val="22"/><w:szCs w:val="22"/><w:lang w:val="en-US"/></w:rPr></w:rPrDefault><w:pPrDefault><w:pPr><w:spacing w:after="140" w:line="271" w:lineRule="auto"/></w:pPr></w:pPrDefault></w:docDefaults>${[
    `<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:qFormat/>${typeface}</w:style>`,
    '<w:style w:type="character" w:default="1" w:styleId="DefaultParagraphFont"><w:name w:val="Default Paragraph Font"/><w:uiPriority w:val="1"/><w:semiHidden/></w:style>',
    '<w:style w:type="table" w:default="1" w:styleId="TableNormal"><w:name w:val="Normal Table"/><w:uiPriority w:val="99"/><w:semiHidden/><w:tblPr><w:tblInd w:w="0" w:type="dxa"/><w:tblCellMar><w:top w:w="0" w:type="dxa"/><w:left w:w="108" w:type="dxa"/><w:bottom w:w="0" w:type="dxa"/><w:right w:w="108" w:type="dxa"/></w:tblCellMar></w:tblPr></w:style>',
    `<w:style w:type="table" w:styleId="TableGrid"><w:name w:val="Table Grid"/><w:basedOn w:val="TableNormal"/><w:tblPr><w:tblBorders>${TABLE_LINES}</w:tblBorders><w:tblCellMar><w:top w:w="60" w:type="dxa"/><w:left w:w="108" w:type="dxa"/><w:bottom w:w="60" w:type="dxa"/><w:right w:w="108" w:type="dxa"/></w:tblCellMar></w:tblPr></w:style>`,
    style('Title', 'Title', '<w:keepNext/><w:spacing w:before="0" w:after="120" w:line="240" w:lineRule="auto"/><w:contextualSpacing/>', `<w:b/><w:color w:val="${options.accent}"/><w:sz w:val="48"/><w:szCs w:val="48"/>`),
    style('Subtitle', 'Subtitle', '<w:spacing w:before="0" w:after="320"/>', '<w:color w:val="595959"/><w:sz w:val="26"/><w:szCs w:val="26"/>'),
    heading(1, 360, 120, 32), heading(2, 280, 80, 26), heading(3, 220, 60, 23), heading(4, 200, 40, 22, '<w:i/>'),
    style('ListParagraph', 'List Paragraph', '<w:spacing w:after="70"/>', '', '<w:qFormat/>', 'ListParagraph'),
    style('Quote', 'Quote', `<w:pBdr><w:left w:val="single" w:sz="18" w:space="10" w:color="${tint(options.accent, 0.5)}"/></w:pBdr><w:ind w:left="360" w:right="360"/>`, '<w:i/><w:color w:val="404040"/>'),
    style('Code', 'Code', '<w:shd w:val="clear" w:color="auto" w:fill="F4F4F4"/><w:spacing w:after="0" w:line="240" w:lineRule="auto"/>', '<w:rFonts w:ascii="Courier New" w:hAnsi="Courier New" w:cs="Courier New"/><w:sz w:val="19"/><w:szCs w:val="19"/>', '<w:qFormat/>', 'Code'),
    style('TableText', 'Table Text', '<w:spacing w:after="0" w:line="252" w:lineRule="auto"/>', '<w:sz w:val="20"/><w:szCs w:val="20"/>', '<w:qFormat/>', 'TableText'),
    style('Header', 'header', `<w:tabs><w:tab w:val="right" w:pos="${page}"/></w:tabs><w:spacing w:after="0"/>`, '<w:color w:val="595959"/><w:sz w:val="18"/><w:szCs w:val="18"/>', '', 'Header'),
    style('Footer', 'footer', `<w:tabs><w:tab w:val="right" w:pos="${page}"/></w:tabs><w:spacing w:after="0"/>`, '<w:color w:val="595959"/><w:sz w:val="18"/><w:szCs w:val="18"/>', '', 'Footer'),
    '<w:style w:type="character" w:styleId="Hyperlink"><w:name w:val="Hyperlink"/><w:rPr><w:color w:val="0563C1"/><w:u w:val="single"/></w:rPr></w:style>',
    '<w:style w:type="character" w:customStyle="1" w:styleId="CodeText"><w:name w:val="Code Text"/><w:rPr><w:rFonts w:ascii="Courier New" w:hAnsi="Courier New" w:cs="Courier New"/><w:shd w:val="clear" w:color="auto" w:fill="F4F4F4"/></w:rPr></w:style>',
  ].join('')}</w:styles>`
}
