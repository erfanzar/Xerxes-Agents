// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { useCallback, useEffect, useMemo, useState, type ReactElement, type ReactNode } from 'react'
import { ImageThumbnail } from './ImageView.js'
import { desktopError, record, text, type RpcRecord } from './desktopRpc.js'
import { isVscodeHost } from './host.js'
import { isMacPlatform, localMachineLabel } from './runModeView.js'
import { WidgetFrame } from './WidgetFrame.js'
import { PaperView, SlidesView } from './SlidesView.js'
import { PREVIEW_IMAGE_SCRIPT, previewImageRequests, readPreviewImages } from './filePreviewImages.js'

export const PREVIEW_KINDS = ['table', 'image', 'pdf', 'sheet', 'document', 'html', 'slides', 'page'] as const
type RequestKind = (typeof PREVIEW_KINDS)[number]
export type RenderedView = 'markdown' | 'table' | 'image' | 'html'
export interface PreviewText { readonly path: string; readonly content: string; readonly version: string | null; readonly truncated: boolean }
export interface DocumentRun { readonly text: string; readonly bold?: boolean; readonly italic?: boolean; readonly underline?: boolean }
export type DocumentBlock = { readonly type: 'heading'; readonly level: number; readonly text: string } | { readonly type: 'paragraph'; readonly runs: readonly DocumentRun[] } | { readonly type: 'list_item'; readonly ordered: boolean; readonly level: number; readonly marker: string; readonly runs: readonly DocumentRun[] } | { readonly type: 'table'; readonly rows: readonly (readonly string[])[] }
export type RichPreview =
  | { readonly kind: 'table'; readonly path: string; readonly header: readonly string[]; readonly rows: readonly (readonly string[])[]; readonly totalRows: number; readonly totalColumns: number; readonly truncated: boolean; readonly encoding: string }
  | { readonly kind: 'sheet'; readonly path: string; readonly sheets: readonly { readonly name: string; readonly hidden: boolean }[]; readonly sheet: number; readonly rows: readonly (readonly string[])[]; readonly totalRows: number; readonly totalColumns: number; readonly truncated: boolean; readonly notice: string }
  | { readonly kind: 'document'; readonly path: string; readonly blocks: readonly DocumentBlock[]; readonly truncated: boolean; readonly note?: string }
  | { readonly kind: 'page'; readonly path: string; readonly width: number; readonly css: string; readonly html: string; readonly images: Readonly<Record<string, string>> }
  | { readonly kind: 'slides'; readonly path: string; readonly width: number; readonly height: number; readonly css: string; readonly slides: readonly string[]; readonly images: Readonly<Record<string, string>>; readonly totalSlides: number }
  | { readonly kind: 'image'; readonly path: string; readonly mediaType: string; readonly data: string }
  | { readonly kind: 'pdf'; readonly path: string; readonly data: string } | { readonly kind: 'html'; readonly path: string; readonly content: string }
  | { readonly kind: 'unavailable'; readonly path: string; readonly reason: string; readonly message: string }
export interface PreviewReply { readonly file?: PreviewText; readonly rich?: RichPreview }

export const renderedViewOf = (path: string): RenderedView | undefined => /\.(md|mdx|markdown)$/i.test(path) ? 'markdown' : /\.(csv|tsv|tab)$/i.test(path) ? 'table' : /\.svg$/i.test(path) ? 'image' : /\.(html?|xhtml)$/i.test(path) ? 'html' : undefined
export const requestKinds = (path: string, source: boolean): RequestKind[] => { const view = renderedViewOf(path); return source && view && view !== 'markdown' ? PREVIEW_KINDS.filter(k => k !== view) : [...PREVIEW_KINDS] }
const strings = (v: unknown): string[] => Array.isArray(v) ? v.map(c => typeof c === 'string' ? c : String(c ?? '')) : []
const grid = (v: unknown): string[][] => Array.isArray(v) ? v.map(strings) : []
const count = (v: unknown, fb = 0): number => typeof v === 'number' && Number.isFinite(v) && v >= 0 ? v : fb
const fileName = (path: string): string => path.split('/').filter(Boolean).at(-1) ?? path
const isAbsoluteFilePath = (path: string): boolean => path.startsWith('/') || /^[A-Za-z]:[\\/]/.test(path)
const runsOf = (v: unknown): DocumentRun[] => Array.isArray(v) ? v.flatMap(item => {
  if (!item || typeof item !== 'object') return []
  const r = item as RpcRecord
  return [{ text: text(r.text), ...(r.bold === true ? { bold: true } : {}), ...(r.italic === true ? { italic: true } : {}), ...(r.underline === true ? { underline: true } : {}) }]
}) : []
const blocksOf = (v: unknown): DocumentBlock[] => Array.isArray(v) ? v.flatMap((item): DocumentBlock[] => {
  if (!item || typeof item !== 'object') return []
  const b = item as RpcRecord
  return b.type === 'heading' ? [{ type: 'heading', level: Math.min(6, Math.max(1, count(b.level, 1))), text: text(b.text) }]
    : b.type === 'paragraph' ? [{ type: 'paragraph', runs: runsOf(b.runs) }]
    : b.type === 'list_item' ? [{ type: 'list_item', ordered: b.ordered === true, level: Math.min(8, count(b.level)), marker: text(b.marker), runs: runsOf(b.runs) }]
    : b.type === 'table' ? [{ type: 'table', rows: grid(b.rows) }] : []
}) : []

const pictures = (v: unknown): Record<string, string> => Object.fromEntries(Object.entries(record(v)).filter((e): e is [string, string] => typeof e[1] === 'string' && /^data:image\/(?:png|jpeg|gif|webp);base64,[A-Za-z0-9+/=]+$/.test(e[1])))

export function previewReplyOf(path: string, value: unknown): PreviewReply {
  const reply = record(value)
  if (reply.ok === false) {
    if (typeof reply.reason === 'string') return { rich: { kind: 'unavailable', path, reason: reply.reason, message: text(reply.error) || 'This file cannot be previewed.' } }
    throw new Error(text(reply.error) || 'The file could not be read.')
  }
  const textFile = (): PreviewText => ({ path, content: text(reply.content), version: typeof reply.version === 'string' ? reply.version : null, truncated: reply.truncated === true })
  switch (reply.kind) {
    case undefined: case 'text': return { file: textFile() }
    case 'html': return { file: textFile(), rich: { kind: 'html', path, content: text(reply.content) } }
    case 'table': return { rich: { kind: 'table', path, header: strings(reply.header), rows: grid(reply.rows), totalRows: count(reply.total_rows), totalColumns: count(reply.total_columns), truncated: reply.truncated === true, encoding: text(reply.encoding) || 'utf-8' } }
    case 'sheet': return { rich: { kind: 'sheet', path, sheets: Array.isArray(reply.sheets) ? reply.sheets.map(item => { const s = record(item); return { name: text(s.name), hidden: s.hidden === true } }) : [], sheet: count(reply.sheet), rows: grid(reply.rows), totalRows: count(reply.total_rows), totalColumns: count(reply.total_columns), truncated: reply.truncated === true, notice: text(reply.notice) } }
    case 'document': return { rich: { kind: 'document', path, blocks: blocksOf(reply.blocks), truncated: reply.truncated === true, ...(text(reply.note) ? { note: text(reply.note) } : {}) } }
    case 'page': {
      const width = count(reply.width), html = text(reply.html)
      if (!html || !width) throw new Error('The runtime sent a document the app cannot show.')
      return { rich: { kind: 'page', path, width, css: text(reply.css), html, images: pictures(reply.images) } }
    }
    case 'slides': {
      const slides = strings(reply.slides), width = count(reply.width), height = count(reply.height)
      if (!slides.length || !width || !height) throw new Error('The runtime sent slides the app cannot show.')
      return { rich: { kind: 'slides', path, width, height, css: text(reply.css), slides, images: pictures(reply.images), totalSlides: Math.max(slides.length, count(reply.total_slides)) } }
    }
    case 'image':
      if (!/^image\/(png|jpeg|gif|webp|svg\+xml)$/.test(text(reply.media_type))) throw new Error('The runtime sent an image type the app does not show.')
      return { rich: { kind: 'image', path, mediaType: text(reply.media_type), data: text(reply.data) } }
    case 'pdf': return { rich: { kind: 'pdf', path, data: text(reply.data) } }
    default: return { rich: { kind: 'unavailable', path, reason: 'unsupported', message: 'Update the app to preview this kind of file.' } }
  }
}

export async function requestPreview(bridge: { call(method: string, params?: RpcRecord): Promise<unknown> }, sessionKey: string, path: string, options: { readonly source: boolean; readonly sheet: number }): Promise<PreviewReply> {
  return previewReplyOf(path, await bridge.call('workspace.filePreview', { path, kinds: requestKinds(path, options.source), ...(options.sheet ? { sheet: options.sheet } : {}), ...(isAbsoluteFilePath(path) ? { allow_global: true } : {}), ...(sessionKey ? { session_key: sessionKey } : {}) }))
}
export function shownNote(shownRows: number, totalRows: number, shownColumns: number, totalColumns: number, cut: boolean): string {
  const parts: string[] = []
  if (shownRows < totalRows) parts.push(`Showing ${shownRows.toLocaleString('en-US')} of ${totalRows.toLocaleString('en-US')} rows`)
  if (shownColumns < totalColumns) parts.push(`${parts.length ? 'first' : 'Showing the first'} ${shownColumns.toLocaleString('en-US')} of ${totalColumns.toLocaleString('en-US')} columns`)
  if (!parts.length && cut) parts.push('Long cells are shortened')
  return parts.join(', ')
}
export function columnName(index: number): string {
  let name = ''
  for (let v = index + 1; v > 0; v = Math.floor((v - 1) / 26)) name = String.fromCharCode(65 + ((v - 1) % 26)) + name
  return name
}

const Note = ({ children }: { children: ReactNode }): ReactElement => <p className="file-preview-note" role="note">{children}</p>
const Unavailable = ({ message, children }: { message: string; children?: ReactNode }): ReactElement => <div className="file-preview-unavailable" role="status"><p>{message}</p>{children}</div>
const GridTable = ({ headers, rows, markNumbers }: { headers: readonly string[]; rows: readonly (readonly string[])[]; markNumbers?: boolean }): ReactElement => <table>
  <thead><tr><th className="file-grid__index" scope="col"><span className="sr-only">Row</span></th>{headers.map((c, i) => <th key={i} scope="col">{c}</th>)}</tr></thead>
  <tbody>{rows.map((row, i) => <tr key={i}><th className="file-grid__index" scope="row">{i + 1}</th>{row.map((cell, j) => <td key={j} className={markNumbers && /^-?[\d,.]+%?$/.test(cell) ? 'is-number' : undefined} title={cell.length > 30 ? cell : undefined}>{cell}</td>)}</tr>)}</tbody>
</table>
const Runs = ({ runs }: { runs: readonly DocumentRun[] }): ReactElement => <>{runs.map((r, i) => { let n: ReactNode = r.text; if (r.underline) n = <u>{n}</u>; if (r.italic) n = <em>{n}</em>; if (r.bold) n = <strong>{n}</strong>; return <span key={i}>{n}</span> })}</>

function TableView({ preview }: { preview: Extract<RichPreview, { kind: 'table' }> }): ReactElement {
  const note = shownNote(preview.rows.length, preview.totalRows, preview.header.length, preview.totalColumns, preview.truncated)
  return <div className="file-grid-view">
    {(note || preview.encoding !== 'utf-8') && <Note>{[note, preview.encoding === 'windows-1252' ? 'Read as Windows-1252 text' : preview.encoding.startsWith('utf-16') ? 'Read as UTF-16 text' : ''].filter(Boolean).join('. ')}</Note>}
    <div className="file-grid" role="region" aria-label={`Table: ${fileName(preview.path)}`} tabIndex={0}>
      <GridTable headers={preview.header} rows={preview.rows} />
      {!preview.rows.length && <p className="file-preview-empty">{preview.header.length ? 'The table has a header row and no data rows.' : 'The file is empty.'}</p>}
    </div>
  </div>
}
function SheetView({ preview, requested, choose }: { preview: Extract<RichPreview, { kind: 'sheet' }>; requested: number; choose: (index: number) => void }): ReactElement {
  const width = preview.rows[0]?.length ?? 0, note = shownNote(preview.rows.length, preview.totalRows, width, preview.totalColumns, preview.truncated), loading = requested !== preview.sheet
  return <div className="file-grid-view">
    {preview.sheets.length > 1 && <div className="file-sheet-tabs" role="tablist" aria-label="Sheets">{preview.sheets.map((s, i) => <button type="button" key={i} role="tab" aria-selected={i === preview.sheet} aria-controls="file-sheet-grid" className={s.hidden ? 'is-hidden' : undefined} title={s.hidden ? `${s.name} (hidden sheet)` : s.name} onClick={() => { if (i !== requested) choose(i) }} onKeyDown={e => { if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return; e.preventDefault(); const next = (i + (e.key === 'ArrowRight' ? 1 : -1) + preview.sheets.length) % preview.sheets.length; e.currentTarget.parentElement?.querySelectorAll<HTMLButtonElement>('[role=tab]')?.[next]?.focus(); choose(next) }}>{s.name}</button>)}</div>}
    {loading && <p className="file-preview-note" role="status">Loading {preview.sheets[requested]?.name ?? 'sheet'}…</p>}
    {!loading && note && <Note>{note}</Note>}
    {preview.notice ? <p className="file-preview-empty" id="file-sheet-grid">{preview.notice}</p> : <div key={preview.sheet} className="file-grid file-grid--sheet" id="file-sheet-grid" role="region" aria-label={`Sheet ${preview.sheets[preview.sheet]?.name ?? ''}`} tabIndex={0} aria-busy={loading}>
      {preview.rows.length ? <GridTable headers={Array.from({ length: width }, (_, i) => columnName(i))} rows={preview.rows} markNumbers /> : <p className="file-preview-empty">This sheet is empty.</p>}
    </div>}
  </div>
}
function DocumentView({ preview }: { preview: Extract<RichPreview, { kind: 'document' }> }): ReactElement {
  const grouped: (DocumentBlock | { readonly type: 'list'; readonly items: Extract<DocumentBlock, { type: 'list_item' }>[] })[] = []
  for (const b of preview.blocks) { const last = grouped.at(-1); if (b.type === 'list_item') { if (last?.type === 'list') last.items.push(b); else grouped.push({ type: 'list', items: [b] }) } else grouped.push(b) }
  return <article className="file-document file-docx" tabIndex={0} aria-label={`Document: ${fileName(preview.path)}`}>
    {preview.note && <Note>{preview.note}</Note>}
    {preview.truncated && <Note>This document is long, so only its beginning is shown.</Note>}
    <div className="md md--document">
      {grouped.map((b, i) => b.type === 'heading' ? (() => { const H = `h${b.level}` as 'h1'; return <H key={i}>{b.text}</H> })()
        : b.type === 'paragraph' ? <p key={i} className="file-docx__paragraph"><Runs runs={b.runs} /></p>
        : b.type === 'list' ? <ul key={i} className="file-docx__list">{b.items.map((it, at) => <li key={at} style={{ paddingInlineStart: `${1.6 + it.level * 1.4}em` }}><span className="file-docx__marker" aria-hidden={it.ordered ? undefined : true}>{it.marker}</span><Runs runs={it.runs} /></li>)}</ul>
        : b.type === 'table' ? <div key={i} className="md__table-scroll" role="region" aria-label="Table contents" tabIndex={0}><table className="md__table"><tbody>{b.rows.map((r, at) => <tr key={at}>{r.map((c, j) => <td key={j} title={c.length > 30 ? c : undefined}>{c}</td>)}</tr>)}</tbody></table></div> : null)}
      {!preview.blocks.length && <p className="file-preview-empty">This document has no text to show.</p>}
    </div>
  </article>
}
function ImagePreview({ preview }: { preview: Extract<RichPreview, { kind: 'image' }> }): ReactElement {
  const [actual, setActual] = useState(false)
  return <div className={'file-image' + (actual ? ' is-actual' : '')}><button type="button" className="file-image__frame" aria-pressed={actual} title={actual ? 'Fit to the panel' : 'Show at actual size'} onClick={() => setActual(v => !v)}><img src={`data:${preview.mediaType};base64,${preview.data}`} alt={fileName(preview.path)} draggable={false} /></button></div>
}
/** The panel is narrow: fit the page to its width and leave the strip of small pages closed. */
export const PDF_VIEW = '#navpanes=0&view=FitH'
function PdfPreview({ preview }: { preview: Extract<RichPreview, { kind: 'pdf' }> }): ReactElement {
  const url = useMemo(() => {
    if (typeof URL.createObjectURL !== 'function') return ''
    try { const bin = atob(preview.data), b = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i += 1) b[i] = bin.charCodeAt(i); return URL.createObjectURL(new Blob([b as Uint8Array<ArrayBuffer>], { type: 'application/pdf' })) } catch { return '' }
  }, [preview.data])
  useEffect(() => () => { if (url) URL.revokeObjectURL(url) }, [url])
  if (isVscodeHost()) return <Unavailable message="PDFs cannot be shown inside VS Code. Open the file in its default app to read it." />
  return url ? <iframe className="file-pdf" src={`${url}${PDF_VIEW}`} title={`PDF: ${fileName(preview.path)}`} /> : <Unavailable message="This PDF could not be prepared for viewing." />
}
const NO_IMAGES: ReadonlyMap<string, Blob> = new Map()
function PreviewFiles({ images }: { images: ReadonlyMap<string, Blob> }): ReactElement {
  const [files, setFiles] = useState<ReadonlyMap<string, string>>(new Map())
  useEffect(() => {
    const urls = new Map<string, string>()
    for (const [name, blob] of images) urls.set(name, URL.createObjectURL(blob))
    setFiles(urls)
    return () => { for (const url of urls.values()) URL.revokeObjectURL(url) }
  }, [images])
  return <div className="file-html__images">{Array.from(files, ([name, url]) =>
    <figure key={name}><ImageThumbnail url={url} alt={name} /><figcaption title={name}>{fileName(name)}</figcaption></figure>)}</div>
}
function HtmlPreview({ preview, localRoot }: { preview: Extract<RichPreview, { kind: 'html' }>; localRoot: string }): ReactElement {
  const local = Boolean(localRoot) && !isVscodeHost()
  const [interactive, setInteractive] = useState(local)
  const requests = useMemo<ReturnType<typeof previewImageRequests>>(() => local && interactive ? previewImageRequests(preview.path, preview.content, localRoot) : new Map(),
    [local, interactive, preview.path, preview.content, localRoot])
  const [loaded, setLoaded] = useState<{ requests: typeof requests; images: ReadonlyMap<string, Blob> } | null>(null)
  const images = !requests.size ? NO_IMAGES : loaded?.requests === requests ? loaded.images : null
  const [attempt, setAttempt] = useState(0)
  const [ready, setReady] = useState(false)
  const [stalled, setStalled] = useState(false)
  const confirm = useCallback(() => { setReady(true); setStalled(false) }, [])
  useEffect(() => {
    if (!local || !interactive || !images || ready) return
    const timer = setTimeout(() => setStalled(true), 5000)
    return () => clearTimeout(timer)
  }, [local, interactive, images, ready, attempt])
  useEffect(() => {
    if (!requests.size) { setLoaded(null); return }
    const controller = new AbortController()
    const read = window.xerxes?.imageData
    if (!read) { setLoaded({ requests, images: new Map() }); return }
    void readPreviewImages(requests, read, controller.signal).then(result => {
      if (!controller.signal.aborted) setLoaded({ requests, images: result })
    })
    return () => controller.abort()
  }, [requests])
  const html = local ? preview.content + '\n<script>' + PREVIEW_IMAGE_SCRIPT + '</script>' : preview.content
  const status = !interactive ? 'Static preview · JavaScript is off'
    : stalled ? images?.size ? 'Page unavailable · Showing local images' : 'Page did not load'
    : requests.size && !images ? 'Loading local images…'
    : local && !ready ? 'Opening preview…'
    : images && images.size < requests.size ? `${requests.size - images.size} local images unavailable`
    : 'Interactive · Offline'
  return <div className={interactive ? 'file-html file-html--interactive' : 'file-html'}>
    <div className="file-html__bar"><Note>{status}</Note>
      {stalled && <button type="button" className="btn" onClick={() => { setStalled(false); setAttempt(n => n + 1) }}>Retry preview</button>}
      <button type="button" className="btn file-html__toggle" onClick={() => { setReady(false); setStalled(false); setInteractive(v => !v) }}>{interactive ? 'Static preview' : 'Run interactive'}</button>
    </div>
    {stalled && images ? <PreviewFiles images={images} /> : interactive
      ? <WidgetFrame key={attempt} html={html} {...(local ? { fileImages: images, onFileReady: confirm } : {})} title={fileName(preview.path)} mode="panel" className="rsec__widget-frame" />
      : <iframe className="file-html__frame" sandbox="" referrerPolicy="no-referrer" srcDoc={preview.content} title={`Web page: ${fileName(preview.path)}`} />}
  </div>
}
export const RichFilePreview = ({ preview, requestedSheet, chooseSheet, actions, localRoot = '' }: { preview: RichPreview; requestedSheet: number; chooseSheet: (index: number) => void; actions: ReactNode; localRoot?: string }): ReactElement =>
  preview.kind === 'table' ? <TableView preview={preview} /> : preview.kind === 'sheet' ? <SheetView preview={preview} requested={requestedSheet} choose={chooseSheet} />
  : preview.kind === 'document' ? <DocumentView preview={preview} /> : preview.kind === 'slides' ? <SlidesView preview={preview} /> : preview.kind === 'page' ? <PaperView preview={preview} /> : preview.kind === 'image' ? <ImagePreview preview={preview} />
  : preview.kind === 'pdf' ? <PdfPreview preview={preview} /> : preview.kind === 'html' ? <HtmlPreview key={preview.path} preview={preview} localRoot={localRoot} /> : <Unavailable message={preview.message}>{actions}</Unavailable>

export function FileActions({ path, cwd, remote, onError, onAction }: { path: string; cwd: string; remote: boolean; onError?: (message: string) => void; onAction?: () => void }): ReactElement {
  const [error, setError] = useState(''), bridge = typeof window === 'undefined' ? undefined : window.xerxes, showLabel = isMacPlatform() ? 'Show in Finder' : 'Show in folder'
  useEffect(() => { setError(''); onError?.('') }, [path, onError])
  const unavailable = remote ? `The file is on the SSH host, not on ${localMachineLabel()}` : !bridge?.fileAction || !cwd ? 'Update the app to open files from here' : ''
  const report = (msg: string): void => { if (onError) onError(msg); else setError(msg) }
  const run = (action: 'open' | 'reveal'): void => { report(''); onAction?.(); if (bridge?.fileAction) void bridge.fileAction(action, path.replace(/^\.\//, ''), cwd).then(r => { if (!r.ok) report(r.error) }, err => report(desktopError(err))) }
  const itemRole = onAction ? 'menuitem' : undefined
  return <>
    <button type="button" role={itemRole} className="file-browser__action" disabled={Boolean(unavailable)} title={unavailable || 'Open the file in the app your computer uses for it'} onClick={() => run('open')}>Open in default app</button>
    <button type="button" role={itemRole} className="file-browser__action" disabled={Boolean(unavailable)} title={unavailable || `${showLabel}: ${path}`} onClick={() => run('reveal')}>{showLabel}</button>
    {!onError && error && <span className="file-browser__action-error" role="alert">{error}</span>}
  </>
}
