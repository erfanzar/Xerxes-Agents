// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ReactElement, ReactNode } from 'react'
import { Fragment, memo, useContext, useEffect, useRef, useState } from 'react'

import { ChatLink, SWARM_BOARD_SENTENCE_RE, autolinked, isSwarmBoardCommand } from './chatLinks.js'
import { CodeRunContext, commandOf, isRunnableBlock } from './codeRun.js'
import { CopyButton } from './CopyButton.js'
import { Icon } from './Icon.js'
import { ChatImage } from './ImageView.js'
import { MathView, MermaidBlock, highlightCode } from './richMarkdown.js'
import { IMMORTALS_BOARD_ACTION as BOARD_ACTION } from './swarmState.js'
import { ArtifactWidgetEmbed, WidgetFrame } from './WidgetFrame.js'

const CAROUSEL_SLIDE_RE = /^\s*<!--\s*slide\s*-->\s*$/i
const FENCE_RE = /^\s*(```+|~~~+)\s*(\S*)(?:\s+(.*?))?\s*$/
const FENCE_CLOSE_RE = /^\s*(```+|~~~+)\s*$/
const MATH_OPEN_RE = /^\s*(\$\$|\\\[)(.*)$/
const TABLE_DIVIDER_RE = /^\s*\|?[\s:|-]*-[\s:|-]*\|?\s*$/
const HR_RE = /^\s*(-{3,}|\*{3,}|_{3,})\s*$/
const HEADING_RE = /^\s*(#{1,6})\s+(.+?)\s*#*\s*$/
const CHECK_RE = /^(\s*)[-*+]\s+\[([ xX~])]\s*(.*)$/
type TaskState = 'todo' | 'doing' | 'done'
const taskState = (mark: string): TaskState => mark === '~' ? 'doing' : mark.toLowerCase() === 'x' ? 'done' : 'todo'
const BULLET_RE = /^(\s*)[-*+]\s+(.*)$/
const ORDERED_RE = /^(\s*)(\d+)[.)]\s+(.*)$/
const QUOTE_RE = /^\s*>\s?(.*)$/
const XERXES_EMBED_RE = /^<xerxes-embed\s+([^>]+?)(?:\s*\/>|>\s*<\/xerxes-embed>)$/i
const AGENT_EMBED_RE = /^<agent-embed\s+([^>]+?)(?:\s*\/>|>\s*<\/agent-embed>)$/i
const ARTIFACT_ID_RE = /^[A-Za-z0-9_-]{2,64}$/
const AGY_HTML_FILE_RE = /^[A-Za-z0-9][A-Za-z0-9._ -]{0,200}\.(?:html|htm)$/i
const AGY_IMAGE_FILE_RE = /^[A-Za-z0-9][A-Za-z0-9._ -]{0,200}\.(?:png|jpe?g|gif|webp|svg)$/i
const AGY_BRAIN_PATH_RE = /\/brain\/[A-Za-z0-9][A-Za-z0-9._-]{0,127}\/([^/]+)$/i
const HTML_TAG_HINT_RE = /<\s*(?:!doctype|html|head|body|div|canvas|svg|script|style|section|main|header|article|p|span|button|input)\b/i
const STRUCTURAL_RE = /^\s*(```|~~~|\$\$|\\\[|#{1,6}\s|[-*]\s|\d+[.)]\s|\||>\s?|(-{3,}|\*{3,}|_{3,})\s*$|<xerxes-embed\b|<agent-embed\b|(?:<br\s*\/?>\s*)+$)/i
const GFM_ALERT_RE = /^\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\](?:\s+(.*))?$/i
// Use the same destination grammar for tokenizing and extracting the link.
// Whitespace inside the delimiters is legal, and <...> can contain spaces.
const LINK_DESTINATION = /(?:<[^<>\n]+>|[^\s)<>]+|(?=\)))/.source
const LINK_SUFFIX = /(?:\s+"[^"]*")?\s*\)/.source
const LINK_START = /\]\(\s*/.source
const LINK_RE = new RegExp('^\\[([^\\]]+)' + LINK_START + '(' + LINK_DESTINATION + ')' + LINK_SUFFIX + '$')
const IMAGE_RE = new RegExp('^!\\[([^\\]]*)' + LINK_START + '(' + LINK_DESTINATION + ')' + LINK_SUFFIX + '$')
const destination = (raw = ''): string => raw.startsWith('<') ? raw.slice(1, -1) : raw
const LINK_LABEL_FORMAT_RE = /[`*_~$\\]/
const INLINE_FAST_RE = /[`*_~[$\\]|<[bB][rR]/
/** A line holding only <br> tags. Models write these as spacing; no other HTML is interpreted. */
const BREAK_LINE_RE = /^\s*(?:<br\s*\/?>\s*)+$/i
const hasSwarmWord = (s: string): boolean =>
  s.includes('swarm') || s.includes('immortals') || s.includes('Swarm') || s.includes('Immortals') || s.includes('SWARM') || s.includes('IMMORTALS')
let boardHintRe: RegExp | null = null
let inlineSwarmRe: RegExp | null = null
// Lookbehind-free so JSC Yarr JIT compiles the hot inline regex.
const INLINE_CORE_BODY =
  `(\`[^\`]+\`)|(!\\[[^\\]]*${LINK_START}${LINK_DESTINATION}${LINK_SUFFIX})|(\\*\\*\\*[^*\\n]+\\*\\*\\*)`
  + `|(\\*\\*[^*]+\\*\\*|__[^_\\s](?:[^_\\n]*[^_\\s])?__)|(\\*[^*\\s][^*]*\\*|_[^_\\s](?:[^_\\n]*[^_\\s])?_)`
  + `|(~~[^~\\s](?:[^~\\n]*[^~\\s])?~~)|(\\[[^\\]]+${LINK_START}${LINK_DESTINATION}${LINK_SUFFIX})|(\\$[^\\s$](?:[^$\\n]*[^\\s$])?\\$|\\\\\\([^\\n]+?\\\\\\))`
  + '|(<[bB][rR]\\s*/?>)'
const INLINE_CORE_RE = new RegExp(INLINE_CORE_BODY, 'g')

const ATTR_RES: Record<string, RegExp> = {
  artifact: /(?:^|\s)artifact\s*=\s*(?:"([^"]*)"|'([^']*)')/i,
  title: /(?:^|\s)title\s*=\s*(?:"([^"]*)"|'([^']*)')/i,
  src: /(?:^|\s)src\s*=\s*(?:"([^"]*)"|'([^']*)')/i,
}

const isWordCode = (c: number): boolean => (c >= 48 && c <= 57) || (c >= 65 && c <= 90) || (c >= 97 && c <= 122) || c === 95

const FILE_EXTENSIONS = new Set([
  'csv', 'tsv', 'xlsx', 'xls', 'docx', 'doc', 'pptx', 'pdf', 'md', 'txt', 'json', 'jsonl', 'yaml', 'yml', 'toml', 'xml', 'html', 'htm',
  'png', 'jpg', 'jpeg', 'gif', 'svg', 'webp', 'log', 'sql', 'ipynb', 'py', 'ts', 'tsx', 'js', 'mjs', 'jsx', 'css', 'sh', 'rb', 'go', 'rs',
  'java', 'c', 'h', 'cpp', 'zip',
])

type GfmAlertKind = 'note' | 'tip' | 'important' | 'warning' | 'caution'
const GFM_ALERTS: Readonly<Record<GfmAlertKind, { readonly label: string; readonly icon: 'info' | 'spark' | 'warning' | 'error' }>> = {
  note: { label: 'Note', icon: 'info' },
  tip: { label: 'Tip', icon: 'spark' },
  important: { label: 'Important', icon: 'info' },
  warning: { label: 'Warning', icon: 'warning' },
  caution: { label: 'Caution', icon: 'error' },
}
const MAX_QUOTE_DEPTH = 6

function RunButton({ code }: { code: string }): ReactElement | null {
  const run = useContext(CodeRunContext)
  const [state, setState] = useState<'idle' | 'running' | 'sent' | 'failed'>('idle')
  const [message, setMessage] = useState('')
  const timer = useRef<ReturnType<typeof setTimeout>>(undefined)
  useEffect(() => () => clearTimeout(timer.current), [])
  if (!run) return null
  return (
    <button
      type="button" className="copybtn runbtn" disabled={state === 'running'}
      aria-label={state === 'sent' ? 'Sent to the terminal' : 'Run in terminal'}
      title={state === 'failed' ? message || 'Could not run it' : 'Run in an idle Terminal shell (a new one if none is idle)'}
      onClick={e => {
        e.stopPropagation(); e.preventDefault(); setState('running'); clearTimeout(timer.current)
        run(commandOf(code)).then(
          () => setState('sent'),
          f => { setMessage(f instanceof Error ? f.message : String(f)); setState('failed') },
        ).finally(() => { timer.current = setTimeout(() => setState('idle'), 1800) })
      }}
    >{state === 'running' ? 'Running…' : state === 'sent' ? 'Sent' : state === 'failed' ? 'Failed' : 'Run'}</button>
  )
}

export function splitCarouselSlides(source: string): string[] {
  const lines = (source.includes('\r') ? source.replace(/\r\n?/g, '\n') : source).split('\n')
  const slides: string[] = []
  let current: string[] = [], nested: { char: string; length: number } | null = null
  const push = (): void => { const trimmed = current.join('\n').trim(); if (trimmed) slides.push(trimmed); current = [] }
  for (const line of lines) {
    if (nested) {
      current.push(line)
      const close = FENCE_CLOSE_RE.exec(line)
      if (close && close[1]![0] === nested.char && close[1]!.length >= nested.length) nested = null
      continue
    }
    const fence = FENCE_RE.exec(line)
    if (fence) { nested = { char: fence[1]![0]!, length: fence[1]!.length }; current.push(line); continue }
    if (CAROUSEL_SLIDE_RE.test(line)) { push(); continue }
    current.push(line)
  }
  push()
  return slides
}

function carouselSlideCaption(slide: string): string | undefined {
  const lines = slide.split('\n').map(l => l.trim()).filter(Boolean)
  return lines.length === 1 ? (IMAGE_RE.exec(lines[0]!)?.[1]?.trim() || undefined) : undefined
}

const CarouselBlock = memo(function CarouselBlock({
  slides, keyPrefix, streaming, depth,
}: { slides: readonly string[]; keyPrefix: string; streaming: boolean; depth: number }): ReactElement {
  const [index, setIndex] = useState(0)
  const total = slides.length, safeIndex = Math.min(index, Math.max(0, total - 1))
  const activeSlide = slides[safeIndex] ?? '', caption = carouselSlideCaption(activeSlide)
  const go = (next: number): void => setIndex(Math.max(0, Math.min(total - 1, next)))
  return (
    <section
      className="md__carousel" role="region" aria-roledescription="carousel" tabIndex={0}
      aria-label={caption ? `Slide ${safeIndex + 1} of ${total}: ${caption}` : `Slides (${safeIndex + 1} of ${total})`}
      onKeyDown={e => {
        if (e.key === 'ArrowLeft' && safeIndex > 0) { e.preventDefault(); go(safeIndex - 1) }
        else if (e.key === 'ArrowRight' && safeIndex < total - 1) { e.preventDefault(); go(safeIndex + 1) }
      }}
    >
      <div className="md__carousel-bar">
        <span className="md__carousel-title" title={caption}>{caption ?? 'Slides'}</span>
        <span className="md__carousel-nav">
          <span className="md__carousel-count" aria-live="polite">{safeIndex + 1} / {total}</span>
          {total > 1 && <>
            <button type="button" className="md__carousel-btn md__carousel-btn--prev" disabled={safeIndex === 0} aria-label="Previous slide" title="Previous slide (←)" onClick={() => go(safeIndex - 1)}><Icon name="chevron" size={12} /></button>
            <button type="button" className="md__carousel-btn" disabled={safeIndex >= total - 1} aria-label="Next slide" title="Next slide (→)" onClick={() => go(safeIndex + 1)}><Icon name="chevron" size={12} /></button>
          </>}
        </span>
      </div>
      <div className="md__carousel-stage">
        {depth < MAX_QUOTE_DEPTH ? markdownBlocks(activeSlide, `${keyPrefix}-s${safeIndex}`, false, streaming, depth + 1) : <p>{inlinePieces(activeSlide)}</p>}
      </div>
      {total > 1 && (
        <div className="md__carousel-dots" role="tablist" aria-label="Choose slide">
          {slides.map((slide, idx) => {
            const lbl = carouselSlideCaption(slide), active = idx === safeIndex
            return <button key={idx} type="button" role="tab" className={`md__carousel-dot${active ? ' is-active' : ''}`}
              aria-selected={active} aria-label={lbl ? `Slide ${idx + 1}: ${lbl}` : `Slide ${idx + 1} of ${total}`}
              title={lbl ?? `Slide ${idx + 1}`} onClick={() => go(idx)} />
          })}
        </div>
      )}
    </section>
  )
})

const CODE_BLOCK_CACHE_LIMIT = 192
const codeBlockElementCache = new Map<string, ReactElement>()

const CodeBlock = memo(function CodeBlock({ code, language, streaming }: { code: string; language: string; streaming?: boolean }): ReactElement {
  if (!streaming) {
    const cacheKey = `${language}\0${code}`
    const cached = codeBlockElementCache.get(cacheKey)
    if (cached !== undefined) {
      codeBlockElementCache.delete(cacheKey)
      codeBlockElementCache.set(cacheKey, cached)
      return cached
    }
    const el = (
      <figure className="md__codewrap">
        <figcaption className="md__codebar">
          <span className="md__lang">{language || 'text'}</span>
          <span className="md__codeactions">
            {isRunnableBlock(language, code) && <RunButton code={code} />}
            <CopyButton text={code} label="Copy code" />
          </span>
        </figcaption>
        <pre className="md__code" data-lang={language || undefined}><code>{highlightCode(code, language)}</code></pre>
      </figure>
    )
    lruPut(codeBlockElementCache, cacheKey, el, CODE_BLOCK_CACHE_LIMIT)
    return el
  }
  return (
    <figure className="md__codewrap">
      <figcaption className="md__codebar">
        <span className="md__lang">{language || 'text'}</span>
        <span className="md__codeactions">
          {isRunnableBlock(language, code) && <RunButton code={code} />}
          <CopyButton text={code} label="Copy code" />
        </span>
      </figcaption>
      <pre className="md__code" data-lang={language || undefined}><code>{code}</code></pre>
    </figure>
  )
})

export function looksLikeFilePath(text: string): boolean {
  if (!text || text.length > 260 || /\s|:\/\//.test(text)) return false
  if (!/^(?:\.{1,2}\/|\/|~\/)?[\w.@+-]+(?:\/[\w.@+-]+)*$/.test(text)) return false
  const dot = text.lastIndexOf('.')
  return dot > 0 && dot > text.lastIndexOf('/') + 1 && FILE_EXTENSIONS.has(text.slice(dot + 1).toLowerCase())
}

// Reconnected turns can flatten the next update against the generated board
// link. Only break at a line-leading action, not inline links or punctuation.
function startsBoardAction(text: string): boolean {
  if (!text.startsWith(BOARD_ACTION)) return false
  const suffix = text.slice(BOARD_ACTION.length)
  return !suffix || suffix.startsWith(BOARD_ACTION) || /^(?:[\p{L}\p{N}]|\*\*[^*\s]|`[^`\s])/u.test(suffix)
}

function standaloneBoardHint(raw: string): boolean {
  if (!raw.includes('/')) return false
  const text = raw.trim()
  const cmd = text.startsWith('`') && text.endsWith('`') ? text.slice(1, -1) : text
  return (boardHintRe ??= new RegExp(`^(?:${SWARM_BOARD_SENTENCE_RE.source})$`, 'i')).test(text) || isSwarmBoardCommand(cmd)
    || /^\[Open (?:the )?Immortals(?: UI| Board)?(?: →)?\]\(sidecar:\/\/(?:swarm|immortals)\/board\/?(?:\?auto_open=false)?\)$/i.test(text)
}

function inlinePieces(line: string, bareUrls = true): ReactNode[] {
  const hasSlash = line.includes('/')
  const hasSwarm = hasSlash && hasSwarmWord(line)
  const hasBareUrl = bareUrls && (line.includes('://') || line.includes('mailto:') || hasSwarm)
  if (!INLINE_FAST_RE.test(line)) {
    if (!hasBareUrl) return [line]
    let k = 0
    return autolinked(line, () => k++)
  }
  const pieces: ReactNode[] = []
  let last = 0, key = 0
  const nextKey = (): number => key++
  const plain = (text: string): void => {
    if (!hasBareUrl || (!text.includes('://') && !text.includes('mailto:') && !text.includes('/'))) { pieces.push(text); return }
    const linked = autolinked(text, nextKey)
    for (let i = 0; i < linked.length; i += 1) pieces.push(linked[i])
  }
  const re = hasSwarm ? (inlineSwarmRe ??= new RegExp(`(${SWARM_BOARD_SENTENCE_RE.source})|${INLINE_CORE_BODY}`, 'gi')) : INLINE_CORE_RE
  const off = hasSwarm ? 1 : 0
  re.lastIndex = 0
  let m: RegExpExecArray | null
  while ((m = re.exec(line)) !== null) {
    const start = m.index, raw = m[0]!, end = start + raw.length
    const swarmHint = hasSwarm ? m[1] : undefined
    const code = m[1 + off], image = m[2 + off], boldItalic = m[3 + off], bold = m[4 + off]
    const italic = m[5 + off], strike = m[6 + off], link = m[7 + off], math = m[8 + off], lineBreak = m[9 + off]
    if (((bold && bold.charCodeAt(0) === 95) || (italic && italic.charCodeAt(0) === 95))
      && ((start > 0 && isWordCode(line.charCodeAt(start - 1))) || (end < line.length && isWordCode(line.charCodeAt(end))))) {
      re.lastIndex = start + 1; continue
    }
    if (math && math.charCodeAt(0) === 36 && end < line.length && isWordCode(line.charCodeAt(end))) { re.lastIndex = start + 1; continue }
    const resumeAt = re.lastIndex
    if (start > last) plain(line.slice(last, start))
    if (swarmHint) pieces.push(<ChatLink key={key++} label="View board" href="sidecar://immortals/board" />)
    else if (lineBreak) pieces.push(<br key={key++} />)
    else if (math) pieces.push(<MathView key={key++} tex={math.charCodeAt(0) === 36 ? math.slice(1, -1) : math.slice(2, -2)} display={false} />)
    else if (code) {
      const text = code.slice(1, -1)
      pieces.push(isSwarmBoardCommand(text)
        ? <ChatLink key={key++} label="View board" href="sidecar://immortals/board" className="md__link--code" />
        : looksLikeFilePath(text) ? <ChatLink key={key++} label={<code>{text}</code>} href={text} className="md__link--code" /> : <code key={key++}>{text}</code>)
    } else if (image) {
      const p = IMAGE_RE.exec(image)
      if (p) pieces.push(<ChatImage key={key++} alt={p[1] ?? ''} src={destination(p[2])} />)
      else plain(raw)
    } else if (boldItalic) { pieces.push(<strong key={key++}><em>{inlinePieces(boldItalic.slice(3, -3), false)}</em></strong>); re.lastIndex = resumeAt }
    else if (bold) { pieces.push(<strong key={key++}>{inlinePieces(bold.slice(2, -2), false)}</strong>); re.lastIndex = resumeAt }
    else if (italic) { pieces.push(<em key={key++}>{inlinePieces(italic.slice(1, -1), false)}</em>); re.lastIndex = resumeAt }
    else if (strike) { pieces.push(<del key={key++}>{inlinePieces(strike.slice(2, -2), false)}</del>); re.lastIndex = resumeAt }
    else if (link) {
      const p = LINK_RE.exec(link)
      if (p) {
        const rawLabel = p[1] ?? ''
        const label: ReactNode = LINK_LABEL_FORMAT_RE.test(rawLabel) ? inlinePieces(rawLabel, false) : rawLabel
        re.lastIndex = resumeAt
        const href = p[2] ?? ''
        pieces.push(<ChatLink key={key++} label={label} href={destination(href)} />)
      } else plain(raw)
    }
    last = end
  }
  if (last < line.length) plain(line.slice(last))
  return pieces
}

interface DesktopListLine { readonly indent: number; readonly ordered: boolean; readonly start: number; readonly checked: TaskState | null; text: string }
interface DesktopListNode { readonly line: DesktopListLine; readonly children: DesktopListNode[] }

function nestDesktopList(lines: readonly DesktopListLine[]): DesktopListNode[] {
  const roots: DesktopListNode[] = [], stack: DesktopListNode[] = []
  for (const line of lines) {
    const node: DesktopListNode = { line, children: [] }
    while (stack.length > 0 && stack[stack.length - 1]!.line.indent >= line.indent) stack.pop()
    const parent = stack[stack.length - 1]
    if (parent) parent.children.push(node)
    else roots.push(node)
    stack.push(node)
  }
  return roots
}

function renderDesktopListNodes(nodes: readonly DesktopListNode[], keyPrefix: string): ReactElement {
  const first = nodes[0]
  const items = nodes.map((node, i) => (
    <li key={i} className={node.line.checked === null ? undefined : 'md__check'} data-task={node.line.checked ?? undefined}>
      {node.line.checked === null ? null : <span className={`md__box${node.line.checked === 'done' ? ' is-done' : node.line.checked === 'doing' ? ' is-doing' : ''}`} role="img" aria-label={node.line.checked === 'done' ? 'Done' : node.line.checked === 'doing' ? 'In progress' : 'To do'}>{node.line.checked === 'done' ? <Icon name="check" size={11} /> : null}</span>}
      <span className="md__item">
        {inlinePieces(node.line.text)}
        {node.children.length > 0 ? renderDesktopListNodes(node.children, `${keyPrefix}-${i}`) : null}
      </span>
    </li>
  ))
  return first?.line.ordered ? <ol key={keyPrefix} start={first.line.start !== 1 ? first.line.start : undefined}>{items}</ol> : <ul key={keyPrefix}>{items}</ul>
}

function extractAttr(attrs: string, name: string): string | undefined {
  const re = ATTR_RES[name] ?? new RegExp(`(?:^|\\s)${name}\\s*=\\s*(?:"([^"]*)"|'([^']*)')`, 'i')
  const m = re.exec(attrs), v = m?.[1] ?? m?.[2]
  return v !== undefined ? v.trim() : undefined
}

function isValidEmbedArtifactId(id: string): boolean {
  if (ARTIFACT_ID_RE.test(id)) return true
  if (id.startsWith('agy:')) { const fn = id.slice(4); return !fn.includes('..') && AGY_HTML_FILE_RE.test(fn) }
  return false
}

function resolveAgyBrainFilename(src: string, fileRe: RegExp): string | null {
  if (!/^file:\/\//i.test(src)) return null
  const m = AGY_BRAIN_PATH_RE.exec(src.replace(/[?#].*$/, '').replace(/^file:\/\/(?:localhost)?/i, '').replaceAll('\\', '/'))
  if (!m?.[1]) return null
  let fn: string
  try { fn = decodeURIComponent(m[1]) } catch { return null }
  return fn.includes('/') || fn.includes('\\') || fn.includes('..') || !fileRe.test(fn) ? null : fn
}

function parseAgyImageEmbedLine(line: string): { readonly src: string; readonly alt: string } | null {
  const agent = AGENT_EMBED_RE.exec(line.trim())
  if (!agent) return null
  const attrs = agent[1] ?? '', src = extractAttr(attrs, 'src')
  const fn = src ? resolveAgyBrainFilename(src, AGY_IMAGE_FILE_RE) : null
  return src && fn ? { src, alt: extractAttr(attrs, 'title') || fn } : null
}

export function parseEmbedLine(line: string): { readonly artifactId: string; readonly title?: string } | null {
  const trimmed = line.trim()
  const xerxes = XERXES_EMBED_RE.exec(trimmed)
  if (xerxes) {
    const attrs = xerxes[1] ?? '', artifactId = extractAttr(attrs, 'artifact')
    if (!artifactId || !isValidEmbedArtifactId(artifactId)) return null
    const title = extractAttr(attrs, 'title')
    return title ? { artifactId, title } : { artifactId }
  }
  const agent = AGENT_EMBED_RE.exec(trimmed)
  if (!agent) return null
  const attrs = agent[1] ?? '', src = extractAttr(attrs, 'src')
  if (!src) return null
  const title = extractAttr(attrs, 'title')
  if (/^artifact:\/\//i.test(src)) {
    const artifactId = src.slice(11).trim()
    return isValidEmbedArtifactId(artifactId) ? (title ? { artifactId, title } : { artifactId }) : null
  }
  const fn = resolveAgyBrainFilename(src, AGY_HTML_FILE_RE)
  return fn ? (title ? { artifactId: `agy:${fn}`, title } : { artifactId: `agy:${fn}` }) : null
}

function resolveInlineWidgetHtml(code: string, lang: string): string {
  if (lang === '3d' && !HTML_TAG_HINT_RE.test(code)) {
    return `<div class="x-canvas-wrap">\n  <canvas id="scene" style="width:100%;height:320px;display:block"></canvas>\n</div>\n<script>\n(function () {\n  const canvas = document.getElementById('scene');\n${code}\n})();\n</script>`
  }
  return code
}

export function splitTableRow(line: string): string[] {
  let t = line.trim()
  if (t.startsWith('|')) t = t.slice(1)
  if (t.endsWith('|')) {
    let bs = 0
    for (let k = t.length - 2; k >= 0 && t.charCodeAt(k) === 92; k -= 1) bs += 1
    if ((bs & 1) === 0) t = t.slice(0, -1)
  }
  if (!t.includes('`') && !t.includes('\\|')) {
    const out: string[] = []
    let start = 0, bar = t.indexOf('|')
    while (bar !== -1) { out.push(t.slice(start, bar).trim()); start = bar + 1; bar = t.indexOf('|', start) }
    out.push(t.slice(start).trim())
    return out
  }
  const cells: string[] = []
  let cur = '', inCode = 0
  for (let i = 0; i < t.length; i += 1) {
    const ch = t.charCodeAt(i)
    if (ch === 96) {
      let ticks = 1
      while (i + ticks < t.length && t.charCodeAt(i + ticks) === 96) ticks += 1
      cur += t.slice(i, i + ticks)
      inCode = inCode === 0 ? ticks : inCode === ticks ? 0 : inCode
      i += ticks - 1
    } else if (ch === 92 && t.charCodeAt(i + 1) === 124) { cur += '|'; i += 1 }
    else if (ch === 124 && inCode === 0) { cells.push(cur.trim()); cur = '' }
    else cur += t[i]!
  }
  cells.push(cur.trim())
  return cells
}

function firstNonSpaceCode(text: string, start: number, end: number): number {
  for (let i = start; i < end; i += 1) { const c = text.charCodeAt(i); if (c !== 32 && c !== 9 && c !== 13) return c }
  return -1
}

function openMathDelimiter(line: string): '$$' | '\\]' | null {
  const m = MATH_OPEN_RE.exec(line)
  if (!m) return null
  const close = m[1] === '$$' ? '$$' : '\\]', rest = m[2] ?? '', at = rest.lastIndexOf(close)
  if (at >= 0 && rest.slice(at + close.length).trim() === '') return null
  return m[1] === '\\[' || rest.trim() === '' || /^\s/.test(rest) ? close : null
}

interface SplitCache { readonly settled: string; readonly sep: string; readonly tailStart: number }
let lastSplitCache: SplitCache | null = null

function analyzeStreamingSplit(markdown: string): { readonly settled: string; readonly tail: string; readonly hasOpen: boolean; readonly normalized: string } {
  if (!markdown) return { settled: '', tail: '', hasOpen: false, normalized: '' }
  const normalized = markdown.includes('\r') ? markdown.replace(/\r\n?/g, '\n') : markdown
  const len = normalized.length
  let pos = 0, hasContent = false, lastBlankStart = -1, lastBlankEnd = -1
  let cachedSettled: string | null = null, cachedTailStart = -1
  const c = lastSplitCache
  if (c && len >= c.tailStart && normalized.startsWith(c.settled) && normalized.slice(c.settled.length, c.tailStart) === c.sep) {
    pos = c.tailStart; hasContent = true; lastBlankStart = c.settled.length + 1; lastBlankEnd = c.tailStart - 1
    cachedSettled = c.settled; cachedTailStart = c.tailStart
  }
  let openFenceChar = 0, openFenceLen = 0, openMathClose: '$$' | '\\]' | null = null
  while (pos <= len) {
    const nl = normalized.indexOf('\n', pos), end = nl < 0 ? len : nl
    const first = firstNonSpaceCode(normalized, pos, end)
    if (openFenceLen > 0) {
      if (first === openFenceChar) {
        const cm = FENCE_CLOSE_RE.exec(normalized.slice(pos, end))
        if (cm && cm[1]!.length >= openFenceLen) openFenceLen = 0
      }
    } else if (openMathClose !== null) {
      if (normalized.slice(pos, end).includes(openMathClose)) openMathClose = null
    } else if (first === -1) {
      if (hasContent) { lastBlankStart = pos; lastBlankEnd = end }
    } else {
      hasContent = true
      if (first === 96 || first === 126) {
        const f = FENCE_RE.exec(normalized.slice(pos, end))
        if (f) { openFenceChar = f[1]!.charCodeAt(0); openFenceLen = f[1]!.length }
      } else if (first === 36 || first === 92) {
        openMathClose = openMathDelimiter(normalized.slice(pos, end))
      }
    }
    if (nl < 0) break
    pos = nl + 1
  }
  const hasOpen = openFenceLen > 0 || openMathClose !== null
  if (lastBlankStart <= 0) return { settled: '', tail: normalized, hasOpen, normalized }
  const tailStart = lastBlankEnd < len ? lastBlankEnd + 1 : len
  const settled = cachedSettled !== null && tailStart === cachedTailStart ? cachedSettled : normalized.slice(0, lastBlankStart - 1)
  if (lastBlankEnd < len && tailStart !== cachedTailStart) lastSplitCache = { settled, sep: normalized.slice(settled.length, tailStart), tailStart }
  return { settled, tail: tailStart < len ? normalized.slice(tailStart) : '', hasOpen, normalized }
}

export function splitStableMarkdownPrefix(markdown: string): readonly [settled: string, tail: string] {
  const res = analyzeStreamingSplit(markdown)
  return [res.settled, res.tail]
}

export function hasOpenStreamingBlock(lines: readonly string[]): boolean {
  let openFenceChar = 0, openFenceLen = 0, openMathClose: '$$' | '\\]' | null = null
  for (let i = 0; i < lines.length; i += 1) {
    const line = lines[i]!, first = firstNonSpaceCode(line, 0, line.length)
    if (openFenceLen > 0) {
      if (first === openFenceChar) { const cm = FENCE_CLOSE_RE.exec(line); if (cm && cm[1]!.length >= openFenceLen) openFenceLen = 0 }
    } else if (openMathClose !== null) {
      if (line.includes(openMathClose)) openMathClose = null
    } else if (first === 96 || first === 126) {
      const f = FENCE_RE.exec(line); if (f) { openFenceChar = f[1]!.charCodeAt(0); openFenceLen = f[1]!.length }
    } else if (first === 36 || first === 92) {
      openMathClose = openMathDelimiter(line)
    }
  }
  return openFenceLen > 0 || openMathClose !== null
}

export const MARKDOWN_CACHE_LIMIT = 256
const MARKDOWN_CACHE_MAX_CHARS = 262_144
const markdownBlockCache = new Map<string, ReactElement[]>()
interface StreamSettledEntry { readonly text: string; readonly nodes: ReactElement[]; readonly nextKey: number }
const streamSettledCache = new Map<string, StreamSettledEntry>()
const STREAM_SETTLED_LIMIT = 8

function lruPut<V>(cache: Map<string, V>, key: string, value: V, limit: number): void {
  if (cache.has(key)) cache.delete(key)
  else if (cache.size >= limit) { const first = cache.keys().next().value; if (first !== undefined) cache.delete(first) }
  cache.set(key, value)
}

export function clearMarkdownCache(): void { markdownBlockCache.clear(); streamSettledCache.clear(); lastSplitCache = null }
export function markdownCacheSize(): number { return markdownBlockCache.size }

function parseMarkdownCore(markdown: string, prefix: string, streaming: boolean, depth: number, keyStart: number): { readonly nodes: ReactElement[]; readonly nextKey: number } {
  return parseMarkdownLines((markdown.includes('\r') ? markdown.replace(/\r\n?/g, '\n') : markdown).split('\n'), prefix, streaming, depth, keyStart)
}

function parseMarkdownLines(lines: readonly string[], prefix: string, streaming: boolean, depth: number, keyStart: number, tail?: ReactNode): { readonly nodes: ReactElement[]; readonly nextKey: number } {
  const out: ReactElement[] = []
  let paragraph: Array<{ readonly text: string; readonly hardBreak: boolean }> = [], list: DesktopListLine[] = [], key = keyStart

  const flushParagraph = (caret?: ReactNode): void => {
    if (!paragraph.length) return
    const nodes: ReactNode[] = []
    for (let idx = 0; idx < paragraph.length; idx += 1) {
      if (idx > 0) nodes.push(paragraph[idx - 1]!.hardBreak ? <br key={`br-${idx}`} /> : ' ')
      const pieces = inlinePieces(paragraph[idx]!.text)
      nodes.push(pieces.length === 1 && typeof pieces[0] === 'string' ? pieces[0] : <Fragment key={`seg-${idx}`}>{pieces}</Fragment>)
    }
    const hint = paragraph.length === 1 && standaloneBoardHint(paragraph[0]!.text)
    if (caret) nodes.push(<Fragment key="tail">{caret}</Fragment>)
    out.push(<p key={`${prefix}-p${key++}`} data-board-hint={hint || undefined}>{nodes}</p>)
    paragraph = []
  }

  const flushList = (): void => {
    if (!list.length) return
    const groups: DesktopListNode[][] = []
    for (const root of nestDesktopList(list)) {
      const lastGroup = groups[groups.length - 1]
      if (lastGroup && lastGroup[0]!.line.ordered === root.line.ordered) lastGroup.push(root)
      else groups.push([root])
    }
    for (const group of groups) out.push(renderDesktopListNodes(group, `${prefix}-l${key++}`))
    list = []
  }

  const flushAll = (): void => { flushParagraph(); flushList() }

  for (let i = 0; i < lines.length; i += 1) {
    const line = lines[i]!, c0 = firstNonSpaceCode(line, 0, line.length)
    if (c0 === -1) { flushAll(); continue }

    if (c0 === 60) {
      if (BREAK_LINE_RE.test(line)) {
        const last = paragraph[paragraph.length - 1]
        if (last) paragraph[paragraph.length - 1] = { text: last.text, hardBreak: true }
        continue
      }
      const embed = parseEmbedLine(line)
      if (embed) { flushAll(); out.push(<ArtifactWidgetEmbed key={`${prefix}-e${key++}`} artifactId={embed.artifactId} {...(embed.title ? { title: embed.title } : {})} />); continue }
      const img = parseAgyImageEmbedLine(line)
      if (img) { flushAll(); out.push(<p key={`${prefix}-ie${key++}`}><ChatImage src={img.src} alt={img.alt} /></p>); continue }
    }

    if (c0 === 96 || c0 === 126) {
      const fence = FENCE_RE.exec(line)
      if (fence) {
        flushAll()
        const openChar = fence[1]!.charCodeAt(0), openLen = fence[1]!.length
        let j = i + 1
        for (; j < lines.length; j += 1) {
          const next = lines[j]!
          if (firstNonSpaceCode(next, 0, next.length) === openChar) {
            const close = FENCE_CLOSE_RE.exec(next)
            if (close && close[1]!.length >= openLen) break
          }
        }
        const code = lines.slice(i + 1, j).join('\n'), language = fence[2] || '', fenceInfo = fence[3] || '', lang = language.toLowerCase(), closed = j < lines.length
        if (lang === 'mermaid') out.push(<MermaidBlock key={`${prefix}-c${key++}`} source={code} />)
        else if (lang === 'carousel') {
          const slides = splitCarouselSlides(code)
          if (slides.length > 0) { const cKey = `${prefix}-car${key++}`; out.push(<CarouselBlock key={cKey} slides={slides} keyPrefix={cKey} streaming={streaming} depth={depth} />) }
          else out.push(<CodeBlock key={`${prefix}-c${key++}`} code={code} language={language} streaming={streaming && !closed} />)
        } else if (lang === 'math' || lang === 'latex' || lang === 'tex') out.push(<MathView key={`${prefix}-c${key++}`} tex={code} display />)
        else if (closed && (lang === 'widget' || lang === 'html-widget' || lang === '3d')) {
          const trimmedInfo = fenceInfo.trim(), widgetTitle = trimmedInfo ? (extractAttr(` ${trimmedInfo}`, 'title') || trimmedInfo) : undefined
          out.push(<WidgetFrame key={`${prefix}-w${key++}`} html={resolveInlineWidgetHtml(code, lang)} mode="inline" {...(widgetTitle ? { title: widgetTitle } : {})} />)
        } else out.push(<CodeBlock key={`${prefix}-c${key++}`} code={code} language={language} streaming={streaming && !closed} />)
        i = j; continue
      }
    }

    if (c0 === 36 || c0 === 92) {
      const mathOpen = MATH_OPEN_RE.exec(line)
      if (mathOpen) {
        const close = mathOpen[1] === '$$' ? '$$' : '\\]', rest = mathOpen[2] ?? '', closeAt = rest.lastIndexOf(close)
        if (closeAt >= 0 && rest.slice(closeAt + close.length).trim() === '') {
          flushAll(); out.push(<MathView key={`${prefix}-m${key++}`} tex={rest.slice(0, closeAt).trim()} display />); continue
        }
        let j = i + 1
        const body: string[] = rest.trim() ? [rest] : []
        for (; j < lines.length; j += 1) {
          const next = lines[j]!, at = next.indexOf(close)
          if (at >= 0) { if (next.slice(0, at).trim()) body.push(next.slice(0, at)); break }
          body.push(next)
        }
        if (j < lines.length || (streaming && (mathOpen[1] === '\\[' || rest.trim() === '' || /^\s/.test(rest)))) {
          flushAll(); out.push(<MathView key={`${prefix}-m${key++}`} tex={body.join('\n').trim()} display />); i = j; continue
        }
      }
    }

    const nextLine = lines[i + 1]
    if (nextLine && c0 !== 35 && c0 !== 62 && line.includes('|') && nextLine.includes('|') && TABLE_DIVIDER_RE.test(nextLine)) {
      flushAll()
      const alignStyles = splitTableRow(nextLine).map(c => {
        const t = c.trim()
        const a = /^:-+:$/.test(t) ? 'center' as const : /^-+:$/.test(t) ? 'right' as const : /^:-+$/.test(t) ? 'left' as const : undefined
        return a ? { textAlign: a } : undefined
      })
      const head = splitTableRow(line), bodyRows: string[][] = []
      let j = i + 2
      for (; j < lines.length; j += 1) {
        const row = lines[j]!
        if (!row.includes('|') || firstNonSpaceCode(row, 0, row.length) === -1) break
        bodyRows.push(splitTableRow(row))
      }
      out.push(
        <div key={`${prefix}-t${key++}`} className="md__table-scroll" role="region" aria-label="Table contents" tabIndex={0}>
          <table className="md__table">
            <thead><tr>{head.map((c, ci) => <th key={ci} style={alignStyles[ci]}>{inlinePieces(c)}</th>)}</tr></thead>
            <tbody>{bodyRows.map((cs, ri) => <tr key={ri}>{cs.map((c, ci) => <td key={ci} style={alignStyles[ci]}>{inlinePieces(c)}</td>)}</tr>)}</tbody>
          </table>
        </div>,
      )
      i = j - 1; continue
    }

    if (c0 === 35) {
      const h = HEADING_RE.exec(line)
      if (h) { flushAll(); const Tag = (h[1]!.length <= 1 ? 'h1' : h[1]!.length === 2 ? 'h2' : 'h3') as 'h1' | 'h2' | 'h3'; out.push(<Tag key={`${prefix}-h${key++}`}>{inlinePieces(h[2]!.trim())}</Tag>); continue }
    }

    if (c0 === 62) {
      const q = QUOTE_RE.exec(line)
      if (q) {
        flushAll()
        const quoted: string[] = [q[1] ?? '']
        let j = i + 1
        for (; j < lines.length; j += 1) { const more = QUOTE_RE.exec(lines[j]!); if (!more) break; quoted.push(more[1] ?? '') }
        const firstIdx = quoted.findIndex(e => e.trim() !== '')
        const am = firstIdx >= 0 ? GFM_ALERT_RE.exec(quoted[firstIdx]!.trim()) : null
        if (am) {
          const kind = am[1]!.toLowerCase() as GfmAlertKind, meta = GFM_ALERTS[kind], trailing = (am[2] ?? '').trim()
          const bodyMd = [...(trailing ? [trailing] : []), ...quoted.slice(firstIdx + 1)].join('\n').trim(), aKey = `${prefix}-a${key++}`
          out.push(
            <aside key={aKey} className={`md__alert md__alert--${kind}`} role="note" data-alert={kind}>
              <p className="md__alert-title"><Icon name={meta.icon} size={14} /><span>{meta.label}</span></p>
              {bodyMd ? <div className="md__alert-body">{depth < MAX_QUOTE_DEPTH ? markdownBlocks(bodyMd, `${aKey}-b`, false, streaming, depth + 1) : <p>{inlinePieces(bodyMd)}</p>}</div> : null}
            </aside>,
          )
        } else {
          const qKey = `${prefix}-q${key++}`
          out.push(<blockquote key={qKey}>{depth < MAX_QUOTE_DEPTH ? parseMarkdownLines(quoted, `${qKey}-b`, streaming, depth + 1, 0).nodes : <p>{inlinePieces(quoted.join(' '))}</p>}</blockquote>)
        }
        i = j - 1; continue
      }
    }

    if (c0 === 45 || c0 === 42 || c0 === 43 || c0 === 95) {
      if (HR_RE.test(line)) { flushAll(); out.push(<hr key={`${prefix}-r${key++}`} />); continue }
      const check = CHECK_RE.exec(line)
      if (check) { flushParagraph(); list.push({ indent: check[1]!.replace(/\t/g, '    ').length, ordered: false, start: 1, text: check[3]!, checked: taskState(check[2]!) }); continue }
      const bullet = BULLET_RE.exec(line)
      if (bullet) { flushParagraph(); list.push({ indent: bullet[1]!.replace(/\t/g, '    ').length, ordered: false, start: 1, text: bullet[2]!, checked: null }); continue }
    }

    if (c0 >= 48 && c0 <= 57) {
      const ord = ORDERED_RE.exec(line)
      if (ord) { flushParagraph(); list.push({ indent: ord[1]!.replace(/\t/g, '    ').length, ordered: true, start: Number.parseInt(ord[2]!, 10) || 1, text: ord[3]!, checked: null }); continue }
    }

    if (list.length > 0 && (line.charCodeAt(0) === 32 || line.charCodeAt(0) === 9)) {
      list[list.length - 1]!.text = `${list[list.length - 1]!.text} ${line.trim()}`
    } else {
      flushList()
      const hardBreak = line.endsWith('  ') || line.trimEnd().endsWith('\\')
      let text = hardBreak ? line.trimEnd().replace(/\\$/, '').trim() : line.trim()
      if (!text) { paragraph.push({ text, hardBreak }); continue }
      while (startsBoardAction(text)) {
        flushParagraph()
        paragraph.push({ text: BOARD_ACTION, hardBreak: false })
        text = text.slice(BOARD_ACTION.length)
        if (text || i + 1 < lines.length) flushParagraph()
      }
      if (text) paragraph.push({ text, hardBreak })
    }
  }
  if (tail && !paragraph.length) { flushAll(); out.push(<Fragment key={`${prefix}-tail`}>{tail}</Fragment>) }
  else { flushParagraph(tail); flushList() }
  return { nodes: out, nextKey: key }
}

function resolveStreamSettled(settled: string, prefix: string): StreamSettledEntry {
  const prev = streamSettledCache.get(prefix)
  if (prev) {
    if (prev.text === settled) return prev
    if (settled.length > prev.text.length && settled.charCodeAt(prev.text.length) === 10 && settled.startsWith(prev.text)) {
      const blankEnd = settled.indexOf('\n', prev.text.length + 1)
      if (blankEnd >= 0 && firstNonSpaceCode(settled, prev.text.length + 1, blankEnd) === -1) {
        const delta = settled.slice(blankEnd + 1)
        const parsed = delta ? parseMarkdownCore(delta, prefix, false, 0, prev.nextKey) : { nodes: [], nextKey: prev.nextKey }
        const next: StreamSettledEntry = { text: settled, nodes: prev.nodes.concat(parsed.nodes), nextKey: parsed.nextKey }
        lruPut(streamSettledCache, prefix, next, STREAM_SETTLED_LIMIT)
        return next
      }
    }
  }
  const parsed = parseMarkdownCore(settled, prefix, false, 0, 0)
  const entry: StreamSettledEntry = { text: settled, nodes: parsed.nodes, nextKey: parsed.nextKey }
  lruPut(streamSettledCache, prefix, entry, STREAM_SETTLED_LIMIT)
  return entry
}

export function markdownBlocks(markdown: string, prefix = 'md', cacheable = true, streaming = false, depth = 0): ReactElement[] {
  if (streaming && depth === 0) {
    const { settled, tail } = analyzeStreamingSplit(markdown)
    if (settled) {
      const entry = resolveStreamSettled(settled, prefix)
      return tail ? entry.nodes.concat(parseMarkdownCore(tail, `${prefix}-t`, true, 0, 0).nodes) : entry.nodes
    }
    return parseMarkdownCore(markdown, prefix, true, 0, 0).nodes
  }
  const canCache = cacheable && !streaming && depth === 0 && prefix === 'md' && markdown.length > 0 && markdown.length <= MARKDOWN_CACHE_MAX_CHARS
  if (canCache) {
    const cached = markdownBlockCache.get(markdown)
    if (cached) { markdownBlockCache.delete(markdown); markdownBlockCache.set(markdown, cached); return cached }
    const streamed = streamSettledCache.get(prefix)
    if (streamed && streamed.text === markdown) { lruPut(markdownBlockCache, markdown, streamed.nodes, MARKDOWN_CACHE_LIMIT); return streamed.nodes }
  }
  const { nodes } = parseMarkdownCore(markdown, prefix, streaming, depth, 0)
  if (canCache) lruPut(markdownBlockCache, markdown, nodes, MARKDOWN_CACHE_LIMIT)
  return nodes
}

export const Markdown = memo(function Markdown({ text, className, tail }: { text: string; className?: string; tail?: ReactNode }): ReactElement {
  const cls = className ? `md ${className}` : 'md'
  if (!tail) return <div className={cls}>{markdownBlocks(text, 'md', true)}</div>
  const { settled, tail: liveTail, hasOpen, normalized } = analyzeStreamingSplit(text)
  const renderSplit = (): ReactElement => !settled
    ? <div className={cls}>{markdownBlocks(normalized, 'md', false, true)}{tail}</div>
    : <div className={cls}>{markdownBlocks(settled, 'md', true, false)}{liveTail ? markdownBlocks(liveTail, 'md-t', false, true) : null}{tail}</div>
  if (hasOpen) return renderSplit()
  let pos = normalized.length, lastEnd = -1, lastStart = -1
  while (pos > 0) {
    const nl = normalized.lastIndexOf('\n', pos - 1), start = nl + 1
    if (firstNonSpaceCode(normalized, start, pos) !== -1) { lastStart = start; lastEnd = pos; break }
    pos = nl
  }
  const isPlain = (s: number, e: number): boolean => firstNonSpaceCode(normalized, s, e) !== -1 && !STRUCTURAL_RE.test(normalized.slice(s, e))
  if (lastStart < 0 || !isPlain(lastStart, lastEnd)) return renderSplit()
  const trailingLines: string[] = [normalized.slice(lastStart, lastEnd).trim()]
  let blockStart = lastStart
  while (blockStart > 0) {
    const prevEnd = blockStart - 1, prevStart = (prevEnd > 0 ? normalized.lastIndexOf('\n', prevEnd - 1) : -1) + 1
    if (!isPlain(prevStart, prevEnd)) break
    trailingLines.push(normalized.slice(prevStart, prevEnd).trim())
    blockStart = prevStart
  }
  trailingLines.reverse()
  const head = blockStart > 0 ? normalized.slice(0, blockStart - 1) : '', trailing = trailingLines.join(' ')
  if (trailingLines.some(startsBoardAction)) {
    return <div className={cls}>{head ? markdownBlocks(head, 'md', true) : null}{parseMarkdownLines(trailingLines, 'md-t', true, 0, 0, tail).nodes}</div>
  }
  return <div className={cls}>{head ? markdownBlocks(head, 'md', true) : null}<p data-board-hint={standaloneBoardHint(trailing) || undefined}>{inlinePieces(trailing)}{tail}</p></div>
})
