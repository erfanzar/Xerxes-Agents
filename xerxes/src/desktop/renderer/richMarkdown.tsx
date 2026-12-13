// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ReactElement, ReactNode } from 'react'
import { createElement, memo, useEffect, useState } from 'react'

import { classOf, getLowlight, HIGHLIGHT_LIMIT, type HastNode } from './codeHighlight.js'
import { CopyButton } from './CopyButton.js'
import { readDocumentTheme, subscribeDocumentTheme } from './pageVisibility.js'

function lruGet<V>(cache: Map<string, V>, key: string): V | undefined {
  const v = cache.get(key)
  if (v !== undefined) { cache.delete(key); cache.set(key, v) }
  return v
}

function lruSet<V>(cache: Map<string, V>, key: string, value: V, limit: number): void {
  if (cache.has(key)) cache.delete(key)
  else if (cache.size >= limit) { const first = cache.keys().next().value; if (first !== undefined) cache.delete(first) }
  cache.set(key, value)
}

const HIGHLIGHT_CACHE_LIMIT = 192
const highlightCache = new Map<string, ReactNode>()

function hastToReact(nodes: readonly HastNode[], prefix: string): ReactNode[] {
  const out: ReactNode[] = new Array(nodes.length)
  for (let i = 0; i < nodes.length; i += 1) {
    const node = nodes[i]!
    if (node.type === 'text') { out[i] = node.value ?? ''; continue }
    if (node.type !== 'element') { out[i] = null; continue }
    const key = `${prefix}${i}`, kids = node.children, className = classOf(node.properties?.className)
    if (!kids || kids.length === 0) out[i] = createElement('span', { key, className })
    else if (kids.length === 1 && kids[0]!.type === 'text') out[i] = createElement('span', { key, className }, kids[0]!.value ?? '')
    else out[i] = createElement('span', { key, className }, ...hastToReact(kids, `${key}-`))
  }
  return out
}

export function highlightCode(code: string, language: string): ReactNode {
  const lang = language.toLowerCase()
  if (!lang || code.length > HIGHLIGHT_LIMIT) return code
  const hl = getLowlight()
  if (!hl.registered(lang)) return code
  const cacheKey = `${lang}\0${code}`
  const cached = lruGet(highlightCache, cacheKey)
  if (cached !== undefined) return cached
  try {
    const nodes = hastToReact(hl.highlight(lang, code).children, 'h')
    lruSet(highlightCache, cacheKey, nodes, HIGHLIGHT_CACHE_LIMIT)
    return nodes
  } catch { return code }
}

type KatexApi = (typeof import('katex'))['default']
let katexApi: KatexApi | null = null
let katexLoad: Promise<KatexApi> | undefined

function getSyncKatex(): KatexApi | null {
  if (katexApi) return katexApi
  if (process.env.NODE_ENV !== 'production' && typeof window === 'undefined') {
    const req = (import.meta as { require?: (id: string) => unknown }).require
    if (req) {
      const mod = req('katex') as { default?: KatexApi } | KatexApi
      katexApi = ('default' in mod && mod.default ? mod.default : mod) as KatexApi
    }
  }
  return katexApi
}

const loadKatex = (): Promise<KatexApi> => katexApi ? Promise.resolve(katexApi) : (katexLoad ??= import('katex').then(m => (katexApi = m.default)))

const MATH_TAGS = new Set([
  'math', 'semantics', 'mrow', 'mi', 'mn', 'mo', 'ms', 'mtext', 'mspace', 'mstyle', 'mpadded', 'mphantom', 'menclose',
  'msup', 'msub', 'msubsup', 'mfrac', 'msqrt', 'mroot', 'mover', 'munder', 'munderover', 'mtable', 'mtr', 'mtd', 'mlabeledtr',
])
const MATH_ATTRS = new Set([
  'mathvariant', 'stretchy', 'fence', 'separator', 'lspace', 'rspace', 'linethickness', 'displaystyle', 'scriptlevel',
  'accent', 'accentunder', 'columnalign', 'rowalign', 'rowspacing', 'columnspacing', 'columnlines', 'rowlines', 'width',
  'height', 'depth', 'voffset', 'notation', 'minsize', 'maxsize', 'symmetric', 'largeop', 'movablelimits', 'mathcolor', 'display', 'xmlns',
])

interface MathNode { readonly tag: string; readonly attrs: Record<string, string>; readonly children: Array<MathNode | string> }

const ENTITY: Record<string, string> = { amp: '&', lt: '<', gt: '>', quot: '"', apos: "'" }
function decodeEntities(text: string): string {
  if (!text.includes('&')) return text
  return text.replace(/&(#x[0-9a-f]+|#\d+|amp|lt|gt|quot|apos);/gi, (raw, name: string) => {
    if (name[0] === '#') {
      const code = name[1] === 'x' || name[1] === 'X' ? Number.parseInt(name.slice(2), 16) : Number.parseInt(name.slice(1), 10)
      return Number.isFinite(code) && code > 0 && code <= 0x10ffff ? String.fromCodePoint(code) : ''
    }
    return ENTITY[name.toLowerCase()] ?? raw
  })
}

export function parseMathMarkup(markup: string): MathNode {
  const root: MathNode = { tag: '#root', attrs: {}, children: [] }, stack: MathNode[] = [root]
  for (const m of markup.matchAll(/<(\/?)([a-zA-Z][\w-]*)((?:\s+[\w:-]+="[^"]*")*)\s*(\/?)>|([^<]+)/g)) {
    const top = stack[stack.length - 1]!
    if (m[5] !== undefined) { top.children.push(decodeEntities(m[5])); continue }
    const tag = m[2]!.toLowerCase()
    if (m[1]) { if (stack.length > 1 && top.tag === tag) stack.pop(); continue }
    const attrs: Record<string, string> = {}
    if (m[3]) for (const a of m[3].matchAll(/([\w:-]+)="([^"]*)"/g)) attrs[a[1]!.toLowerCase()] = decodeEntities(a[2]!)
    const node: MathNode = { tag, attrs, children: [] }
    top.children.push(node)
    if (!m[4]) stack.push(node)
  }
  return root
}

function mathToReact(node: MathNode | string, key: string): ReactNode {
  if (typeof node === 'string') return node
  if (node.tag === 'annotation' || node.tag === 'annotation-xml') return null
  const children = node.children.map((c, i) => mathToReact(c, `${key}-${i}`))
  if (!MATH_TAGS.has(node.tag)) return children
  const props: Record<string, string> = { key }
  for (const [n, v] of Object.entries(node.attrs)) if (MATH_ATTRS.has(n)) props[n] = v
  return createElement(node.tag, props, ...children)
}

const MATH_CACHE_LIMIT = 192
const mathCache = new Map<string, ReactNode | null>()

function renderMathSync(tex: string, display: boolean, api: KatexApi): ReactNode | null {
  const cacheKey = `${display ? '1' : '0'}\0${tex}`
  const cached = lruGet(mathCache, cacheKey)
  if (cached !== undefined) return cached
  let rendered: ReactNode | null
  try {
    rendered = mathToReact(parseMathMarkup(api.renderToString(tex, {
      output: 'mathml', displayMode: display, throwOnError: false, trust: false, strict: 'ignore', maxExpand: 500, maxSize: 50,
    })), 'm')
  } catch { rendered = null }
  if (tex.length <= 4096) lruSet(mathCache, cacheKey, rendered, MATH_CACHE_LIMIT)
  return rendered
}

export const MathView = memo(function MathView({ tex, display }: { tex: string; display: boolean }): ReactElement {
  const [, setReady] = useState(() => getSyncKatex() !== null)
  const api = getSyncKatex()
  useEffect(() => {
    if (api) return
    let live = true
    void loadKatex().then(() => { if (live) setReady(true) }).catch(() => {})
    return () => { live = false }
  }, [api])
  const rendered = api ? renderMathSync(tex, display, api) : null
  if (!display) return <span className="md__math" title={tex}>{rendered ?? <code>{tex}</code>}</span>
  return <figure className="md__mathblock"><div className="md__mathbody">{rendered ?? <code>{tex}</code>}</div><CopyButton text={tex} label="Copy TeX" /></figure>
})

type MermaidApi = (typeof import('mermaid'))['default']
let mermaidLoad: Promise<MermaidApi> | undefined
let mermaidSequence = 0
const MERMAID_SETTLE_MS = 300, MERMAID_SOURCE_LIMIT = 50_000, MERMAID_CACHE_LIMIT = 64
const mermaidCache = new Map<string, string>()

async function renderMermaid(source: string, themeKey: string): Promise<string> {
  if (source.length > MERMAID_SOURCE_LIMIT) throw new Error('This diagram is too large to draw here.')
  const cacheKey = `${themeKey}\0${source}`, cached = lruGet(mermaidCache, cacheKey)
  if (cached !== undefined) return cached
  const mermaid = await (mermaidLoad ??= import('mermaid').then(m => m.default))
  mermaid.initialize({
    startOnLoad: false, securityLevel: 'strict', htmlLabels: false, suppressErrorRendering: true,
    theme: themeKey === 'light' ? 'neutral' : 'dark', fontFamily: 'ui-sans-serif, -apple-system, BlinkMacSystemFont, sans-serif',
  })
  const { svg } = await mermaid.render(`xerxes-mermaid-${++mermaidSequence}`, source)
  const url = `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`
  lruSet(mermaidCache, cacheKey, url, MERMAID_CACHE_LIMIT)
  return url
}

type MermaidState = { readonly kind: 'pending' } | { readonly kind: 'ready'; readonly url: string } | { readonly kind: 'error'; readonly message: string }

export const MermaidBlock = memo(function MermaidBlock({ source }: { source: string }): ReactElement {
  const [theme, setTheme] = useState<'dark' | 'light'>(() => readDocumentTheme())
  useEffect(() => subscribeDocumentTheme(() => setTheme(readDocumentTheme())), [])
  const [state, setState] = useState<MermaidState>(() => {
    const cached = lruGet(mermaidCache, `${theme}\0${source}`)
    return cached !== undefined ? { kind: 'ready', url: cached } : { kind: 'pending' }
  })
  const [showSource, setShowSource] = useState(false)
  useEffect(() => {
    const cached = lruGet(mermaidCache, `${theme}\0${source}`)
    if (cached !== undefined) { setState({ kind: 'ready', url: cached }); return }
    let live = true
    const timer = setTimeout(() => {
      renderMermaid(source, theme).then(
        url => { if (live) setState({ kind: 'ready', url }) },
        (err: unknown) => { if (live) setState({ kind: 'error', message: err instanceof Error ? err.message.split('\n')[0] ?? 'Could not draw it' : 'Could not draw it' }) },
      )
    }, MERMAID_SETTLE_MS)
    return () => { live = false; clearTimeout(timer) }
  }, [source, theme])
  return (
    <figure className="md__codewrap md__mermaid" data-state={state.kind}>
      <figcaption className="md__codebar">
        <span className="md__lang">Diagram</span>
        <span className="md__codeactions">
          <button type="button" className="copybtn" aria-pressed={showSource} onClick={() => setShowSource(v => !v)}>{showSource ? 'Diagram' : 'Source'}</button>
          <CopyButton text={source} label="Copy diagram source" />
        </span>
      </figcaption>
      {showSource || state.kind !== 'ready' ? (
        <>
          {state.kind === 'error' && !showSource && <p className="md__mermaid-note" role="status">Could not draw this diagram: {state.message}</p>}
          {state.kind === 'pending' && !showSource && <p className="md__mermaid-note" role="status">Drawing the diagram…</p>}
          <pre className="md__code" data-lang="mermaid"><code>{source}</code></pre>
        </>
      ) : <div className="md__mermaid-view"><img src={state.url} alt="Diagram" draggable={false} /></div>}
    </figure>
  )
})
