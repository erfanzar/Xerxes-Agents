// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Shared syntax highlighter for chat code blocks and the file editor via
 * lowlight (highlight.js grammars). Grammars register lazily on first use.
 */

import { common, createLowlight } from 'lowlight'

type LowlightInstance = ReturnType<typeof createLowlight>
type CommonGrammarKey = keyof typeof common

const GRAMMAR_ALIAS: Readonly<Record<string, CommonGrammarKey>> = {
  ino: 'arduino', sh: 'bash', zsh: 'bash', h: 'c',
  cc: 'cpp', 'c++': 'cpp', 'h++': 'cpp', hpp: 'cpp', hh: 'cpp', hxx: 'cpp', cxx: 'cpp',
  cs: 'csharp', 'c#': 'csharp', patch: 'diff', golang: 'go', gql: 'graphql', toml: 'ini', jsp: 'java',
  js: 'javascript', jsx: 'javascript', mjs: 'javascript', cjs: 'javascript',
  jsonc: 'json', json5: 'json', kt: 'kotlin', kts: 'kotlin', pluto: 'lua',
  mk: 'makefile', mak: 'makefile', make: 'makefile', md: 'markdown', mkdown: 'markdown', mkd: 'markdown',
  mm: 'objectivec', objc: 'objectivec', 'obj-c': 'objectivec', 'obj-c++': 'objectivec', 'objective-c++': 'objectivec',
  pl: 'perl', pm: 'perl', text: 'plaintext', txt: 'plaintext',
  py: 'python', gyp: 'python', ipython: 'python', pycon: 'python-repl',
  rb: 'ruby', gemspec: 'ruby', podspec: 'ruby', thor: 'ruby', irb: 'ruby', rs: 'rust',
  console: 'shell', shellsession: 'shell', ts: 'typescript', tsx: 'typescript', mts: 'typescript', cts: 'typescript',
  vb: 'vbnet', html: 'xml', xhtml: 'xml', rss: 'xml', atom: 'xml', xjb: 'xml', xsd: 'xml', xsl: 'xml', plist: 'xml', wsf: 'xml', svg: 'xml', yml: 'yaml',
}

const GRAMMAR_DEPS: Readonly<Partial<Record<CommonGrammarKey, readonly CommonGrammarKey[]>>> = {
  javascript: ['xml', 'css', 'graphql'], markdown: ['xml'], 'php-template': ['xml', 'php'],
  'python-repl': ['python'], shell: ['bash'], typescript: ['xml', 'css', 'graphql'],
  xml: ['css', 'javascript'], yaml: ['ruby'],
}

let cachedLowlight: LowlightInstance | null = null
const loadedGrammars = new Set<string>()
let allCommonLoaded = false

function ensureGrammar(raw: LowlightInstance, name: string): boolean {
  if (raw.registered(name)) return true
  const key = GRAMMAR_ALIAS[name] ?? (Object.prototype.hasOwnProperty.call(common, name) ? (name as CommonGrammarKey) : undefined)
  if (!key) return false
  const load = (k: CommonGrammarKey): void => {
    if (loadedGrammars.has(k)) return
    loadedGrammars.add(k)
    const fn = common[k]
    if (fn) raw.register(k, fn)
    const deps = GRAMMAR_DEPS[k]
    if (deps) for (let i = 0; i < deps.length; i += 1) load(deps[i]!)
  }
  load(key)
  return raw.registered(name)
}

function ensureAllCommon(raw: LowlightInstance): void {
  if (allCommonLoaded) return
  allCommonLoaded = true
  for (const key of Object.keys(common) as CommonGrammarKey[]) {
    const fn = common[key]
    if (fn && !loadedGrammars.has(key)) { loadedGrammars.add(key); raw.register(key, fn) }
  }
}

/** Lazily register highlight.js common grammars on demand (single grammar per language). */
export function getLowlight(): LowlightInstance {
  if (cachedLowlight) return cachedLowlight
  const raw = createLowlight()
  const wrapped: LowlightInstance = {
    highlight: (name, value, options) => { ensureGrammar(raw, name.toLowerCase()); return raw.highlight(name, value, options) },
    highlightAuto: (value, options) => { ensureAllCommon(raw); return raw.highlightAuto(value, options) },
    listLanguages: () => { ensureAllCommon(raw); return raw.listLanguages() },
    register: raw.register,
    registerAlias: raw.registerAlias,
    registered: name => ensureGrammar(raw, name.toLowerCase()),
  }
  cachedLowlight = wrapped
  return wrapped
}

/** Above this, highlighting costs more than it gives; the code stays plain. */
export const HIGHLIGHT_LIMIT = 100_000
const HIGHLIGHT_LINES_CACHE_LIMIT = 64
const highlightLinesCache = new Map<string, LineSpan[][]>()

export interface HastNode {
  readonly type: string
  readonly value?: string
  readonly properties?: { readonly className?: unknown }
  readonly children?: readonly HastNode[]
}

export function classOf(value: unknown): string | undefined {
  if (Array.isArray(value)) return value.filter((item): item is string => typeof item === 'string').join(' ') || undefined
  return typeof value === 'string' ? value : undefined
}

export interface LineSpan { readonly text: string; readonly className?: string }

/**
 * The code as lines of classed spans, or null when the language is unknown,
 * the file is too large, or the grammar throws (the caller then falls back).
 * The spans of line N concatenate back to exactly line N of the input.
 */
export function highlightLines(code: string, language: string): LineSpan[][] | null {
  const lang = language.toLowerCase()
  if (!lang || code.length > HIGHLIGHT_LIMIT) return null
  const hl = getLowlight()
  if (!hl.registered(lang)) return null
  const cacheKey = `${lang}\0${code}`
  const cached = highlightLinesCache.get(cacheKey)
  if (cached !== undefined) {
    highlightLinesCache.delete(cacheKey)
    highlightLinesCache.set(cacheKey, cached)
    return cached
  }
  let nodes: readonly HastNode[]
  try { nodes = hl.highlight(lang, code).children } catch { return null }
  const lines: LineSpan[][] = [[]]
  const walk = (list: readonly HastNode[], classes: string): void => {
    for (let i = 0; i < list.length; i += 1) {
      const node = list[i]!
      if (node.type === 'text') {
        const val = node.value ?? ''
        let start = 0
        for (;;) {
          const nl = val.indexOf('\n', start)
          const part = nl < 0 ? val.slice(start) : val.slice(start, nl)
          if (part) lines[lines.length - 1]!.push(classes ? { text: part, className: classes } : { text: part })
          if (nl < 0) break
          lines.push([])
          start = nl + 1
        }
      } else if (node.type === 'element' && node.children?.length) {
        const own = classOf(node.properties?.className)
        walk(node.children, own ? (classes ? `${classes} ${own}` : own) : classes)
      }
    }
  }
  walk(nodes, '')
  if (highlightLinesCache.size >= HIGHLIGHT_LINES_CACHE_LIMIT) {
    const oldest = highlightLinesCache.keys().next().value
    if (oldest !== undefined) highlightLinesCache.delete(oldest)
  }
  highlightLinesCache.set(cacheKey, lines)
  return lines
}
