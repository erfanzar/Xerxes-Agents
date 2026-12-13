// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Shallow line-by-line syntax tokenizer and grammar lookup for the file editor. */

export type TokenKind = 'comment' | 'string' | 'number' | 'keyword' | 'plain'
export interface Token { readonly kind: TokenKind; readonly text: string }
interface Syntax { readonly comment: readonly string[]; readonly keywords: ReadonlySet<string> }

const words = (t: string): ReadonlySet<string> => new Set(t.split(/\s+/).filter(Boolean))
const LANGUAGES: Record<string, Syntax> = {
  c: { comment: ['//'], keywords: words('if else for while do switch case break continue return function const let var class extends implements interface type enum import export from as default new this super try catch finally throw async await yield of in instanceof typeof void null undefined true false static public private protected readonly abstract declare namespace module keyof satisfies package func go defer struct map chan select fn impl trait mut pub use crate match where loop self Self None Some Ok Err int long float double char bool boolean string') },
  hash: { comment: ['#'], keywords: words('def class if elif else for while return import from as with try except finally raise pass break continue lambda yield async await in is not and or None True False self global nonlocal assert del') },
  shell: { comment: ['#'], keywords: words('if then else elif fi for while do done case esac function in return export local set unset echo exit') },
  data: { comment: ['#'], keywords: words('true false null') },
  none: { comment: [], keywords: new Set() },
}
const EXTENSIONS: Record<string, keyof typeof LANGUAGES> = {
  ts: 'c', tsx: 'c', js: 'c', jsx: 'c', mjs: 'c', cjs: 'c', go: 'c', rs: 'c', c: 'c', h: 'c', cc: 'c', cpp: 'c', hpp: 'c', java: 'c', kt: 'c', swift: 'c', cs: 'c', css: 'c', scss: 'c', json: 'c', jsonc: 'c',
  py: 'hash', pyi: 'hash', rb: 'hash', sh: 'shell', bash: 'shell', zsh: 'shell', toml: 'data', yaml: 'data', yml: 'data', ini: 'data', cfg: 'data', conf: 'data', env: 'data',
}
const GRAMMARS: Record<string, string> = {
  py: 'python', pyi: 'python', ts: 'typescript', tsx: 'typescript', mts: 'typescript', cts: 'typescript',
  js: 'javascript', jsx: 'javascript', mjs: 'javascript', cjs: 'javascript', json: 'json', jsonc: 'json',
  go: 'go', rs: 'rust', c: 'c', h: 'c', cc: 'cpp', cpp: 'cpp', hpp: 'cpp', java: 'java', kt: 'kotlin', swift: 'swift',
  cs: 'csharp', rb: 'ruby', php: 'php', css: 'css', scss: 'scss', less: 'less', html: 'xml', xml: 'xml', svg: 'xml',
  md: 'markdown', sh: 'bash', bash: 'bash', zsh: 'bash', yaml: 'yaml', yml: 'yaml', toml: 'ini', ini: 'ini', cfg: 'ini',
  sql: 'sql', diff: 'diff', patch: 'diff', lua: 'lua', pl: 'perl', r: 'r', graphql: 'graphql',
}

const fileExt = (name: string): string => (name.includes('.') ? name.split('.').pop()!.toLowerCase() : '')

export function grammarFor(path: string): string {
  const name = path.split('/').pop() ?? ''
  if (name === 'Makefile') return 'makefile'
  if (/^(Dockerfile|\.env.*)$/.test(name)) return 'bash'
  return GRAMMARS[fileExt(name)] ?? ''
}

export function syntaxFor(path: string): Syntax {
  const name = path.split('/').pop() ?? ''
  if (/^(Dockerfile|Makefile|\.gitignore|\.dockerignore)$/.test(name)) return LANGUAGES.shell!
  return LANGUAGES[EXTENSIONS[fileExt(name)] ?? 'none']!
}

export function tokenize(line: string, syntax: Syntax): Token[] {
  const out: Token[] = []
  let plain = '', i = 0
  const flush = (): void => { if (plain) { out.push({ kind: 'plain', text: plain }); plain = '' } }
  const push = (kind: TokenKind, text: string): void => { flush(); out.push({ kind, text }) }
  while (i < line.length) {
    const rest = line.slice(i)
    if (syntax.comment.some(m => rest.startsWith(m)) || (rest.startsWith('/*') && syntax.comment.includes('//'))) { push('comment', rest); break }
    const q = rest[0]
    if (q === '"' || q === "'" || q === '`') {
      let end = 1
      while (end < rest.length && rest[end] !== q) end += rest[end] === '\\' ? 2 : 1
      const len = Math.min(end + 1, rest.length)
      push('string', rest.slice(0, len)); i += len; continue
    }
    const word = /^[A-Za-z_$][\w$]*/.exec(rest)
    if (word) { if (syntax.keywords.has(word[0])) push('keyword', word[0]); else plain += word[0]; i += word[0].length; continue }
    const num = /^(0x[\da-fA-F_]+|\d[\d_]*(\.\d+)?([eE][+-]?\d+)?)/.exec(rest)
    if (num && !/[\w$]$/.test(plain)) { push('number', num[0]); i += num[0].length; continue }
    plain += q; i += 1
  }
  flush()
  return out
}
