// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { lstat } from 'node:fs/promises'
import { basename, dirname, join, relative, resolve, sep } from 'node:path'

import { isMissingFileError } from '../core/atomicFs.js'
import { isWithinRoot, WorkspacePathError, type WorkspacePathResolver } from './pathSafety.js'

interface IgnoreRule { readonly directory: string; readonly expression: RegExp; readonly basenameOnly: boolean; readonly directoryOnly: boolean; readonly negated: boolean }
interface DirectoryRules { readonly ignored: boolean; readonly rules: readonly IgnoreRule[] }
interface CachedRules { readonly mtimeMs: number; readonly ctimeMs: number; readonly size: number; readonly ino: number; readonly rules: readonly IgnoreRule[] }

const MAX_RULE_CACHE = 256
const ruleCache = new Map<string, CachedRules>()
const UTF8_ENCODER = new TextEncoder()
const POSIX_CLASSES: Readonly<Record<string, string>> = {
  alnum: 'A-Za-z0-9', alpha: 'A-Za-z', blank: ' \\t', cntrl: '\\x00-\\x1f\\x7f',
  digit: '0-9', graph: '\\x21-\\x7e', lower: 'a-z', print: '\\x20-\\x7e',
  punct: '\\x21-\\x2f\\x3a-\\x40\\x5b-\\x60\\x7b-\\x7e', space: ' \\t\\r\\n\\v\\f', upper: 'A-Z', xdigit: 'A-Fa-f0-9',
}

export class GitignoreMatcher {
  private readonly directories = new Map<string, Promise<DirectoryRules>>()
  private readonly files = new Map<string, Promise<string | undefined>>()

  private constructor(
    private readonly root: string,
    private readonly paths: WorkspacePathResolver,
    private readonly excludeRules: readonly IgnoreRule[],
  ) {}

  static async create(searchDirectory: string, paths: WorkspacePathResolver): Promise<GitignoreMatcher | undefined> {
    const boundary = await paths.resolve('.')
    for (let cur = searchDirectory; isWithinRoot(boundary, cur); cur = dirname(cur)) {
      try {
        const marker = await lstat(join(cur, '.git'))
        if (marker.isDirectory() || marker.isFile()) {
          const matcher = new GitignoreMatcher(cur, paths, [])
          let gitDir: string | undefined = join(cur, '.git')
          if (marker.isFile()) {
            const ptr = /^gitdir: (.+)\r?$/m.exec((await matcher.readOptional(gitDir)) ?? '')?.[1]?.trim()
            gitDir = ptr ? resolve(cur, ptr) : undefined
          }
          if (!gitDir) return matcher
          const common = (await matcher.readOptional(join(gitDir, 'commondir')))?.trim()
          const commonDir = common ? resolve(gitDir, common) : gitDir
          return new GitignoreMatcher(cur, paths, await matcher.loadRulesFile(join(commonDir, 'info/exclude'), cur))
        }
      } catch (error) { if (!isMissingFileError(error)) throw error }
      if (cur === boundary) break
    }
    return undefined
  }

  async isIgnored(candidate: string, directory: boolean): Promise<boolean> {
    if (!isWithinRoot(this.root, candidate)) return false
    const rel = relative(this.root, candidate)
    if (rel.split(sep).includes('.git')) return true
    if (!rel) return false
    if (directory) return (await this.directoryRules(candidate)).ignored
    const parent = await this.directoryRules(dirname(candidate))
    return parent.ignored || ignoredBy(parent.rules, candidate, false)
  }

  private directoryRules(directory: string): Promise<DirectoryRules> {
    let pending = this.directories.get(directory)
    if (!pending) this.directories.set(directory, (pending = this.loadDirectory(directory)))
    return pending
  }

  private async loadDirectory(directory: string): Promise<DirectoryRules> {
    const parent = directory === this.root ? { ignored: false, rules: this.excludeRules } : await this.directoryRules(dirname(directory))
    if (parent.ignored || (directory !== this.root && ignoredBy(parent.rules, directory, true))) return { ignored: true, rules: parent.rules }
    const local = await this.loadRulesFile(join(directory, '.gitignore'), directory)
    return { ignored: false, rules: local.length ? [...parent.rules, ...local] : parent.rules }
  }

  private async loadRulesFile(candidate: string, ruleDir: string): Promise<readonly IgnoreRule[]> {
    try {
      const st = await lstat(candidate)
      if (!st.isFile()) return []
      const checked = await this.paths.resolve(candidate)
      const key = `${checked}\0${ruleDir}`, hit = ruleCache.get(key)
      if (hit && hit.mtimeMs === st.mtimeMs && hit.ctimeMs === st.ctimeMs && hit.size === st.size && hit.ino === st.ino) {
        ruleCache.delete(key); ruleCache.set(key, hit); return hit.rules
      }
      const rules = parseRules(await Bun.file(checked).text(), ruleDir)
      ruleCache.delete(key)
      ruleCache.set(key, { mtimeMs: st.mtimeMs, ctimeMs: st.ctimeMs, size: st.size, ino: st.ino, rules })
      if (ruleCache.size > MAX_RULE_CACHE) { const k = ruleCache.keys().next().value; if (k !== undefined) ruleCache.delete(k) }
      return rules
    } catch (error) {
      if (error instanceof WorkspacePathError || isMissingFileError(error)) return []
      throw error
    }
  }

  private readOptional(candidate: string): Promise<string | undefined> {
    let pending = this.files.get(candidate)
    if (!pending) {
      pending = (async () => {
        try {
          if (!(await lstat(candidate)).isFile()) return undefined
          return await Bun.file(await this.paths.resolve(candidate)).text()
        } catch (error) {
          if (error instanceof WorkspacePathError || isMissingFileError(error)) return undefined
          throw error
        }
      })()
      this.files.set(candidate, pending)
    }
    return pending
  }
}

function ignoredBy(rules: readonly IgnoreRule[], candidate: string, directory: boolean): boolean {
  let ignored = false
  for (const r of rules) {
    if ((r.directoryOnly && !directory) || !isWithinRoot(r.directory, candidate)) continue
    const target = r.basenameOnly ? basename(candidate) : relative(r.directory, candidate).split(sep).join('/')
    if (r.expression.test(utf8Bytes(target))) ignored = !r.negated
  }
  return ignored
}

function parseRules(text: string, directory: string): IgnoreRule[] {
  const rules: IgnoreRule[] = []
  for (let line of text.replace(/^\uFEFF/, '').split('\n')) {
    line = trimTrailingSpaces(line.replace(/\r$/, ''))
    if (!line || line.startsWith('#')) continue
    const negated = line.startsWith('!')
    if (negated) line = line.slice(1)
    if (!line) continue
    const directoryOnly = line.endsWith('/')
    if (directoryOnly) line = line.slice(0, -1)
    const basenameOnly = !line.includes('/')
    if (line.startsWith('/')) line = line.slice(1)
    const source = line ? wildmatch(utf8Bytes(line)) : undefined
    if (source !== undefined) rules.push({ directory, expression: new RegExp(`^${source}$(?![\\s\\S])`), basenameOnly, directoryOnly, negated })
  }
  return rules
}

function trimTrailingSpaces(line: string): string {
  let end = line.length
  while (end > 0 && line[end - 1] === ' ') {
    let slashes = 0
    for (let i = end - 2; i >= 0 && line[i] === '\\'; i -= 1) slashes += 1
    if (slashes % 2 === 1) break
    end -= 1
  }
  return line.slice(0, end)
}

function wildmatch(pattern: string): string | undefined {
  let src = ''
  for (let i = 0; i < pattern.length; i += 1) {
    const ch = pattern[i]!
    if (ch === '\\') { if (++i === pattern.length) return undefined; src += literal(pattern[i]!) }
    else if (ch === '*') {
      let end = i + 1
      while (pattern[end] === '*') end += 1
      if (end - i >= 2 && (i === 0 || pattern[i - 1] === '/') && (end === pattern.length || pattern[end] === '/')) {
        src += pattern[end] === '/' ? (end += 1, '(?:[^/]+/)*') : '[\\s\\S]*'
      } else src += '[^/]*'
      i = end - 1
    } else if (ch === '?') src += '[^/]'
    else if (ch === '[') { const b = characterClass(pattern, i); if (!b) return undefined; src += b.source; i = b.end }
    else src += literal(ch)
  }
  return src
}

function characterClass(pattern: string, start: number): { source: string; end: number } | undefined {
  let i = start + 1
  const negated = pattern[i] === '!' || pattern[i] === '^'
  if (negated) i += 1
  let body = '', prev: string | undefined
  if (pattern[i] === ']') { body = '\\]'; prev = ']'; i += 1 }
  for (; i < pattern.length; i += 1) {
    const ch = pattern[i]!
    if (ch === ']') {
      if (!body) return undefined
      const source = `(?=[^/])[${negated ? '^' : ''}${body}]`
      try { new RegExp(source); return { source, end: i } } catch { return undefined }
    }
    if (ch === '-' && prev !== undefined && pattern[i + 1] !== ']') {
      if (++i === pattern.length || (pattern[i] === '\\' && ++i === pattern.length)) return undefined
      if (prev <= pattern[i]!) body += `-${classLiteral(pattern[i]!)}`
      prev = undefined
    } else if (ch === '\\') {
      if (++i === pattern.length) return undefined
      prev = pattern[i]!; body += classLiteral(prev)
    } else if (ch === '[' && pattern[i + 1] === ':') {
      const end = pattern.indexOf(':]', i + 2), exp = POSIX_CLASSES[pattern.slice(i + 2, end)]
      if (end === -1 || !exp) return undefined
      body += exp; prev = undefined; i = end + 1
    } else { body += classLiteral(ch); prev = ch }
  }
  return undefined
}

const utf8Bytes = (t: string): string => (!/[^\x00-\x7f]/.test(t) ? t : Array.from(UTF8_ENCODER.encode(t), b => String.fromCharCode(b)).join(''))
const literal = (ch: string): string => (/[\\^$.*+?()[\]{}|]/.test(ch) ? `\\${ch}` : ch)
const classLiteral = (ch: string): string => (/[\\\]\[\^-]/.test(ch) ? `\\${ch}` : ch)
