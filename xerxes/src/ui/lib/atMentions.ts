// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import * as path from 'node:path'

export const AT_MENTION_TRIGGERS = ['@file:', '@folder:', '@diff', '@staged', '@git:', '@url:'] as const
const DEFAULT_GIT_REFS = ['HEAD', 'main', 'master', 'develop'] as const
const MENTION_TOKEN_RE = /@(?:file|folder|git|url):[^\s]+|@diff\b|@staged\b/g

export type AtMentionTrigger = (typeof AT_MENTION_TRIGGERS)[number]
export type AtMentionKind = 'diff' | 'file' | 'folder' | 'git' | 'staged' | 'unknown' | 'url'
export type AtMentionPathKind = 'directory' | 'file'
export type GitDiffMode = 'staged' | 'unstaged'

export interface ParsedAtMention { readonly cursor: number; readonly remainder: string; readonly start: number; readonly textBeforeToken: string; readonly trigger: '@' | AtMentionTrigger }
export interface AtMentionCompletion { readonly display: string; readonly kind: 'file' | 'folder' | 'git' | 'trigger'; readonly replacement: string; readonly replaceStart: number }
export interface AtMentionPathInfo { readonly kind: AtMentionPathKind; readonly path: string }
export interface AtMentionDirectoryEntry { readonly name: string; readonly path: string }
export interface AtMentionFileSystemPort {
  inspect(path: string): Promise<AtMentionPathInfo | undefined>
  readDirectory(path: string): Promise<readonly AtMentionDirectoryEntry[]>
  readTextFile(path: string): Promise<string>
}
export interface AtMentionGitPort {
  diff(workspaceRoot: string, mode: GitDiffMode): Promise<string>
  logOne(workspaceRoot: string, ref: string): Promise<string>
  listRefs?(workspaceRoot: string): Promise<readonly string[]>
}
export interface AtMentionOptions { readonly fileSystem: AtMentionFileSystemPort; readonly git?: AtMentionGitPort; readonly maxResults?: number; readonly workspaceRoot: string }
export interface ExpandedAtMention { readonly error: string; readonly kind: AtMentionKind; readonly payload: string; readonly token: string }

const compareStrings = (a: string, b: string) => (a < b ? -1 : a > b ? 1 : 0)
const errMsg = (e: unknown) => (e instanceof Error && e.message ? e.message : String(e))
const errExpansion = (token: string, kind: AtMentionKind, error: string): ExpandedAtMention => ({ token, kind, payload: '', error })
const isSafeEntry = (e: AtMentionDirectoryEntry) => Boolean(e.name) && e.name !== '.' && e.name !== '..' && !e.name.includes('/') && !e.name.includes('\\')

function isWithinWorkspace(root: string, candidate: string): boolean {
  if (!path.isAbsolute(root) || !path.isAbsolute(candidate)) return false
  const rel = path.relative(root, candidate)
  return rel === '' || (!rel.startsWith(`..${path.sep}`) && rel !== '..' && !path.isAbsolute(rel))
}

function workspacePath(root: string, input: string): string | undefined {
  const candidate = path.isAbsolute(input) ? path.normalize(input) : path.resolve(root, input)
  return isWithinWorkspace(root, candidate) ? candidate : undefined
}

function relativeWorkspacePath(root: string, target: string): string | undefined {
  if (!isWithinWorkspace(root, target)) return undefined
  const rel = path.relative(root, target)
  return rel && rel !== '.' ? rel.split(path.sep).join('/') : undefined
}

function completionLimit(value: number | undefined): number {
  const limit = value ?? 30
  if (!Number.isInteger(limit) || limit < 1) throw new RangeError('maxResults must be a positive integer')
  return limit
}

async function workspaceRoot(options: AtMentionOptions): Promise<AtMentionPathInfo> {
  const root = await options.fileSystem.inspect(options.workspaceRoot)
  if (!root) throw new Error('workspace root not found')
  if (root.kind !== 'directory') throw new Error('workspace root is not a directory')
  if (!path.isAbsolute(root.path)) throw new Error('filesystem port returned a non-absolute workspace path')
  return root
}

async function safelyInspectContained(candidate: string, root: AtMentionPathInfo, fs: AtMentionFileSystemPort): Promise<AtMentionPathInfo | undefined> {
  if (!path.isAbsolute(candidate)) return undefined
  try {
    const info = await fs.inspect(candidate)
    return info && path.isAbsolute(info.path) && isWithinWorkspace(root.path, info.path) ? info : undefined
  } catch { return undefined }
}

export function parseAtMentionToken(text: string, cursor = text.length): ParsedAtMention | undefined {
  if (!Number.isInteger(cursor) || cursor < 0 || cursor > text.length) return undefined
  const before = text.slice(0, cursor), start = before.lastIndexOf('@')
  if (start < 0) return undefined
  const span = before.slice(start)
  if (/\s/.test(span)) return undefined
  const trigger = AT_MENTION_TRIGGERS.find(t => span.startsWith(t)) ?? '@'
  return { cursor, trigger, remainder: span.slice(trigger.length), start, textBeforeToken: before.slice(0, start) }
}

export const atMentionTokens = (text: string): string[] => [...text.matchAll(MENTION_TOKEN_RE)].map(m => m[0])

export async function completeAtMention(text: string, options: AtMentionOptions, cursor = text.length): Promise<AtMentionCompletion[]> {
  const parsed = parseAtMentionToken(text, cursor)
  if (!parsed) return []
  if (parsed.trigger === '@') {
    return AT_MENTION_TRIGGERS.map(trigger => ({ kind: 'trigger', display: trigger, replacement: trigger, replaceStart: parsed.start }))
  }
  if (parsed.trigger === '@file:' || parsed.trigger === '@folder:') {
    const wantedKind: AtMentionPathKind = parsed.trigger === '@file:' ? 'file' : 'directory'
    try {
      const root = await workspaceRoot(options), parent = path.dirname(parsed.remainder)
      const basePath = workspacePath(root.path, parent === '.' ? '' : parent)
      const base = basePath && isWithinWorkspace(root.path, basePath) ? await safelyInspectContained(basePath, root, options.fileSystem) : undefined
      if (!base || base.kind !== 'directory') return []
      const stem = path.basename(parsed.remainder).toLowerCase(), max = completionLimit(options.maxResults)
      const sorted = [...(await options.fileSystem.readDirectory(base.path))]
        .filter(e => isSafeEntry(e) && (!stem || e.name.toLowerCase().startsWith(stem)))
        .sort((a, b) => compareStrings(a.name, b.name))
      const results: AtMentionCompletion[] = []
      for (const entry of sorted) {
        const info = await safelyInspectContained(entry.path, root, options.fileSystem)
        if (!info || info.kind !== wantedKind) continue
        const rel = relativeWorkspacePath(root.path, info.path)
        if (!rel) continue
        const isDir = info.kind === 'directory'
        results.push({ kind: isDir ? 'folder' : 'file', display: entry.name + (isDir ? '/' : ''), replacement: rel + (isDir ? '/' : ''), replaceStart: parsed.start + parsed.trigger.length })
        if (results.length >= max) break
      }
      return results
    } catch { return [] }
  }
  if (parsed.trigger === '@git:') {
    const refs: string[] = [...DEFAULT_GIT_REFS]
    if (options.git?.listRefs) {
      try { refs.push(...(await options.git.listRefs((await workspaceRoot(options)).path))) } catch { /* fall back to static refs */ }
    }
    const prefix = parsed.remainder.toLowerCase(), max = completionLimit(options.maxResults), seen = new Set<string>(), results: AtMentionCompletion[] = []
    for (const ref of refs) {
      if (!ref || seen.has(ref) || (prefix && !ref.toLowerCase().startsWith(prefix))) continue
      seen.add(ref)
      results.push({ kind: 'git', display: ref, replacement: ref, replaceStart: parsed.start + parsed.trigger.length })
      if (results.length >= max) break
    }
    return results
  }
  return []
}

export async function expandAtMention(token: string, options: AtMentionOptions): Promise<ExpandedAtMention> {
  if (token === '@diff' || token === '@staged') {
    const kind = token === '@diff' ? 'diff' : 'staged'
    if (!options.git) return errExpansion(token, kind, 'git port not configured')
    try { return { token, kind, payload: await options.git.diff((await workspaceRoot(options)).path, kind === 'staged' ? 'staged' : 'unstaged'), error: '' } }
    catch (e) { return errExpansion(token, kind, errMsg(e)) }
  }
  if (token.startsWith('@git:')) {
    if (!options.git) return errExpansion(token, 'git', 'git port not configured')
    try { return { token, kind: 'git', payload: await options.git.logOne((await workspaceRoot(options)).path, token.slice(5)), error: '' } }
    catch (e) { return errExpansion(token, 'git', errMsg(e)) }
  }
  if (token.startsWith('@url:')) return { token, kind: 'url', payload: token.slice(5), error: '' }
  if (token.startsWith('@file:') || token.startsWith('@folder:')) {
    const requestedKind: AtMentionKind = token.startsWith('@file:') ? 'file' : 'folder'
    const rawPath = token.slice(requestedKind === 'file' ? 6 : 8)
    try {
      const root = await workspaceRoot(options), candidate = workspacePath(root.path, rawPath)
      if (!candidate) return errExpansion(token, requestedKind, 'escapes workspace root')
      const target = await options.fileSystem.inspect(candidate)
      if (!target) return errExpansion(token, requestedKind, 'not found')
      if (!path.isAbsolute(target.path)) return errExpansion(token, requestedKind, 'filesystem port returned a non-absolute path')
      if (!isWithinWorkspace(root.path, target.path)) return errExpansion(token, requestedKind, 'escapes workspace root')
      if (target.kind === 'file') return { token, kind: 'file', payload: await options.fileSystem.readTextFile(target.path), error: '' }
      const entries = await options.fileSystem.readDirectory(target.path)
      return { token, kind: 'folder', payload: entries.filter(isSafeEntry).map(e => e.name).sort(compareStrings).join('\n'), error: '' }
    } catch (e) { return errExpansion(token, requestedKind, errMsg(e)) }
  }
  return errExpansion(token, 'unknown', 'unrecognized trigger')
}

export async function expandAtMentionsInText(text: string, options: AtMentionOptions): Promise<ExpandedAtMention[]> {
  const out: ExpandedAtMention[] = []
  for (const token of atMentionTokens(text)) out.push(await expandAtMention(token, options))
  return out
}
