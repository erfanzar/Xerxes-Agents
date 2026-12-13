// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdir, readdir, readFile, rename, rm, stat, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { ValidationError } from '../core/errors.js'
import { xerxesHome } from '../core/paths.js'

export const ARTIFACT_KINDS = ['markdown', 'html', 'code', 'text'] as const
export const READONLY_ARTIFACT_KINDS = ['image'] as const
export type WritableArtifactKind = typeof ARTIFACT_KINDS[number]
export type ArtifactKind = WritableArtifactKind | typeof READONLY_ARTIFACT_KINDS[number]

export const MAX_ARTIFACT_CONTENT_BYTES = 2 * 1024 * 1024
export const MAX_ARTIFACT_TITLE_CHARS = 200
export const MAX_ARTIFACTS_PER_SESSION = 200
export const MAX_ARTIFACT_LANGUAGE_CHARS = 40
const MAX_ARTIFACT_FILE_BYTES = MAX_ARTIFACT_CONTENT_BYTES * 6 + 64 * 1024
const SESSION_ID_PATTERN = /^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$/
const ARTIFACT_ID_PATTERN = /^[a-z0-9]{6,32}$/

export interface Artifact {
  readonly id: string
  readonly title: string
  readonly kind: ArtifactKind
  readonly language?: string
  readonly content: string
  readonly created_at: string
  readonly updated_at: string
  readonly pinned: boolean
  readonly version: number
}

export type ArtifactSummary = Omit<Artifact, 'content'> & { readonly size: number }
export interface ArtifactDraft { readonly title: string; readonly kind?: ArtifactKind; readonly language?: string; readonly content: string }
export interface ArtifactRevision { readonly title?: string; readonly kind?: ArtifactKind; readonly language?: string; readonly content: string }
export interface ArtifactStoreOptions { readonly root?: string; readonly now?: () => Date }

export const isArtifactKind = (value: unknown): value is WritableArtifactKind =>
  typeof value === 'string' && (ARTIFACT_KINDS as readonly string[]).includes(value)

export class ArtifactStore {
  readonly root: string
  private readonly now: () => Date
  private readonly locks = new Map<string, Promise<void>>()

  constructor(options: ArtifactStoreOptions = {}) {
    this.root = options.root ?? join(xerxesHome(), 'artifacts')
    this.now = options.now ?? (() => new Date())
  }

  async create(sessionId: string, draft: ArtifactDraft): Promise<Artifact> {
    const title = checkTitle(draft.title)
    const kind = draft.kind ?? 'markdown'
    if (!isArtifactKind(kind)) throw new ValidationError('kind', `must be one of ${ARTIFACT_KINDS.join(', ')}`, kind)
    const language = checkLanguage(draft.language)
    const content = checkContent(draft.content)
    return this.locked(sessionId, async dir => {
      const { artifacts, names } = await loadAll(dir)
      if (artifacts.length >= MAX_ARTIFACTS_PER_SESSION) {
        throw new ValidationError('artifacts', `this session already holds the maximum of ${MAX_ARTIFACTS_PER_SESSION} artifacts; update an existing one instead`)
      }
      const stamp = this.now().toISOString()
      let id: string
      do { id = crypto.randomUUID().replaceAll('-', '').slice(0, 10) } while (names.has(id))
      const artifact: Artifact = {
        id, title, kind, ...(language === undefined ? {} : { language }), content,
        created_at: stamp, updated_at: stamp, pinned: false, version: 1,
      }
      await writeArtifact(dir, artifact)
      return artifact
    })
  }

  async update(sessionId: string, id: string, revision: ArtifactRevision): Promise<Artifact> {
    const title = revision.title === undefined ? undefined : checkTitle(revision.title)
    if (revision.kind !== undefined && !isArtifactKind(revision.kind)) {
      throw new ValidationError('kind', `must be one of ${ARTIFACT_KINDS.join(', ')}`, revision.kind)
    }
    const language = checkLanguage(revision.language)
    const content = checkContent(revision.content)
    return this.locked(sessionId, async dir => {
      const current = await readArtifact(dir, id)
      if (!current) throw new ValidationError('id', `no artifact ${id} in this session`, id)
      const next: Artifact = {
        ...current,
        ...(title === undefined ? {} : { title }),
        ...(revision.kind === undefined ? {} : { kind: revision.kind }),
        ...(language === undefined ? {} : { language }),
        content, updated_at: this.now().toISOString(), version: current.version + 1,
      }
      await writeArtifact(dir, next)
      return next
    })
  }

  async pin(sessionId: string, id: string, pinned: boolean): Promise<ArtifactSummary | undefined> {
    return this.locked(sessionId, async dir => {
      const current = await readArtifact(dir, id)
      if (!current) return undefined
      const next: Artifact = { ...current, pinned }
      if (current.pinned !== pinned) await writeArtifact(dir, next)
      return summaryOf(next)
    })
  }

  async read(sessionId: string, id: string): Promise<Artifact | undefined> {
    return readArtifact(this.sessionDirectory(sessionId), id)
  }

  async list(sessionId: string): Promise<readonly ArtifactSummary[]> {
    const { artifacts } = await loadAll(this.sessionDirectory(sessionId))
    return artifacts.map(summaryOf).sort((a, b) =>
      a.pinned !== b.pinned ? (a.pinned ? -1 : 1)
        : a.updated_at !== b.updated_at ? (a.updated_at < b.updated_at ? 1 : -1)
          : a.id < b.id ? -1 : a.id > b.id ? 1 : 0)
  }

  private sessionDirectory(sessionId: string): string {
    if (typeof sessionId !== 'string' || !SESSION_ID_PATTERN.test(sessionId)) {
      throw new ValidationError('session_id', 'is not a valid session id', sessionId)
    }
    return join(this.root, sessionId)
  }

  private async locked<T>(sessionId: string, work: (directory: string) => Promise<T>): Promise<T> {
    const dir = this.sessionDirectory(sessionId)
    const run = (this.locks.get(dir) ?? Promise.resolve()).then(() => work(dir))
    const tail = run.then(() => undefined, () => undefined)
    this.locks.set(dir, tail)
    try { return await run } finally { if (this.locks.get(dir) === tail) this.locks.delete(dir) }
  }
}

export function summaryOf(artifact: Artifact): ArtifactSummary {
  const { content, ...rest } = artifact
  return { ...rest, size: Buffer.byteLength(content, 'utf8') }
}

function checkTitle(v: unknown): string {
  if (typeof v !== 'string' || !v.trim()) throw new ValidationError('title', 'must be a non-empty string', v)
  const t = v.trim()
  if (t.length > MAX_ARTIFACT_TITLE_CHARS) throw new ValidationError('title', `must be at most ${MAX_ARTIFACT_TITLE_CHARS} characters`, t.length)
  return t
}

function checkLanguage(v: unknown): string | undefined {
  if (v === undefined) return undefined
  if (typeof v !== 'string') throw new ValidationError('language', 'must be a string', v)
  const lang = v.trim()
  if (!lang) return undefined
  if (lang.length > MAX_ARTIFACT_LANGUAGE_CHARS) throw new ValidationError('language', `must be at most ${MAX_ARTIFACT_LANGUAGE_CHARS} characters`, lang.length)
  return lang
}

function checkContent(v: unknown): string {
  if (typeof v !== 'string' || !v.trim()) throw new ValidationError('content', 'must be a non-empty string', typeof v)
  const bytes = Buffer.byteLength(v, 'utf8')
  if (bytes > MAX_ARTIFACT_CONTENT_BYTES) throw new ValidationError('content', `is ${bytes} bytes; the limit is ${MAX_ARTIFACT_CONTENT_BYTES} bytes (2 MiB)`, bytes)
  return v
}

async function loadAll(dir: string): Promise<{ artifacts: Artifact[]; names: Set<string> }> {
  let entries: string[]
  try { entries = await readdir(dir) } catch (e) { if (isMissing(e)) return { artifacts: [], names: new Set() }; throw e }
  const ids = entries.filter(n => n.endsWith('.json')).map(n => n.slice(0, -5)).filter(id => ARTIFACT_ID_PATTERN.test(id))
  const loaded = await Promise.all(ids.map(id => readArtifact(dir, id)))
  return { artifacts: loaded.filter((a): a is Artifact => a !== undefined), names: new Set(ids) }
}

async function readArtifact(dir: string, id: string): Promise<Artifact | undefined> {
  if (typeof id !== 'string' || !ARTIFACT_ID_PATTERN.test(id)) return undefined
  const path = join(dir, `${id}.json`)
  let raw: unknown
  try {
    const info = await stat(path)
    if (!info.isFile() || info.size > MAX_ARTIFACT_FILE_BYTES) return undefined
    raw = JSON.parse(await readFile(path, 'utf8'))
  } catch (e) { if (isMissing(e) || e instanceof SyntaxError) return undefined; throw e }
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) return undefined
  const r = raw as Record<string, unknown>
  const { title, kind, language, content, created_at, updated_at, pinned, version } = r
  if (r.id !== id || typeof title !== 'string' || !title.trim() || title.length > MAX_ARTIFACT_TITLE_CHARS || !isArtifactKind(kind)) return undefined
  if (language !== undefined && (typeof language !== 'string' || language.length > MAX_ARTIFACT_LANGUAGE_CHARS)) return undefined
  if (typeof content !== 'string' || Buffer.byteLength(content, 'utf8') > MAX_ARTIFACT_CONTENT_BYTES) return undefined
  if (!isTimestamp(created_at) || !isTimestamp(updated_at) || typeof pinned !== 'boolean') return undefined
  if (typeof version !== 'number' || !Number.isSafeInteger(version) || version < 1) return undefined
  return { id, title, kind, ...(typeof language === 'string' && language ? { language } : {}), content, created_at, updated_at, pinned, version }
}

async function writeArtifact(dir: string, artifact: Artifact): Promise<void> {
  await mkdir(dir, { recursive: true, mode: 0o700 })
  const tmp = join(dir, `.${artifact.id}.${crypto.randomUUID()}.tmp`)
  try {
    await writeFile(tmp, `${JSON.stringify(artifact, null, 2)}\n`, { mode: 0o600 })
    await rename(tmp, join(dir, `${artifact.id}.json`))
  } catch (e) { await rm(tmp, { force: true }); throw e }
}

const isTimestamp = (v: unknown): v is string => typeof v === 'string' && v.length <= 64 && !Number.isNaN(Date.parse(v))
const isMissing = (e: unknown): boolean => typeof e === 'object' && e !== null && (e as { code?: unknown }).code === 'ENOENT'
