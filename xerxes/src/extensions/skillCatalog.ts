// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** The skills people can install from the app. Every file is pinned to a commit and checked against its Git hash. */

import { createHash } from 'node:crypto'
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { dirname, join, normalize, sep } from 'node:path'

import catalog from './skillCatalog.json'
import { installLocalSkill } from './localSkillInstall.js'

export interface SkillCatalogEntry {
  readonly name: string; readonly title: string; readonly description: string; readonly category: string
  /** `owner/name` on GitHub. */
  readonly repo: string
  /** The skill's folder in the repository. Empty for the root. */
  readonly path: string
  readonly commit: string; readonly license: string
  /** Path in the folder, Git blob hash, size, and 1 for an executable file. */
  readonly files: readonly (readonly [path: string, hash: string, size: number, executable?: number])[]
}
export type SkillDownload = (url: string, signal: AbortSignal) => Promise<Response>
export interface SkillCatalogInstallOptions { readonly root: string; readonly reserved: readonly string[]; readonly download?: SkillDownload; readonly entries?: readonly SkillCatalogEntry[] }

const PARALLEL_DOWNLOADS = 8
const DOWNLOAD_TIMEOUT_MS = 120_000
export const SKILL_CATALOG = (catalog as { skills: unknown }).skills as readonly SkillCatalogEntry[]

const encoded = (path: string): string => path.split('/').map(encodeURIComponent).join('/')
export const skillPageUrl = (entry: SkillCatalogEntry): string => `https://github.com/${entry.repo}/tree/${entry.commit}${entry.path ? `/${encoded(entry.path)}` : ''}`
const gitBlobHash = (content: Uint8Array): string => createHash('sha1').update(`blob ${content.byteLength}\0`).update(content).digest('hex')

/** Rows for the app. File lists stay here. */
export function skillCatalogRows(installed: ReadonlySet<string>): Record<string, unknown>[] {
  return SKILL_CATALOG.map(entry => ({
    name: entry.name, title: entry.title, description: entry.description, category: entry.category, repo: entry.repo, license: entry.license,
    url: skillPageUrl(entry), files: entry.files.length, bytes: entry.files.reduce((sum, file) => sum + file[2], 0), installed: installed.has(entry.name),
  }))
}

function target(folder: string, path: string): string {
  const file = normalize(join(folder, path))
  if (!file.startsWith(folder + sep)) throw new Error('The skill contains a file outside its folder')
  return file
}

/** Download a listed skill and install it for every project. Nothing is left behind when a step fails. */
export async function installCatalogSkill(name: string, options: SkillCatalogInstallOptions): Promise<string> {
  const entry = (options.entries ?? SKILL_CATALOG).find(row => row.name === name)
  if (!entry) throw new Error(`'${name}' is not in the skill list`)
  if (options.reserved.includes(name)) throw new Error(`You already have a skill named '${name}'`)
  const download = options.download ?? ((url, signal) => fetch(url, { signal, redirect: 'error' }))
  const signal = AbortSignal.timeout(DOWNLOAD_TIMEOUT_MS)
  const folder = join(await mkdtemp(join(tmpdir(), 'xerxes-skill-')), entry.name)
  try {
    const queue = [...entry.files]
    const worker = async (): Promise<void> => {
      for (let file = queue.shift(); file; file = queue.shift()) {
        const [path, hash, size, executable] = file
        const response = await download(`https://raw.githubusercontent.com/${entry.repo}/${entry.commit}/${encoded(entry.path ? `${entry.path}/${path}` : path)}`, signal)
        if (!response.ok) throw new Error(`GitHub answered ${response.status} for ${path}`)
        const content = new Uint8Array(await response.arrayBuffer())
        if (content.byteLength !== size || gitBlobHash(content) !== hash) throw new Error(`${path} is not the file that was checked for this list`)
        const destination = target(folder, path)
        await mkdir(dirname(destination), { recursive: true })
        await writeFile(destination, content, { mode: executable ? 0o755 : 0o644 })
      }
    }
    await Promise.all(Array.from({ length: PARALLEL_DOWNLOADS }, worker))
    return await installLocalSkill(folder, options.root, options.reserved)
  } catch (error) {
    if (signal.aborted) throw new Error('The download took too long. Check your connection and try again.')
    if (error instanceof TypeError) throw new Error('Could not reach GitHub. Check your connection and try again.')
    throw error
  } finally { await rm(dirname(folder), { recursive: true, force: true }) }
}
