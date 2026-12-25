// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Consent-gated desktop self-update from GitHub releases (Electron-free, port-injected). */

import { createHash } from 'node:crypto'
import { access, mkdir, readdir, rm, writeFile } from 'node:fs/promises'
import { constants, createWriteStream } from 'node:fs'
import { basename, dirname, join } from 'node:path'
import { mkdtempSafe } from './safeTmp.js'

export const RELEASES_REPOSITORY = 'erfanzar/Xerxes-Agents'
/**
 * Where this build looks for newer versions of itself, or null to leave updating alone. Builds
 * from this branch are not published there, and installing the next upstream release over one
 * would silently replace it. Point this at the repository that publishes these builds once there is one.
 */
export const UPDATE_REPOSITORY: string | null = null
export const NO_UPDATES_MESSAGE = 'This build does not update itself. Install a newer build to update.'
const MAX_NOTES_CHARS = 12_000

export interface ReleaseAsset { readonly name: string; readonly url: string; readonly size: number; readonly sha256?: string }
export interface AvailableRelease {
  readonly version: string; readonly tag: string; readonly notes: string
  readonly publishedAt?: string; readonly pageUrl: string; readonly asset?: ReleaseAsset
}
export type UpdateCheck =
  | { readonly kind: 'current'; readonly version: string }
  | { readonly kind: 'available'; readonly release: AvailableRelease }

type Fetch = (url: string, init?: RequestInit) => Promise<Response>

/** Compare dotted numeric versions ("0.6.10" > "0.6.9"); prereleases sort before releases. */
export function compareVersions(left: string, right: string): number {
  const parse = (v: string) => {
    const [core = '', pre] = v.replace(/^v/i, '').split('-', 2)
    return { parts: core.split('.').map(p => Number.parseInt(p, 10) || 0), pre }
  }
  const a = parse(left), b = parse(right)
  for (let i = 0; i < Math.max(a.parts.length, b.parts.length); i++) {
    const diff = (a.parts[i] ?? 0) - (b.parts[i] ?? 0)
    if (diff !== 0) return diff
  }
  if (a.pre && !b.pre) return -1
  if (!a.pre && b.pre) return 1
  return (a.pre ?? '').localeCompare(b.pre ?? '')
}

export const installerAssetName = (version: string, platform: string, arch: string): string | undefined =>
  platform === 'darwin' ? `Xerxes-Agents-${version}-macOS-${arch === 'arm64' ? 'arm64' : 'x64'}.dmg` : undefined

/** Ask GitHub for the latest release and whether it is newer than this app. */
export async function checkForAppUpdate(options: {
  readonly currentVersion: string; readonly platform: string; readonly arch: string
  readonly fetch: Fetch; readonly repository?: string; readonly signal?: AbortSignal
}): Promise<UpdateCheck> {
  const repo = options.repository ?? RELEASES_REPOSITORY
  const res = await options.fetch(`https://api.github.com/repos/${repo}/releases/latest`, {
    headers: { Accept: 'application/vnd.github+json', 'User-Agent': 'xerxes-agents-desktop' },
    ...(options.signal ? { signal: options.signal } : {}),
  })
  if (!res.ok) throw new Error(`GitHub answered ${res.status} when checking for an update`)
  const body: unknown = await res.json()
  if (!body || typeof body !== 'object') throw new Error('GitHub returned an unreadable release')
  const rel = body as Record<string, unknown>
  const tag = typeof rel.tag_name === 'string' ? rel.tag_name : '', version = tag.replace(/^v/i, '')
  if (!/^\d+\.\d+\.\d+/.test(version)) throw new Error(`The latest release has an unexpected tag: ${tag || '(none)'}`)
  if (rel.draft === true || rel.prerelease === true || compareVersions(version, options.currentVersion) <= 0) {
    return { kind: 'current', version: options.currentVersion }
  }
  const wanted = installerAssetName(version, options.platform, options.arch)
  const assets = Array.isArray(rel.assets) ? rel.assets.filter((i): i is Record<string, unknown> => Boolean(i) && typeof i === 'object') : []
  const match = wanted ? assets.find(i => i.name === wanted) : undefined
  const digest = typeof match?.digest === 'string' && /^sha256:[0-9a-f]{64}$/i.test(match.digest) ? match.digest.slice(7).toLowerCase() : undefined
  const notes = typeof rel.body === 'string' ? rel.body.trim() : ''
  return {
    kind: 'available',
    release: {
      version, tag, notes: notes.length > MAX_NOTES_CHARS ? `${notes.slice(0, MAX_NOTES_CHARS - 1)}…` : notes,
      ...(typeof rel.published_at === 'string' ? { publishedAt: rel.published_at } : {}),
      pageUrl: typeof rel.html_url === 'string' ? rel.html_url : `https://github.com/${repo}/releases/tag/${tag}`,
      ...(match && typeof match.browser_download_url === 'string' && typeof match.size === 'number'
        ? { asset: { name: String(match.name), url: match.browser_download_url, size: match.size, ...(digest ? { sha256: digest } : {}) } } : {}),
    },
  }
}

export interface InstallPorts {
  readonly fetch: Fetch
  readonly run: (argv: readonly string[]) => Promise<string>
  readonly spawnDetached: (argv: readonly string[]) => void
}
export interface InstallOptions {
  readonly asset: ReleaseAsset; readonly appBundle: string; readonly pid: number
  readonly ports: InstallPorts; readonly onProgress?: (received: number, total: number) => void; readonly signal?: AbortSignal
}

export function appBundleOf(executablePath: string): string | undefined {
  const index = executablePath.indexOf('.app/Contents/')
  return index > 0 ? executablePath.slice(0, index + 4) : undefined
}

/** Download, verify and stage the new app, then arm the detached swap script. */
export async function installAppUpdate(options: InstallOptions): Promise<void> {
  const { asset, appBundle, ports } = options, parent = dirname(appBundle)
  try { await access(parent, constants.W_OK) }
  catch { throw new Error(`${parent} is not writable by this user, so the app cannot replace itself. Download the update from the release page instead.`) }
  const work = await mkdtempSafe('xerxes-update-'), dmg = join(work, asset.name), mount = join(work, 'mount')
  let mounted = false
  try {
    const res = await ports.fetch(asset.url, { headers: { 'User-Agent': 'xerxes-agents-desktop' }, ...(options.signal ? { signal: options.signal } : {}) })
    if (!res.ok || !res.body) throw new Error(`The download failed (${res.status})`)
    const hash = createHash('sha256'), file = createWriteStream(dmg), reader = res.body.getReader()
    let received = 0
    try {
      for (;;) {
        const { done, value } = await reader.read()
        if (done) break
        hash.update(value); received += value.byteLength
        if (!file.write(value)) await new Promise<void>(resolve => file.once('drain', () => resolve()))
        options.onProgress?.(received, asset.size)
      }
    } finally {
      await new Promise<void>((resolve, reject) => file.end((err?: Error | null) => err ? reject(err) : resolve()))
    }
    if (received !== asset.size) throw new Error(`The download is incomplete (${received} of ${asset.size} bytes)`)
    if (asset.sha256 && hash.digest('hex') !== asset.sha256) throw new Error('The download does not match the checksum GitHub published for it')
    options.signal?.throwIfAborted()
    await mkdir(mount)
    await ports.run(['hdiutil', 'attach', '-nobrowse', '-readonly', '-noautoopen', '-mountpoint', mount, dmg])
    mounted = true
    const bundleName = (await readdir(mount)).find(n => n.endsWith('.app'))
    if (!bundleName) throw new Error('The installer does not contain an app')
    const staged = join(work, 'staged', basename(appBundle))
    await mkdir(dirname(staged), { recursive: true })
    await ports.run(['ditto', join(mount, bundleName), staged])
    await ports.run(['hdiutil', 'detach', mount, '-quiet'])
    mounted = false
    await ports.run(['codesign', '--verify', '--deep', '--strict', staged])
    options.signal?.throwIfAborted()
    const script = join(work, 'swap.sh')
    await writeFile(script, swapScript(options.pid, appBundle, staged, work), { mode: 0o700 })
    ports.spawnDetached(['/bin/sh', script])
  } catch (error) {
    if (mounted) await ports.run(['hdiutil', 'detach', mount, '-force', '-quiet']).catch(() => undefined)
    await rm(work, { recursive: true, force: true })
    throw error
  }
}

const quote = (v: string) => `'${v.replaceAll("'", `'\\''`)}'`

/** Waits for the app to exit, swaps the bundle (restoring the old one on failure), relaunches. */
export function swapScript(pid: number, appBundle: string, staged: string, work: string): string {
  const target = quote(appBundle), previous = quote(`${appBundle}.previous`), next = quote(staged)
  return ['#!/bin/sh', `while kill -0 ${pid} 2>/dev/null; do sleep 0.5; done`, `rm -rf ${previous}`,
    `if mv ${target} ${previous} && mv ${next} ${target}; then`, `  rm -rf ${previous}`, 'else',
    `  [ -d ${target} ] || mv ${previous} ${target}`, 'fi', `open ${target}`, `rm -rf ${quote(work)}`, ''].join('\n')
}
