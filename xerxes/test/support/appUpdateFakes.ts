// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash } from 'node:crypto'
import { dirname, join } from 'node:path'
import type { BundleProbe, PathKind, UpdateLocations } from '../../src/update/appUpdate.js'
import { RUNTIME_BUILD_ID_RELATIVE, RUNTIME_CLI_RELATIVE, UPDATE_HELPER_RELATIVE, XERXES_APP_DIR, XERXES_BUNDLE_ID } from '../../src/update/appUpdate.js'

export interface FakeBundle {
  version: string; buildId: string; cli: string; helper?: string; valid?: boolean; identifier?: string
  designated?: string; cdhash?: string; authority?: string; gatekeeper?: boolean; quarantined?: boolean; bytes?: number
}

export const INSTALLED = `/Applications/${XERXES_APP_DIR}`
export const STAGING = '/Users/owner/.xerxes/app-update/staged'
export const CANDIDATE = `${STAGING}/build-1/${XERXES_APP_DIR}`
export const DESIGNATED = 'identifier "dev.xerxes.agents" and certificate leaf = H"f8794d46"'

const plist = (id: string, version: string) => `<?xml version="1.0" encoding="UTF-8"?>\n<plist version="1.0"><dict>\n<key>CFBundleIdentifier</key>\n<string>${id}</string>\n<key>CFBundleShortVersionString</key>\n<string>${version}</string>\n</dict></plist>\n`

/** In-memory read-only probe. Each bundle is a dir with plist, cli, build-id and optional helper. */
export function fakeProbe(bundles: Map<string, FakeBundle>, opts: { free?: number; writable?: boolean; symlinks?: Set<string>; extraStaged?: string[] } = {}): BundleProbe & { files: Map<string, string> } {
  const files = new Map<string, string>(), dirs = new Set<string>([STAGING])
  const addDir = (p: string) => { for (let d = p; d !== '/' && d !== '.'; d = dirname(d)) dirs.add(d) }
  for (const [path, b] of bundles) {
    addDir(path)
    files.set(join(path, 'Contents/Info.plist'), plist(b.identifier ?? XERXES_BUNDLE_ID, b.version))
    files.set(join(path, RUNTIME_CLI_RELATIVE), b.cli)
    files.set(join(path, RUNTIME_BUILD_ID_RELATIVE), `${b.buildId}\n`)
    if (b.helper !== undefined) files.set(join(path, UPDATE_HELPER_RELATIVE), b.helper)
    for (const f of files.keys()) if (f.startsWith(path + '/')) addDir(dirname(f))
  }
  for (const extra of opts.extraStaged ?? []) addDir(join(STAGING, extra, XERXES_APP_DIR))
  const bundleAt = (app: string) => { const b = bundles.get(app); if (!b) throw new Error(`no bundle ${app}`); return b }
  return {
    files,
    async node(p) { return `1:${Number.parseInt(bundleAt(p).buildId.slice(0, 8), 16)}` },
    async kind(p): Promise<PathKind | undefined> { return opts.symlinks?.has(p) ? 'symlink' : files.has(p) ? 'file' : dirs.has(p) ? 'dir' : undefined },
    async realpath(p) { return opts.symlinks?.has(p) ? '/elsewhere' + p : p },
    async list(dir) { return [...new Set([...dirs].filter(d => dirname(d) === dir).map(d => d.slice(dir.length + 1)))] },
    async readText(p) { const t = files.get(p); if (t === undefined) throw new Error('ENOENT'); return t },
    async sha256(p) { const t = files.get(p); if (t === undefined) throw new Error('ENOENT'); return createHash('sha256').update(t).digest('hex') },
    async codesign(app) {
      const b = bundleAt(app)
      return { valid: b.valid !== false, detail: b.valid === false ? 'invalid signature' : 'valid', identifier: b.identifier ?? XERXES_BUNDLE_ID,
        cdhash: b.cdhash ?? createHash('sha1').update(b.cli + b.buildId).digest('hex'), designated: b.designated ?? DESIGNATED, authority: b.authority ?? 'Xerxes Agents Local Signing' }
    },
    async gatekeeper(app) { const b = bundleAt(app); return b.gatekeeper === false ? { accepted: false, origin: b.authority ?? 'Xerxes Agents Local Signing', detail: 'rejected' } : { accepted: true, detail: 'accepted' } },
    async quarantined(app) { return bundleAt(app).quarantined === true },
    async bundleBytes(app) { return bundleAt(app).bytes ?? 400 * 1024 * 1024 },
    async freeBytes() { return opts.free ?? 50 * 1024 * 1024 * 1024 },
    async writable() { return opts.writable !== false },
  }
}

export const locations = (over: Partial<UpdateLocations> = {}): UpdateLocations => ({
  platform: 'darwin', runningApp: INSTALLED, approvedInstalls: [INSTALLED, `/Users/owner/Applications/${XERXES_APP_DIR}`], stagingRoot: STAGING, ...over,
})

export const installedBundle = (over: Partial<FakeBundle> = {}): FakeBundle => ({ version: '0.10.4', buildId: '561c7d4612e23e8d', cli: 'old-cli', helper: 'old-helper', gatekeeper: true, ...over })
export const candidateBundle = (over: Partial<FakeBundle> = {}): FakeBundle => ({ version: '0.10.5', buildId: '7a1b2c3d4e5f6071', cli: 'new-cli', helper: 'new-helper', gatekeeper: true, ...over })
export const pair = (inst: Partial<FakeBundle> = {}, cand: Partial<FakeBundle> = {}) => new Map([[INSTALLED, installedBundle(inst)], [CANDIDATE, candidateBundle(cand)]])
