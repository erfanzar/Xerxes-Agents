// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash } from 'node:crypto'
import { constants } from 'node:fs'
import { access, lstat, open, readdir, realpath, statfs } from 'node:fs/promises'
import { join } from 'node:path'
import type { BundleProbe, CodeSignature, GatekeeperVerdict, PathKind } from './appUpdate.js'

/**
 * Read-only macOS probes. Only fixed system binaries with fixed verification
 * flags run; none of them changes trust, quarantine or signatures.
 */
const CODESIGN = '/usr/bin/codesign', SPCTL = '/usr/sbin/spctl', XATTR = '/usr/bin/xattr', DU = '/usr/bin/du'
const PROBE_TIMEOUT_MS = 120_000

async function run(argv: readonly string[], timeoutMs = PROBE_TIMEOUT_MS): Promise<{ code: number; out: string }> {
  const child = Bun.spawn([...argv], { stdin: 'ignore', stdout: 'pipe', stderr: 'pipe', env: { PATH: '/usr/bin:/bin:/usr/sbin:/sbin', LC_ALL: 'C' } })
  const timer = setTimeout(() => { try { child.kill('SIGKILL') } catch { /* gone */ } }, timeoutMs)
  try {
    const [stdout, stderr, code] = await Promise.all([new Response(child.stdout).text(), new Response(child.stderr).text(), child.exited])
    return { code, out: `${stdout}\n${stderr}`.slice(0, 64 * 1024) }
  } finally { clearTimeout(timer) }
}

export function parseCodesignDisplay(text: string): Pick<CodeSignature, 'identifier' | 'cdhash' | 'authority' | 'teamId'> {
  const line = (k: string) => new RegExp(`^${k}=(.+)$`, 'm').exec(text)?.[1]?.trim()
  const identifier = line('Identifier'), cdhash = line('CDHash'), authority = line('Authority'), team = line('TeamIdentifier')
  return { ...(identifier ? { identifier } : {}), ...(cdhash ? { cdhash } : {}), ...(authority ? { authority } : {}), ...(team && team !== 'not set' ? { teamId: team } : {}) }
}

/** Only the `designated => ...` line; the Executable= line differs by path and must not be compared. */
export function parseDesignated(text: string): string | undefined {
  return /^designated => (.+)$/m.exec(text)?.[1]?.trim() || undefined
}

export function parseSpctl(code: number, text: string): GatekeeperVerdict {
  const origin = /origin=(.+)$/m.exec(text)?.[1]?.trim()
  return { accepted: code === 0 && /: accepted/.test(text), ...(origin ? { origin } : {}), detail: text.trim().split('\n').slice(0, 3).join(' ').slice(0, 300) }
}

export function createMacBundleProbe(): BundleProbe {
  return {
    async node(path) {
      const s = await lstat(path, { bigint: true })
      if (!s.isDirectory() || await realpath(path) !== path) throw new Error('Not a canonical bundle directory')
      return `${s.dev}:${s.ino}`
    },
    async kind(path): Promise<PathKind | undefined> {
      try { const s = await lstat(path); return s.isSymbolicLink() ? 'symlink' : s.isDirectory() ? 'dir' : s.isFile() ? 'file' : 'other' }
      catch (e) { if (e instanceof Error && 'code' in e && e.code === 'ENOENT') return undefined; throw e }
    },
    realpath: path => realpath(path),
    async list(dir) { return readdir(dir) },
    async readText(path, maxBytes) {
      const fh = await open(path, 'r')
      try { const buf = Buffer.alloc(maxBytes); const { bytesRead } = await fh.read(buf, 0, maxBytes, 0); return buf.subarray(0, bytesRead).toString('utf8') }
      finally { await fh.close() }
    },
    async sha256(path, maxBytes) {
      const info = await lstat(path)
      if (!info.isFile() || info.size > maxBytes) throw new Error(`${path} is not a bounded regular file`)
      const hash = createHash('sha256'), fh = await open(path, 'r'), buf = Buffer.alloc(1024 * 1024)
      try {
        for (let pos = 0; ;) {
          const { bytesRead } = await fh.read(buf, 0, buf.length, pos)
          if (bytesRead === 0) break
          hash.update(buf.subarray(0, bytesRead)); pos += bytesRead
          if (pos > maxBytes) throw new Error(`${path} grew past its bound while hashing`)
        }
      } finally { await fh.close() }
      return hash.digest('hex')
    },
    async codesign(app) {
      const verify = await run([CODESIGN, '--verify', '--deep', '--strict', app])
      const display = await run([CODESIGN, '-dvvv', app])
      const req = await run([CODESIGN, '-d', '-r-', app])
      const designated = parseDesignated(req.out)
      return { valid: verify.code === 0 && display.code === 0 && req.code === 0, detail: verify.out.trim().slice(0, 300), ...parseCodesignDisplay(display.out), ...(designated ? { designated } : {}) }
    },
    async gatekeeper(app) { const r = await run([SPCTL, '--assess', '--type', 'execute', '-vv', app]); return parseSpctl(r.code, r.out) },
    async quarantined(app) {
      const r = await run([XATTR, app])
      if (r.code !== 0 || r.out.length >= 65536) throw new Error('Could not establish quarantine state')
      return r.out.split('\n').includes('com.apple.quarantine')
    },
    async bundleBytes(app) {
      const r = await run([DU, '-sk', app])
      const kb = Number(/^(\d+)/.exec(r.out.trim())?.[1])
      if (r.code !== 0 || !Number.isFinite(kb)) throw new Error('Could not measure the staged update')
      return kb * 1024
    },
    async freeBytes(dir) { const s = await statfs(dir); return Number(s.bavail) * Number(s.bsize) },
    async writable(dir) { try { await access(dir, constants.W_OK); return true } catch { return false } },
  }
}

/** Bundle digest exactly as the plan computes it; used by the helper at use time. */
export async function bundleDigest(path: string, probe: BundleProbe = createMacBundleProbe()): Promise<string> {
  const { inspectBundle } = await import('./appUpdate.js')
  return (await inspectBundle(path, probe)).digest
}

export const helperSourceIn = (app: string): string => join(app, 'Contents/Resources/runtime/update-helper.js')
