// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { readFile, rename } from 'node:fs/promises'
import { isAbsolute, join, resolve } from 'node:path'

import { sourceDaemonBuildId } from '../src/daemon/sourceBuild.js'

export const PACKAGE_DIR = resolve(import.meta.dir, '..')
export const REPO_ROOT = resolve(PACKAGE_DIR, '..')
export const DIST_DIR = join(PACKAGE_DIR, 'dist')

export function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

export async function readPackageVersion(pkgDir = PACKAGE_DIR, label = 'build'): Promise<string> {
  const manifest = JSON.parse(await readFile(join(pkgDir, 'package.json'), 'utf8')) as { readonly version?: unknown }
  const version = typeof manifest.version === 'string' ? manifest.version : ''
  if (!version) throw new Error(`${label} needs package.json version`)
  return version
}

export async function requireDaemonBuildId(
  pkgDir = PACKAGE_DIR,
  options: { readonly checkDistStamp?: boolean; readonly label?: string } = {},
): Promise<string> {
  const label = options.label ?? 'build'
  const buildId = await sourceDaemonBuildId(join(pkgDir, 'src'))
  if (!buildId) throw new Error(`${label} could not fingerprint daemon source`)
  if (options.checkDistStamp) {
    const stamp = Bun.file(join(pkgDir, 'dist', 'build-id'))
    if (!(await stamp.exists()) || (await stamp.text()).trim() !== buildId) {
      throw new Error('Runtime bundle is missing or stale. Run bun run --cwd xerxes build:desktop to build matching runtime and desktop bundles.')
    }
  }
  return buildId
}

export async function runBunBuild(
  config: Bun.BuildConfig & { readonly outfile?: string; readonly legalComments?: 'none' | 'inline' | 'eof' | 'linked' | 'external' },
  label: string,
  options: { readonly prodReactLabel?: string; readonly logMessageOnly?: boolean } = {},
): Promise<Bun.BuildOutput> {
  const result = await Bun.build(config as Bun.BuildConfig)
  if (!result.success) {
    for (const log of result.logs) console.error(options.logMessageOnly ? log.message : log)
    throw new Error(`${label} failed`)
  }
  if (options.prodReactLabel !== undefined) {
    for (const output of result.outputs) {
      if (output.path.endsWith('.js') && (await output.text()).includes('Download the React DevTools')) {
        throw new Error(`${options.prodReactLabel} contains development React`)
      }
    }
  }
  return result
}

export async function runCommand(command: readonly string[], options: { readonly cwd?: string; readonly label?: string } = {}): Promise<void> {
  const child = Bun.spawn([...command], {
    ...(options.cwd === undefined ? {} : { cwd: options.cwd }),
    stdout: 'inherit',
    stderr: 'inherit',
  })
  const exitCode = await child.exited
  if (exitCode !== 0) {
    throw new Error(options.label ? `${options.label} failed` : `${command[0]} exited with status ${exitCode}`)
  }
}

export async function cachedDownload(path: string, url: string, what: string, attempts = 4): Promise<Uint8Array> {
  const file = Bun.file(path)
  if (await file.exists()) return new Uint8Array(await file.arrayBuffer())
  let failure: unknown
  for (let attempt = 1; attempt <= attempts; attempt += 1) {
    try {
      const response = await fetch(url)
      if (!response.ok) throw new Error(`${what} download failed (${response.status})`)
      const bytes = new Uint8Array(await response.arrayBuffer())
      await Bun.write(`${path}.part`, bytes)
      await rename(`${path}.part`, path)
      return bytes
    } catch (error) {
      failure = error
      if (attempt < attempts) await Bun.sleep(attempt * 5_000)
    }
  }
  throw new Error(`${what} download failed after ${attempts} attempts: ${errorMessage(failure)}`)
}

export function resolveTuiOutput(root = PACKAGE_DIR): string {
  const override = process.env.XERXES_TUI_BUILD_OUT?.trim()
  return override ? (isAbsolute(override) ? override : resolve(root, override)) : resolve(root, 'dist/ui/entry.js')
}
