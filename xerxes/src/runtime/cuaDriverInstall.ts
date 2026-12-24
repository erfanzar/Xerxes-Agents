// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { constants as fsConstants, existsSync } from 'node:fs'
import { access, mkdir, mkdtemp, open, readFile, rename, rm, writeFile } from 'node:fs/promises'
import { homedir } from 'node:os'
import { dirname, join } from 'node:path'

import { errorMessage, isRecord } from '../core/parse.js'
import { xerxesHome } from '../daemon/paths.js'
import { CUA_DRIVER_APP, CUA_DRIVER_AUTO_INSTALL_ENV, CUA_DRIVER_QUIET_ENV, DEFAULT_CUA_DRIVER, driverSignatureArgs, parseDriverGrants, type CuaDriverGrants } from './cuaDriverConfig.js'
import { askDesktopForSetup, permissionSetupInbox, type SetupReason } from './permissionSetupInbox.js'
import { autoInstallDisabled, InstallCommandError, runCaptured, type CapturedRunner } from './companionInstall.js'

/**
 * CuaDriver is the only screen-control backend. Xerxes installs one tested release itself, instead of running the
 * vendor's install script, which also edits the shell PATH, registers itself with other agents and sends an event.
 */
export const CUA_DRIVER_VERSION = '0.84.1'
export { CUA_DRIVER_APP, CUA_DRIVER_AUTO_INSTALL_ENV, CUA_DRIVER_QUIET_ENV, DEFAULT_CUA_DRIVER, parseDriverGrants, type CuaDriverGrants }

export interface CuaDriverArchive { readonly root: string; readonly sha256: string; readonly url: string }
const archive = (arch: string, sha256: string): CuaDriverArchive => {
  const root = `cua-driver-rs-${CUA_DRIVER_VERSION}-darwin-${arch}`
  return { root, sha256, url: `https://github.com/trycua/cua/releases/download/cua-driver-rs-v${CUA_DRIVER_VERSION}/${root}.tar.gz` }
}
const ARCHIVES: Readonly<Record<string, CuaDriverArchive>> = {
  arm64: archive('arm64', '7e5dafe638814366f8d97bdb59eafbe06a5791503e05972e62941b68f13270a2'),
  x64: archive('x86_64', '5c71fc771ea2ab9b7928ca2807438fc9b4dbb152ab836f5d2a3c6eb5015951f1'),
}
const LSREGISTER = '/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister'
const MAX_ARCHIVE_BYTES = 256 * 1024 * 1024, DOWNLOAD_TIMEOUT_MS = 10 * 60_000, COMMAND_TIMEOUT_MS = 2 * 60_000

export class CuaDriverInstallError extends InstallCommandError {
  constructor(message: string) { super(message); this.name = 'CuaDriverInstallError' }
}
export interface CuaDriverInstallHost {
  readonly appPath?: string; readonly arch?: string; readonly archive?: CuaDriverArchive; readonly platform?: string
  /** CuaDriver's own settings file. */
  readonly configFile?: string
  /** True for an explicit install command, which ignores the automatic-install switches. */
  readonly explicit?: boolean
  readonly environment?: Readonly<Record<string, string | undefined>>
  readonly fetch?: (url: string, init: { readonly signal: AbortSignal }) => Promise<Response>
  readonly run?: CapturedRunner; readonly signal?: AbortSignal
  /** Opens CuaDriver's permission guide. */
  readonly openGuide?: (path: string) => void
  /** True when a running Desktop app takes over and shows the setup in its own window. */
  readonly askDesktop?: (reason: SetupReason) => Promise<boolean>
}
export interface CuaDriverInstallResult { readonly path: string; readonly status: 'installed' | 'present' | 'updated'; readonly warning?: string }

let installing: Promise<CuaDriverInstallResult> | undefined

/** Install or update the pinned CuaDriver. Concurrent callers share one attempt; a failed attempt can be retried. */
export function ensureCuaDriver(host: CuaDriverInstallHost = {}): Promise<CuaDriverInstallResult> {
  installing ??= install(host).finally(() => { installing = undefined })
  return installing
}

async function install(host: CuaDriverInstallHost): Promise<CuaDriverInstallResult> {
  if ((host.platform ?? process.platform) !== 'darwin') throw new CuaDriverInstallError('CuaDriver screen control is supported on macOS only')
  const app = host.appPath ?? CUA_DRIVER_APP, path = join(app, 'Contents', 'MacOS', 'cua-driver'), run = host.run ?? runCaptured
  const command = async (argv: readonly string[], failure: string): Promise<string> => {
    const result = await run(argv, COMMAND_TIMEOUT_MS, host.signal)
    if (result.code !== 0) throw new CuaDriverInstallError(`${failure}: ${result.output.trim().slice(-300) || `exit ${result.code}`}`)
    return result.output.trim()
  }
  const version = (bundle: string): Promise<string> =>
    command(['/usr/bin/plutil', '-extract', 'CFBundleShortVersionString', 'raw', '-o', '-', join(bundle, 'Contents', 'Info.plist')], 'Could not read the CuaDriver version')
  const verify = (bundle: string, failure: string): Promise<string> =>
    command(['/usr/bin/codesign', ...driverSignatureArgs(bundle)], failure)
  const current = async (): Promise<boolean> => {
    if (!existsSync(app)) return false
    await verify(app, `The signature of ${app} does not match its publisher. Xerxes did not replace it`)
    const installed = await version(app)
    if (!/^\d+\.\d+\.\d+(?:[-+][\w.-]+)?$/.test(installed)) throw new CuaDriverInstallError('Could not determine the installed CuaDriver version; no changes made')
    if (!atLeastPinned(installed)) return false
    if (!existsSync(path)) throw new CuaDriverInstallError(`CuaDriver is missing its executable at ${path}`)
    return true
  }

  if (await current()) return { path, status: 'present' }
  if (host.explicit !== true && autoInstallDisabled(host.environment ?? process.env, CUA_DRIVER_AUTO_INSTALL_ENV)) {
    throw new CuaDriverInstallError(`CuaDriver ${CUA_DRIVER_VERSION} is not installed and automatic install is off (${CUA_DRIVER_AUTO_INSTALL_ENV}). Run \`xerxes install --cua-driver\`.`)
  }
  const source = host.archive ?? ARCHIVES[host.arch ?? process.arch]
  if (!source) throw new CuaDriverInstallError(`CuaDriver has no macOS build for ${host.arch ?? process.arch}`)
  const existing = existsSync(app)
  const parent = dirname(app)
  try { await access(parent, fsConstants.W_OK) }
  catch { throw new CuaDriverInstallError(`${parent} is not writable by this account. Ask an administrator to run \`xerxes install --cua-driver\``) }

  // Staged beside the destination so the final step is one rename on the same volume.
  const staging = await mkdtemp(join(parent, '.xerxes-cua-driver-'))
  let keepStaging = false
  try {
    const file = join(staging, 'driver.tar.gz'), staged = join(staging, source.root, 'CuaDriver.app'), previous = join(staging, 'previous.app')
    await download(source, file, host)
    await command(['/usr/bin/tar', '-xzf', file, '-C', staging, `${source.root}/CuaDriver.app`], 'Could not unpack CuaDriver')
    await verify(staged, 'The CuaDriver signature is not valid')
    const stagedVersion = await version(staged)
    if (!atLeastPinned(stagedVersion)) throw new CuaDriverInstallError(`Expected CuaDriver ${CUA_DRIVER_VERSION}, found ${stagedVersion.slice(0, 40)}`)
    host.signal?.throwIfAborted()
    if (existing) {
      // Another runtime or a manual update may have finished during the download.
      if (await current()) return { path, status: 'present' }
      host.signal?.throwIfAborted()
      await run([path, 'stop'], 15_000).catch(() => undefined) // the old daemon would keep serving the old version
      await rename(app, previous)
    }
    try { await rename(staged, app) } catch (error) {
      if (existing) {
        keepStaging = true // never delete the user's copy if it cannot be put back
        await rename(previous, app)
        keepStaging = false
      } else if (await current()) return { path, status: 'present' } // another Xerxes process finished first
      throw error
    }
    const warnings: string[] = []
    const settle = async (argv: readonly string[], failure: string): Promise<void> => {
      try { await command(argv, failure) } catch (error) { warnings.push(errorMessage(error)) }
    }
    await settle([LSREGISTER, '-f', app], 'macOS did not register CuaDriver')
    if (!existing) {
      // A copy the user already had keeps the user's own choices.
      const quiet = ['/usr/bin/env', ...Object.entries(CUA_DRIVER_QUIET_ENV).map(([key, value]) => `${key}=${value}`), path]
      await settle([...quiet, 'telemetry', 'disable'], 'Could not turn off CuaDriver usage reporting')
      try { await saveUpdateChecksOff(host.configFile ?? join(homedir(), '.cua-driver', 'config.json')) }
      catch (error) { warnings.push(`Could not turn off CuaDriver update checks: ${errorMessage(error)}`) }
    }
    return { path, status: existing ? 'updated' : 'installed', ...(warnings.length ? { warning: warnings.join('; ') } : {}) }
  } catch (error) {
    if (error instanceof CuaDriverInstallError) throw error
    throw new CuaDriverInstallError(`Could not install CuaDriver: ${errorMessage(error)}`)
  } finally { if (!keepStaging) await rm(staging, { recursive: true, force: true }) }
}

/** `cua-driver config set` needs a running daemon, so the key is saved directly. Other keys and an earlier choice stay. */
async function saveUpdateChecksOff(file: string): Promise<void> {
  const saved: unknown = existsSync(file) ? JSON.parse(await readFile(file, 'utf8')) : {}
  if (!isRecord(saved)) throw new Error(`${file} is not a JSON object`)
  if (saved.update_check_enabled !== undefined) return
  await mkdir(dirname(file), { recursive: true })
  const temporary = `${file}.xerxes-${process.pid}`
  try {
    await writeFile(temporary, `${JSON.stringify({ ...saved, update_check_enabled: false }, null, 2)}\n`, { flag: 'wx', mode: 0o600 })
    await rename(temporary, file)
  } finally { await rm(temporary, { force: true }) }
}

function atLeastPinned(version: string): boolean {
  return /^\d+\.\d+\.\d+/.test(version) && Bun.semver.order(version, CUA_DRIVER_VERSION) >= 0
}

/** Stream to disk while hashing; nothing is unpacked unless the pinned checksum matches. */
async function download(source: CuaDriverArchive, file: string, host: CuaDriverInstallHost): Promise<void> {
  const timeout = AbortSignal.timeout(DOWNLOAD_TIMEOUT_MS), signal = host.signal ? AbortSignal.any([host.signal, timeout]) : timeout
  const response = await (host.fetch ?? ((url, init) => fetch(url, init)))(source.url, { signal })
  if (!response.ok || !response.body) throw new CuaDriverInstallError(`Could not download CuaDriver (HTTP ${response.status})`)
  const hash = new Bun.CryptoHasher('sha256'), out = await open(file, 'wx', 0o600)
  const reader = response.body.getReader()
  let bytes = 0
  try {
    for (;;) {
      signal.throwIfAborted()
      const { done, value } = await reader.read()
      if (done) break
      bytes += value.byteLength
      if (bytes > MAX_ARCHIVE_BYTES) throw new CuaDriverInstallError('The CuaDriver download is larger than expected')
      hash.update(value)
      await out.writeFile(value)
    }
  } finally {
    await reader.cancel().catch(() => undefined)
    await out.close()
  }
  if (hash.digest('hex') !== source.sha256) throw new CuaDriverInstallError('The CuaDriver download does not match its pinned checksum')
}

/** Never prompts, and never shows CuaDriver's window. */
export async function readCuaDriverGrants(path: string, run: CapturedRunner = runCaptured, signal?: AbortSignal): Promise<CuaDriverGrants> {
  const quiet = Object.entries(CUA_DRIVER_QUIET_ENV).map(([key, value]) => `${key}=${value}`)
  const status = await run(['/usr/bin/env', ...quiet, path, 'permissions', 'status', '--json'], 30_000, signal)
  return status.code === 0 ? parseDriverGrants(status.output) : 'unknown'
}

const askDesktop = (reason: SetupReason, path: string, signal?: AbortSignal, checkConsent?: () => void): Promise<boolean> =>
  askDesktopForSetup(permissionSetupInbox(xerxesHome(), path), reason, undefined, signal, checkConsent)

export interface CuaDriverSetupResult extends CuaDriverInstallResult {
  /** A permission is off: `desktop` handed setup to the Desktop app, `guide` opened CuaDriver's window. `skipped`: automatic setup is turned off. */
  readonly permissions: 'desktop' | 'guide' | 'ready' | 'skipped' | 'unknown'
}

/** Install the driver, then start its permission setup if a switch is still off. Only the user can turn the switches on. */
export async function setUpCuaDriver(host: CuaDriverInstallHost = {}): Promise<CuaDriverSetupResult> {
  const result = await ensureCuaDriver(host), run = host.run ?? runCaptured
  // An installed driver does not override the opt-out: no window may open by itself then.
  if (host.explicit !== true && autoInstallDisabled(host.environment ?? process.env, CUA_DRIVER_AUTO_INSTALL_ENV)) return { ...result, permissions: 'skipped' }
  const grants = await readCuaDriverGrants(result.path, run, host.signal)
  if (grants === 'unknown') return { ...result, permissions: 'unknown' }
  if (grants.accessibility && grants.screen) return { ...result, permissions: 'ready' }
  host.signal?.throwIfAborted()
  const reason = host.explicit === true ? 'use' : 'startup'
  const taken = await (host.askDesktop?.(reason) ?? askDesktop(reason, result.path, host.signal))
  host.signal?.throwIfAborted()
  if (taken) return { ...result, permissions: 'desktop' }
  // The installer and the runtime can both get here; one guide is enough.
  const open = await run(['/usr/bin/pgrep', '-f', `${result.path} permissions grant`], 5_000, host.signal)
  host.signal?.throwIfAborted()
  if (open.code === 1) (host.openGuide ?? openCuaDriverPermissions)(result.path)
  else if (open.code !== 0) throw new CuaDriverInstallError('Could not check whether the CuaDriver permission guide is already running')
  return { ...result, permissions: 'guide' }
}

/** An agent needs screen control now: show the setup in Desktop when it runs, otherwise in CuaDriver's own window. */
export async function requestCuaDriverSetup(path: string = DEFAULT_CUA_DRIVER, signal?: AbortSignal, checkConsent?: () => void): Promise<void> {
  const taken = await askDesktop('use', path, signal, checkConsent)
  signal?.throwIfAborted()
  checkConsent?.()
  if (!taken) openCuaDriverPermissions(path)
}

let granting: ReturnType<typeof Bun.spawn> | undefined

/**
 * Open CuaDriver's own window that walks the user through Accessibility and Screen Recording.
 * Only the user can turn those on. One window at a time; asking again after it closes reopens it.
 */
export function openCuaDriverPermissions(path: string = DEFAULT_CUA_DRIVER): void {
  if (granting && granting.exitCode === null && granting.signalCode === null) return
  granting = Bun.spawn([path, 'permissions', 'grant'], { env: { ...process.env, ...CUA_DRIVER_QUIET_ENV }, stdin: 'ignore', stdout: 'ignore', stderr: 'ignore' })
  granting.unref()
}
