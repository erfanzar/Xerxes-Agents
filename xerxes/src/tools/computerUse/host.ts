// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { existsSync } from 'node:fs'

import { ConfigurationError } from '../../core/errors.js'
import { errorMessage } from '../../core/parse.js'
import { MCPClient } from '../../mcp/client.js'
import { computerUseDisabled, computerUseFlag, resolveCuaDriverPath } from '../../runtime/cuaDriverConfig.js'
import { CUA_DRIVER_QUIET_ENV, DEFAULT_CUA_DRIVER, ensureCuaDriver, readCuaDriverGrants, requestCuaDriverSetup, type CuaDriverGrants } from '../../runtime/cuaDriverInstall.js'
import { ComputerUseSession, ComputerUseUnavailableError, type ComputerUsePort } from './backend.js'
import { CuaBackend, permissionsNeeded, type CuaDriverMcpPort } from './cuaBackend.js'
import { MCPClientCuaDriverPort } from './cuaDriverPort.js'
import { macInputActivity, macLastHidEventAt } from './inputSafety.js'
import { checkActiveScreenConsent, type ComputerUseToolsOptions } from './tool.js'

export { DEFAULT_CUA_DRIVER, computerUseDisabled }
/** 32 MiB image bound in backend.ts plus room for the accessibility tree and JSON framing. */
export const CUA_DRIVER_MAX_LINE_CHARS = 40 * 1024 * 1024
const DEFAULT_MAX_CAPTURE_EDGE = 1568, MIN_CAPTURE_EDGE = 256, MAX_CAPTURE_EDGE = 8_192
type Settings = Readonly<Record<string, unknown>>
type Environment = Readonly<Record<string, string | undefined>>

export interface MacOSComputerUseHostOptions {
  readonly inputActivity?: () => string
  readonly platform?: string
  readonly fileExists?: (path: string) => boolean
  readonly hostAvailable?: () => boolean
  readonly createDriver?: (path: string) => CuaDriverMcpPort
  /** Test seam: replaces the CuaDriver backend itself. */
  readonly createPort?: () => ComputerUsePort
  /** Installs the managed driver when it is missing or too old. */
  readonly ensureDriver?: () => Promise<unknown>
  /** Reads the managed driver's macOS permissions without starting its server. */
  readonly readGrants?: (path: string, signal?: AbortSignal) => Promise<CuaDriverGrants>
  /** Shows the permission setup to the user. */
  readonly requestSetup?: (path: string, signal?: AbortSignal, checkConsent?: () => void) => Promise<void>
}

export function resolveComputerUseMaxEdge(settings: Settings, environment: Environment = process.env): number {
  const raw = environment['XERXES_COMPUTER_USE_MAX_EDGE'] ?? settings['computer_use_max_edge']
  if (raw === undefined || raw === null || raw === '') return DEFAULT_MAX_CAPTURE_EDGE
  const value = typeof raw === 'number' ? raw : Number(String(raw).trim())
  if (!Number.isInteger(value) || value < MIN_CAPTURE_EDGE || value > MAX_CAPTURE_EDGE) {
    throw new ConfigurationError('computer_use_max_edge', `must be an integer between ${MIN_CAPTURE_EDGE} and ${MAX_CAPTURE_EDGE}; got ${JSON.stringify(raw)}`)
  }
  return value
}

/** Stop waiting when the caller cancels, without cancelling the shared install. */
function abortable<T>(work: Promise<T>, signal?: AbortSignal): Promise<T> {
  if (!signal) return work
  return new Promise<T>((resolve, reject) => {
    const abort = (): void => reject(new ComputerUseUnavailableError('Cancelled while CuaDriver was being installed'))
    if (signal.aborted) abort()
    signal.addEventListener('abort', abort, { once: true })
    work.then(resolve, reject).finally(() => signal.removeEventListener('abort', abort))
  })
}

/** One owner per runtime, outside runner/registry rebuilds. Construction never spawns. CuaDriver is the only backend. */
export class MacOSComputerUseHost {
  private driver: { path: string; port: CuaDriverMcpPort } | undefined
  private readonly sessions = new Map<string, ComputerUseSession>()
  private disposed = false

  constructor(private readonly options: MacOSComputerUseHostOptions = {}) {}

  toolOptions(settings: Settings, environment: Environment = process.env): ComputerUseToolsOptions | undefined {
    if (computerUseDisabled(settings, environment)) return undefined
    if (this.disposed) throw new ConfigurationError('computer_use', 'runtime computer-use host is disposed')
    const maxDimension = resolveComputerUseMaxEdge(settings, environment)
    const rawPath = resolveCuaDriverPath(settings, environment)
    const platform = this.options.platform ?? process.platform
    const forced = settings['computer_use_enabled'] === true || ['1', 'true', 'yes', 'on'].includes(computerUseFlag(environment))
    // A driver that is still installing does not hide the tool: the first call waits for it or reports why it failed.
    if (!forced && !(this.options.hostAvailable?.() ?? platform === 'darwin')) return undefined
    this.driver ??= { path: rawPath, port: this.options.createDriver?.(rawPath) ?? this.connectDriver(rawPath, platform, environment) }
    if (this.driver.path !== rawPath) {
      throw new ConfigurationError('computer_use_cua_driver', 'cannot change the driver path within a runtime; it owns one stdio connection')
    }
    const driver = this.driver.port, cfg = JSON.stringify([rawPath, maxDimension])
    const resolve = (owner: string): ComputerUseSession => {
      if (this.disposed) throw new ConfigurationError('computer_use', 'runtime computer-use host is disposed')
      const key = JSON.stringify([cfg, owner])
      let session = this.sessions.get(key)
      if (!session) {
        const checkConsent = (): void => checkActiveScreenConsent(native)
        const port: ComputerUsePort = this.options.createPort?.() ?? new CuaBackend(driver, {
          maxDimension, maxElements: 300, ownsDriver: false,
          checkConsent,
          ...(this.options.createDriver ? {} : { requestPermissions: (signal?: AbortSignal) => this.requestSetup(rawPath, signal, checkConsent) }),
        })
        const activity = this.options.inputActivity ?? macInputActivity
        const native = new ComputerUseSession({
          port,
          inputActivity: () => {
            checkActiveScreenConsent(native)
            const stamp = activity()
            // Native HID sampling can block while the owner revokes access.
            checkActiveScreenConsent(native)
            return stamp
          },
          ...(this.options.inputActivity ? {} : { lastHidEventAt: macLastHidEventAt }),
        })
        session = native
        this.sessions.set(key, session)
      }
      return session
    }
    return {
      requireOwner: true,
      session: resolve(JSON.stringify(['default', 'default'])),
      resolveSession: context => resolve(JSON.stringify([context.sessionId ?? 'default', context.agentId ?? 'default'])),
    }
  }

  private requestSetup(path: string, signal?: AbortSignal, checkConsent?: () => void): Promise<void> {
    return (this.options.requestSetup ?? requestCuaDriverSetup)(path, signal, checkConsent)
  }

  private connectDriver(path: string, platform: string, environment: Environment): CuaDriverMcpPort {
    const exists = this.options.fileExists ?? existsSync, ensure = this.options.ensureDriver ?? (() => ensureCuaDriver({ environment }))
    const readGrants = this.options.readGrants ?? ((driver: string, signal?: AbortSignal) => readCuaDriverGrants(driver, undefined, signal))
    let ready = false
    // The transport is shared, but authority belongs to the individual action that triggered this probe.
    const isProvisioned = async (signal?: AbortSignal, checkConsent?: () => void): Promise<boolean> => {
      if (platform !== 'darwin') return false
      if (ready && exists(path)) return true
      if (path !== DEFAULT_CUA_DRIVER && !exists(path)) return false
      checkConsent?.()
      try { if (path === DEFAULT_CUA_DRIVER) await abortable(ensure(), signal) } catch (error) {
        if (error instanceof ComputerUseUnavailableError) throw error
        throw new ComputerUseUnavailableError(`Screen control is not ready. ${errorMessage(error)}`, error)
      }
      // Starting the driver without its permissions makes it open its own window and System Settings by itself.
      checkConsent?.()
      const grants = await readGrants(path, signal)
      signal?.throwIfAborted()
      checkConsent?.()
      if (grants === 'unknown') throw new ComputerUseUnavailableError('Could not read CuaDriver permissions. Re-check macOS permissions in Xerxes Settings before retrying.')
      if (!(grants.accessibility && grants.screen)) throw await permissionsNeeded(() => this.requestSetup(path, signal, checkConsent))
      return (ready = true)
    }
    return new MCPClientCuaDriverPort(new MCPClient({
      name: 'xerxes-cua-driver', transport: 'stdio', command: path, args: ['mcp'], env: CUA_DRIVER_QUIET_ENV,
      timeoutMs: 30_000, maxLineChars: CUA_DRIVER_MAX_LINE_CHARS,
    }), { isProvisioned, onReset: () => { ready = false }, timeoutMs: 30_000 })
  }

  async dispose(): Promise<void> {
    this.disposed = true
    try { await this.driver?.port.stop?.() }
    finally {
      try { await Promise.all([...this.sessions.values()].map(s => s.stop())) }
      finally { this.sessions.clear() }
    }
  }
}

/** Standalone convenience; long-lived runtimes should own MacOSComputerUseHost. */
export function createMacOSComputerUseToolOptions(
  settings: Settings,
  environment: Environment = process.env,
  hostAvailable?: () => boolean,
): (ComputerUseToolsOptions & { readonly dispose: () => Promise<void> }) | undefined {
  const host = new MacOSComputerUseHost(hostAvailable ? { hostAvailable } : {})
  const options = host.toolOptions(settings, environment)
  return options ? { ...options, dispose: () => host.dispose() } : undefined
}
