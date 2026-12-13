// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { XerxesError } from '../core/errors.js'
import { errorMessage } from '../core/parse.js'
import type { SandboxBackend, SandboxExecutionRequest } from './sandbox.js'

export const LocalSandboxRunner = { BUBBLEWRAP: 'bubblewrap', LANDLOCK: 'landlock', SEATBELT: 'seatbelt', WINDOWS_ACL: 'windows-acl' } as const
export type LocalSandboxRunner = (typeof LocalSandboxRunner)[keyof typeof LocalSandboxRunner]
export type LocalSandboxEnforcement = 'full' | 'partial' | 'none'

export interface LocalSandboxProbeResult {
  readonly available: boolean; readonly enforcement: LocalSandboxEnforcement
  readonly filesystemIsolation: boolean; readonly limitations: readonly string[]
  readonly networkIsolation: boolean; readonly processIsolation: boolean
}

export interface LocalSandboxPolicy {
  readonly environment: Readonly<Record<string, string>>; readonly memoryLimitMb: number
  readonly mountPaths: Readonly<Record<string, string>>; readonly mountReadonly: boolean
  readonly networkAccess: boolean; readonly timeoutMs: number; readonly workingDirectory?: string
}

export interface LocalSandboxHost {
  readonly platform: NodeJS.Platform
  probe(runner: LocalSandboxRunner): Promise<LocalSandboxProbeResult>
  execute(runner: LocalSandboxRunner, request: SandboxExecutionRequest, policy: LocalSandboxPolicy): Promise<string>
}

export class LocalSandboxUnavailableError extends XerxesError {
  readonly code = 'SANDBOX_UNAVAILABLE' as const
  readonly platform: NodeJS.Platform
  constructor(platform: NodeJS.Platform, limitations: readonly string[] = []) {
    super(`SANDBOX_UNAVAILABLE: no enforceable local sandbox runner is available on ${platform}`, {
      code: 'SANDBOX_UNAVAILABLE', platform, limitations: [...limitations],
    })
    this.platform = platform
  }
}

interface SelectedRunner { readonly runner: LocalSandboxRunner; readonly probe: LocalSandboxProbeResult }

const PLATFORM_RUNNERS: Readonly<Partial<Record<NodeJS.Platform, readonly LocalSandboxRunner[]>>> = {
  linux: [LocalSandboxRunner.BUBBLEWRAP, LocalSandboxRunner.LANDLOCK],
  darwin: [LocalSandboxRunner.SEATBELT],
  win32: [LocalSandboxRunner.WINDOWS_ACL],
}

export class LocalSandboxBackend implements SandboxBackend {
  readonly #host: LocalSandboxHost
  readonly #policy: LocalSandboxPolicy
  #selection: Promise<SelectedRunner | undefined> | undefined
  #lastLimitations: readonly string[] = []
  #selected: SelectedRunner | undefined

  constructor(host: LocalSandboxHost, policy: LocalSandboxPolicy) {
    this.#host = host
    this.#policy = Object.freeze({
      ...policy, environment: Object.freeze({ ...policy.environment }), mountPaths: Object.freeze({ ...policy.mountPaths }),
    })
  }

  async execute(request: SandboxExecutionRequest): Promise<string> {
    const selected = await this.#select()
    if (!selected) throw new LocalSandboxUnavailableError(this.#host.platform, this.#lastLimitations)
    return this.#host.execute(selected.runner, request, this.#policy)
  }

  async isAvailable(): Promise<boolean> { return (await this.#select()) !== undefined }

  getUnavailableError(): LocalSandboxUnavailableError {
    return new LocalSandboxUnavailableError(this.#host.platform, this.#lastLimitations)
  }

  getCapabilities(): Readonly<Record<string, unknown>> {
    const p = this.#selected?.probe
    return Object.freeze({
      backend: 'local', platform: this.#host.platform, available: this.#selected !== undefined,
      runner: this.#selected?.runner, enforcement: p?.enforcement ?? 'none',
      limitations: [...(p?.limitations ?? this.#lastLimitations)], failClosed: true,
      filesystemIsolation: p?.filesystemIsolation ?? false,
      networkIsolation: p?.networkIsolation ?? false,
      processIsolation: p?.processIsolation ?? false,
    })
  }

  async #select(): Promise<SelectedRunner | undefined> { return (this.#selection ??= this.#probeRunners()) }

  async #probeRunners(): Promise<SelectedRunner | undefined> {
    const limitations: string[] = []
    for (const runner of PLATFORM_RUNNERS[this.#host.platform] ?? []) {
      let probe: LocalSandboxProbeResult
      try { probe = await this.#host.probe(runner) }
      catch (error) { limitations.push(`${runner} probe failed: ${errorMessage(error)}`); continue }
      limitations.push(...probe.limitations)
      if (probe.available && probe.enforcement !== 'none' && probe.filesystemIsolation && (this.#policy.networkAccess || probe.networkIsolation)) {
        const selected = Object.freeze({ runner, probe: Object.freeze({ ...probe, limitations: Object.freeze([...probe.limitations]) }) })
        this.#selected = selected
        this.#lastLimitations = selected.probe.limitations
        return selected
      }
    }
    this.#lastLimitations = Object.freeze(limitations)
    return undefined
  }
}
