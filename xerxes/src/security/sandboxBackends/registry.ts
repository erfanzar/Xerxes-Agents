// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { SandboxBackendAdapterConfigurationError } from './contracts.js'
import type { SandboxBackend } from '../sandbox.js'

export interface RegisteredSandboxBackend extends SandboxBackend { readonly name: string }

export class SandboxBackendNotRegisteredError extends Error {
  constructor(readonly backendName: string, available: readonly string[]) {
    super(`Unknown sandbox backend ${JSON.stringify(backendName)}. Available backends: ${available.join(', ') || '(none)'}`)
    this.name = 'SandboxBackendNotRegisteredError'
  }
}

export class SandboxBackendRegistry {
  readonly #backends = new Map<string, RegisteredSandboxBackend>()
  constructor(backends: readonly RegisteredSandboxBackend[] = []) { for (const b of backends) this.register(b) }
  get(name: string): RegisteredSandboxBackend {
    const b = this.#backends.get(normalizeName(name))
    if (!b) throw new SandboxBackendNotRegisteredError(name, this.list())
    return b
  }
  list(): string[] { return [...this.#backends.keys()].sort() }
  register(backend: RegisteredSandboxBackend): void {
    if (!backend || typeof backend !== 'object' || typeof backend.execute !== 'function') throw new SandboxBackendAdapterConfigurationError('registry', 'backend must expose a name and execute(request)')
    this.#backends.set(normalizeName(backend.name), backend)
  }
}

function normalizeName(name: string): string {
  if (typeof name !== 'string' || !name.trim() || name.includes('\0')) throw new SandboxBackendAdapterConfigurationError('registry', 'backend name must be a non-empty string without NUL bytes')
  return name.trim()
}
