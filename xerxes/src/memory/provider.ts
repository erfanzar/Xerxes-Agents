// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { JsonObject, JsonSchema } from '../types/toolCalls.js'
import { compareStrings } from './shared.js'

export interface MemoryToolCall { readonly arguments: JsonObject; readonly name: string }
export type MemoryProviderToolSchema = JsonSchema

export interface MemoryProviderLifecycleHooks {
  onDelegation?(parentSessionId: string, childSessionId: string): void | Promise<void>
  onMemoryWrite?(reference: string, content: string): void | Promise<void>
  onPreCompress?(state: unknown): void | Promise<void>
  onSessionEnd?(state: unknown): void | Promise<void>
  onTurnStart?(state: unknown): void | Promise<void>
  shutdown?(): void | Promise<void>
}

export interface MemoryProvider extends MemoryProviderLifecycleHooks {
  readonly name: string
  getToolSchemas(): readonly MemoryProviderToolSchema[] | Promise<readonly MemoryProviderToolSchema[]>
  handleToolCall(call: MemoryToolCall): JsonObject | Promise<JsonObject>
  initialize(): void | Promise<void>
  isAvailable(): boolean | Promise<boolean>
}

export class MemoryProviderRegistryError extends Error {
  constructor(message: string) { super(message); this.name = 'MemoryProviderRegistryError' }
}

export class UnknownMemoryProviderError extends MemoryProviderRegistryError {
  constructor(name: string) { super(`unknown memory provider: ${name}`); this.name = 'UnknownMemoryProviderError' }
}

/** In-process external-memory provider registry with one active provider slot. */
export class MemoryProviderRegistry {
  private activeName: string | undefined
  private readonly providers = new Map<string, MemoryProvider>()

  active(): MemoryProvider | undefined { return this.activeName === undefined ? undefined : this.providers.get(this.activeName) }
  get(name: string): MemoryProvider | undefined { return this.providers.get(normalizeName(name)) }
  listNames(): string[] { return [...this.providers.keys()].sort(compareStrings) }

  register(provider: MemoryProvider): void {
    if (typeof provider !== 'object' || provider === null) throw new MemoryProviderRegistryError('memory provider must be an object')
    const name = normalizeName(provider.name)
    if (!name) throw new MemoryProviderRegistryError('memory provider name must not be empty')
    this.providers.set(name, provider)
  }

  setActive(name: string | null | undefined): MemoryProvider | undefined {
    if (name === null || name === undefined) { this.activeName = undefined; return undefined }
    const normalized = normalizeName(name)
    const provider = this.providers.get(normalized)
    if (!provider) throw new UnknownMemoryProviderError(normalized)
    this.activeName = normalized
    return provider
  }

  unregister(name: string): boolean {
    const normalized = normalizeName(name)
    if (!normalized) return false
    const removed = this.providers.delete(normalized)
    if (this.activeName === normalized) this.activeName = undefined
    return removed
  }
}

const DEFAULT_REGISTRY = new MemoryProviderRegistry()

export function createMemoryToolCall(name: string, arguments_: JsonObject = {}): MemoryToolCall {
  if (typeof name !== 'string' || !name.trim()) throw new MemoryProviderRegistryError('memory tool call name must not be empty')
  return Object.freeze({ arguments: Object.freeze({ ...arguments_ }), name: name.trim() })
}

export function memoryProviderRegistry(): MemoryProviderRegistry { return DEFAULT_REGISTRY }
export function registerMemoryProvider(provider: MemoryProvider): void { DEFAULT_REGISTRY.register(provider) }
export function activeMemoryProvider(): MemoryProvider | undefined { return DEFAULT_REGISTRY.active() }
export function setActiveMemoryProvider(name: string | null | undefined): MemoryProvider | undefined { return DEFAULT_REGISTRY.setActive(name) }

function normalizeName(name: string): string {
  if (typeof name !== 'string') throw new MemoryProviderRegistryError('memory provider name must be a string')
  return name.trim()
}
