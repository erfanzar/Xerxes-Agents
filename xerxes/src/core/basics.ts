// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isPlainRecord } from './parse.js'

export const RegistryType = Object.freeze({ CLIENT: 'client', AGENTS: 'agents', XERXES: 'xerxes' } as const)
export type RegistryType = (typeof RegistryType)[keyof typeof RegistryType]

export interface BasicRegistryInstance {
  toDict(): Record<string, unknown>
  toString(): string
}

export type RegistryConstructor<T extends object = object> = new (...args: any[]) => T
export type DecoratedRegistryConstructor<T extends RegistryConstructor> = new (...args: ConstructorParameters<T>) => InstanceType<T> & BasicRegistryInstance
export type ComponentRegistry = Record<string, RegistryConstructor>

export class BasicRegistryError extends Error {
  constructor(message: string) { super(message); this.name = 'BasicRegistryError' }
}

const makeRegistry = (): ComponentRegistry => Object.create(null) as ComponentRegistry
export const CLIENT_REGISTRY: ComponentRegistry = makeRegistry()
export const AGENTS_REGISTRY: ComponentRegistry = makeRegistry()
export const XERXES_REGISTRY: ComponentRegistry = makeRegistry()
export const REGISTRY: Readonly<Record<RegistryType, ComponentRegistry>> = Object.freeze({
  [RegistryType.CLIENT]: CLIENT_REGISTRY,
  [RegistryType.AGENTS]: AGENTS_REGISTRY,
  [RegistryType.XERXES]: XERXES_REGISTRY,
})

export function prettyPrint(input: Readonly<Record<string, unknown>>, indent = 0): string {
  if (!isPlainRecord(input)) throw new BasicRegistryError('prettyPrint input must be an object')
  if (!Number.isInteger(indent) || indent < 0) throw new BasicRegistryError('prettyPrint indent must be a non-negative integer')
  const pad = ' '.repeat(indent), lines: string[] = []
  for (const [k, v] of Object.entries(input)) {
    lines.push(`${pad}${k}:`, isPlainRecord(v) ? prettyPrint(v, indent + 2) : `${pad}  ${String(v)}`)
  }
  return lines.join('\n')
}

function registryInstanceToDict(this: object): Record<string, unknown> {
  const values: Record<string, unknown> = {}
  for (const [k, v] of Object.entries(this)) if (!k.startsWith('_')) values[k] = v
  return values
}

function registryInstanceToString(this: object): string {
  const name = (this.constructor as { readonly name?: string }).name || 'Anonymous'
  const body = prettyPrint(registryInstanceToDict.call(this))
  return body ? `${name}(\n\t${body.replaceAll('\n', '\n\t')}\n)` : `${name}({})`
}

export function basicRegistry<T extends RegistryConstructor>(
  registryType: RegistryType,
  registryName: string,
): (target: T) => T & DecoratedRegistryConstructor<T> {
  const registry = Object.hasOwn(REGISTRY, registryType) ? REGISTRY[registryType] : undefined
  if (!registry) throw new BasicRegistryError(`unknown registry type: ${String(registryType)}`)
  if (typeof registryName !== 'string' || !registryName.trim()) throw new BasicRegistryError('registry name must be a non-empty string')
  if (registryName === '__proto__' || registryName === 'constructor' || registryName === 'prototype') {
    throw new BasicRegistryError(`registry name is reserved: ${registryName}`)
  }
  return target => {
    if (typeof target !== 'function' || !target.prototype) throw new BasicRegistryError('basicRegistry target must be a class constructor')
    Object.defineProperties(target.prototype, {
      toDict: { configurable: true, value: registryInstanceToDict, writable: true },
      toString: { configurable: true, value: registryInstanceToString, writable: true },
      [Symbol.for('nodejs.util.inspect.custom')]: { configurable: true, value: registryInstanceToString, writable: true },
    })
    registry[registryName] = target
    return target as T & DecoratedRegistryConstructor<T>
  }
}
