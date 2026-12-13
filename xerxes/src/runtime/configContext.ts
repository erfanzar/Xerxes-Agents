// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { AsyncLocalStorage } from 'node:async_hooks'

export const INHERITABLE_CONFIG_KEYS = [
  'model', 'base_url', 'api_key', 'temperature', 'top_p', 'top_k',
  'max_tokens', 'min_p', 'frequency_penalty', 'presence_penalty', 'repetition_penalty', 'permission_mode',
] as const

export type RuntimeConfig = Readonly<Record<string, unknown>>
export type RuntimeEventCallback = (eventType: string, data: RuntimeConfig) => void

const inheritableKeys = new Set<string>(INHERITABLE_CONFIG_KEYS)
const activeConfigStorage = new AsyncLocalStorage<RuntimeConfig | undefined>()
let globalConfig: RuntimeConfig = {}
let eventCallback: RuntimeEventCallback | undefined

export const setConfig = (config: Readonly<Record<string, unknown>>): void => { globalConfig = { ...config } }
export const getConfig = (): Record<string, unknown> => ({ ...globalConfig })
export const setActiveConfig = (config: Readonly<Record<string, unknown>> | undefined): void => { activeConfigStorage.enterWith(config === undefined ? undefined : { ...config }) }
export const getActiveConfig = (): Record<string, unknown> | undefined => { const v = activeConfigStorage.getStore(); return v === undefined ? undefined : { ...v } }
export const runWithActiveConfig = <T>(config: Readonly<Record<string, unknown>> | undefined, operation: () => T): T =>
  activeConfigStorage.run(config === undefined ? undefined : { ...config }, operation)
export const getInheritableConfig = (): Record<string, unknown> =>
  Object.fromEntries(Object.entries(globalConfig).filter(([k, v]) => inheritableKeys.has(k) && v !== undefined && v !== null && v !== ''))
export const setEventCallback = (callback: RuntimeEventCallback | undefined): void => { eventCallback = callback }
export const getEventCallback = (): RuntimeEventCallback | undefined => eventCallback
export const emitRuntimeEvent = (eventType: string, data: Readonly<Record<string, unknown>>): void => {
  if (!eventCallback) return
  try { eventCallback(eventType, { ...data }) } catch { /* observers must never break turns */ }
}
