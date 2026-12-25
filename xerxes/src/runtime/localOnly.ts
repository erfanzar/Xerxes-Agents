// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { AsyncLocalStorage } from 'node:async_hooks'

import { ConfigurationError, ValidationError } from '../core/errors.js'
import { isLoopbackBaseUrl } from '../llms/providerRegistry.js'

export const LOCAL_ONLY_ENV = 'XERXES_LOCAL_ONLY'

const TRUE_WORDS = new Set(['1', 'true', 'yes', 'on'])
const FALSE_WORDS = new Set(['0', 'false', 'no', 'off'])
const LOCAL_ONLY_SWITCHES: Readonly<Record<string, string>> = {
  [LOCAL_ONLY_ENV]: '1', XERXES_MODELS_DEV: '0', XERXES_CLAUDE_CODE_AUTOUPDATE: '0', XERXES_AUTO_INSTALL_CLAUDE_CODE: '0',
  XERXES_AUTO_INSTALL_CUA_DRIVER: '0',
}

let active = false
let overwritten: Readonly<Record<string, string | undefined>> | undefined

export function parseLocalOnlyConfig(runtime: Readonly<Record<string, unknown>>, env: Readonly<Record<string, string | undefined>>): boolean {
  const fromEnv = env[LOCAL_ONLY_ENV]?.trim().toLowerCase()
  if (fromEnv) {
    if (TRUE_WORDS.has(fromEnv)) return true
    if (FALSE_WORDS.has(fromEnv)) return false
    throw new ValidationError(LOCAL_ONLY_ENV, 'must be one of 1, true, yes, on, 0, false, no, off', fromEnv)
  }
  const fromFile = runtime.local_only
  if (fromFile === undefined || fromFile === null) return false
  if (typeof fromFile !== 'boolean') throw new ValidationError('local_only', 'must be true or false', fromFile)
  return fromFile
}

export const localOnlyActive = (): boolean => active
export const localOnlyRefusal = (what: string): ConfigurationError =>
  new ConfigurationError('local_only', `fully local mode refuses ${what}; only this machine is reachable. Turn it off with runtime.local_only: false or ${LOCAL_ONLY_ENV}=0.`)
export const assertNotLocalOnly = (what: string): void => { if (active && connecting.getStore() === undefined) throw localOnlyRefusal(what) }
export const isLocalUrl = (url: string | URL): boolean => isLoopbackBaseUrl(String(url))

/** Origins one request of the person's own may reach. */
const connecting = new AsyncLocalStorage<ReadonlySet<string>>()
/** Set in the environment, by the person or whoever runs this computer: nothing in the app opens it. */
const lockedLocal = (): boolean => TRUE_WORDS.has(overwritten?.[LOCAL_ONLY_ENV]?.trim().toLowerCase() ?? '')

/**
 * Run `work` for someone connecting a cloud source, or choosing a model from one, while fully local mode is on. Only
 * the addresses of that source can be reached, and only by this call: chats, tools and agents stay on this machine.
 */
export function whileConnecting<T>(urls: readonly string[], work: () => Promise<T>): Promise<T> {
  if (!active || lockedLocal()) return work()
  return connecting.run(new Set(urls.flatMap(url => URL.canParse(url) ? [new URL(url).origin] : [])), work)
}
const reachable = (url: string): boolean => isLocalUrl(url) || (URL.canParse(url) && connecting.getStore()?.has(new URL(url).origin) === true)

const requestUrl = (input: unknown): string =>
  typeof input === 'string' ? input : input instanceof URL ? input.href : input instanceof Request ? input.url : String(input)
const safeOrigin = (url: string): string => { try { return new URL(url).origin } catch { return 'an unparseable address' } }

export function enableLocalOnly(env: Record<string, string | undefined> = process.env): () => void {
  if (active) return () => undefined
  active = true
  const prevEnv = Object.fromEntries(Object.keys(LOCAL_ONLY_SWITCHES).map(k => [k, env[k]]))
  overwritten = prevEnv
  Object.assign(env, LOCAL_ONLY_SWITCHES)

  const origFetch = globalThis.fetch
  const guardedFetch = (input: Parameters<typeof fetch>[0], init?: Parameters<typeof fetch>[1]): Promise<Response> => {
    const url = requestUrl(input)
    return reachable(url) ? origFetch(input, init) : Promise.reject(localOnlyRefusal(`a request to ${safeOrigin(url)}`))
  }
  globalThis.fetch = Object.assign(guardedFetch, origFetch) as typeof fetch

  const OrigWS = globalThis.WebSocket
  if (OrigWS !== undefined) {
    globalThis.WebSocket = class LocalOnlyWebSocket extends OrigWS {
      constructor(url: string | URL, protocols?: string | string[]) {
        if (!isLocalUrl(url)) throw localOnlyRefusal(`a WebSocket to ${safeOrigin(String(url))}`)
        super(url, protocols)
      }
    } as typeof WebSocket
  }

  return () => {
    globalThis.fetch = origFetch
    if (OrigWS !== undefined) globalThis.WebSocket = OrigWS
    for (const [k, v] of Object.entries(prevEnv)) if (v === undefined) delete env[k]; else env[k] = v
    overwritten = undefined
    active = false
  }
}

export function environmentBeforeLocalOnly(env: Readonly<Record<string, string | undefined>> = process.env): Record<string, string | undefined> {
  const copy: Record<string, string | undefined> = { ...env }
  for (const [k, v] of Object.entries(overwritten ?? {})) if (v === undefined) delete copy[k]; else copy[k] = v
  return copy
}
