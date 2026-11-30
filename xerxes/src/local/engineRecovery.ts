// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { errorMessage } from '../core/parse.js'
import { isRecoverableNetworkError } from '../runtime/errorClassifier.js'
import { loopbackOrigin } from './loadedWindow.js'

export interface EngineTarget { readonly port: number; readonly model: string }
export type EngineRecovery =
  | { readonly recovered: true; readonly message: string }
  | { readonly recovered: false; readonly reason: 'not-managed' | 'other-endpoint' | 'still-running' }
export interface RecoverableEngine { recover(target: EngineTarget): Promise<EngineRecovery> }
export type RecoverEngine = () => Promise<string | undefined>

// LM Studio's replies when the model is gone, an engine out of memory, and llama-server's "Compute error." once its GPU backend has failed.
const ENGINE_GONE =
  /model (?:has )?crashed|model (?:was |is |has been )?unloaded|no models? (?:are )?loaded|model\b.{0,80}\bnot (?:been )?loaded|failed to load (?:the )?model|out of memory|insufficient memory|\bcompute error\b/i

export const isEngineFailure = (error: unknown): boolean =>
  isRecoverableNetworkError(error) || ENGINE_GONE.test(errorMessage(error))

export function engineRecoveryFor(
  engines: readonly RecoverableEngine[],
  route: { readonly baseUrl: string | undefined; readonly model: string },
): RecoverEngine | undefined {
  const origin = route.baseUrl === undefined ? undefined : loopbackOrigin(route.baseUrl)
  if (origin === undefined) return undefined
  const url = new URL(origin)
  const port = url.port === '' ? (url.protocol === 'https:' ? 443 : 80) : Number(url.port)
  return async () => {
    for (const engine of engines) {
      const result = await engine.recover({ port, model: route.model })
      if (result.recovered) return result.message
    }
    return undefined
  }
}
