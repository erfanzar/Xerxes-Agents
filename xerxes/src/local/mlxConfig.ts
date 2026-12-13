// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { readFile } from 'node:fs/promises'
import { join } from 'node:path'

import { errorMessage, isRecord } from '../core/parse.js'
import type { GgufAttention } from './ggufMetadata.js'
import { posInt } from './shared.js'

const CACHE_BYTES_PER_ELEMENT = 2

export class MlxConfigError extends Error {
  constructor(dir: string, reason: string) {
    super(`Could not read the attention shape from ${join(dir, 'config.json')}: ${reason}`)
    this.name = 'MlxConfigError'
  }
}

export function mlxAttention(dir: string, config: unknown): GgufAttention {
  if (!isRecord(config)) throw new MlxConfigError(dir, 'it is not a JSON object')
  const text = isRecord(config.text_config) ? config.text_config : config
  const architecture = typeof config.model_type === 'string' ? config.model_type : 'unknown'
  const blockCount = posInt(text.num_hidden_layers)
  if (blockCount === undefined) throw new MlxConfigError(dir, 'num_hidden_layers is missing')
  const heads = posInt(text.num_attention_heads), kvHeads = posInt(text.num_key_value_heads) ?? heads
  if (kvHeads === undefined) throw new MlxConfigError(dir, 'num_key_value_heads is missing')
  const hidden = posInt(text.hidden_size)
  const headDim = posInt(text.head_dim) ?? (hidden !== undefined && heads !== undefined ? hidden / heads : undefined)
  if (headDim === undefined) throw new MlxConfigError(dir, 'head_dim is missing')
  const types = Array.isArray(text.layer_types) && text.layer_types.length === blockCount ? text.layer_types : undefined
  const interval = posInt(text.full_attention_interval)
  let cachedLayers = 0
  for (let i = 0; i < blockCount; i += 1) {
    if (types !== undefined ? types[i] === 'full_attention' : interval === undefined || (i + 1) % interval === 0) cachedLayers += 1
  }
  const contextLength = posInt(text.max_position_embeddings)
  return {
    architecture, blockCount, cachedLayers,
    kvBytesPerToken: cachedLayers * kvHeads * headDim * 2 * CACHE_BYTES_PER_ELEMENT,
    ...(contextLength === undefined ? {} : { contextLength }),
  }
}

export async function readMlxAttention(dir: string): Promise<GgufAttention> {
  let text: string
  try { text = await readFile(join(dir, 'config.json'), 'utf8') } catch (e) { throw new MlxConfigError(dir, errorMessage(e)) }
  try { return mlxAttention(dir, JSON.parse(text)) }
  catch (e) { if (e instanceof MlxConfigError) throw e; throw new MlxConfigError(dir, 'it is not valid JSON') }
}
