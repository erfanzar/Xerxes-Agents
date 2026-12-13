// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { open } from 'node:fs/promises'

const CACHE_BYTES_PER_ELEMENT = 2, CHUNK_BYTES = 1 << 20, MAX_HEADER_BYTES = 256 << 20

export interface GgufAttention {
  readonly architecture: string; readonly blockCount: number; readonly cachedLayers: number
  readonly kvBytesPerToken: number; readonly contextLength?: number
}

type GgufValue = number | bigint | boolean | string | readonly GgufValue[]

export class GgufMetadataError extends Error {
  constructor(path: string, reason: string) {
    super(`Could not read the attention shape from ${path}: ${reason}`)
    this.name = 'GgufMetadataError'
  }
}

const SCALARS: Readonly<Record<number, readonly [number, (buf: Buffer) => GgufValue]>> = {
  0: [1, b => b.readUInt8(0)], 1: [1, b => b.readInt8(0)], 2: [2, b => b.readUInt16LE(0)], 3: [2, b => b.readInt16LE(0)],
  4: [4, b => b.readUInt32LE(0)], 5: [4, b => b.readInt32LE(0)], 6: [4, b => b.readFloatLE(0)], 7: [1, b => b.readUInt8(0) !== 0],
  10: [8, b => b.readBigUInt64LE(0)], 11: [8, b => b.readBigInt64LE(0)], 12: [8, b => b.readDoubleLE(0)],
}

export async function readGgufMetadata(path: string): Promise<ReadonlyMap<string, GgufValue>> {
  const handle = await open(path, 'r')
  try {
    let buffer: Buffer = Buffer.alloc(0), start = 0, offset = 0
    const bytes = async (length: number): Promise<Buffer> => {
      if (start + buffer.length - offset < length) {
        if (offset + length > MAX_HEADER_BYTES) throw new GgufMetadataError(path, 'the header is too large')
        const want = Math.max(length, CHUNK_BYTES), chunk = Buffer.alloc(want)
        const { bytesRead } = await handle.read(chunk, 0, want, offset)
        if (bytesRead < length) throw new GgufMetadataError(path, 'the file ends inside its header')
        buffer = chunk.subarray(0, bytesRead); start = offset
      }
      const at = offset - start; offset += length
      return buffer.subarray(at, at + length)
    }
    const u32 = async () => (await bytes(4)).readUInt32LE(0), u64 = async () => (await bytes(8)).readBigUInt64LE(0)
    const str = async () => {
      const len = Number(await u64())
      if (len > MAX_HEADER_BYTES) throw new GgufMetadataError(path, 'a header string is too long')
      return (await bytes(len)).toString('utf8')
    }
    const readValue = async (type: number): Promise<GgufValue> => {
      if (type === 8) return str()
      if (type === 9) {
        const elementType = await u32(), count = Number(await u64())
        if (count > MAX_HEADER_BYTES) throw new GgufMetadataError(path, 'a header array is too long')
        const items: GgufValue[] = []
        for (let i = 0; i < count; i += 1) items.push(await readValue(elementType))
        return items
      }
      const scalar = SCALARS[type]
      if (scalar === undefined) throw new GgufMetadataError(path, `unknown header value type ${type}`)
      return scalar[1](await bytes(scalar[0]))
    }
    if ((await bytes(4)).toString('latin1') !== 'GGUF') throw new GgufMetadataError(path, 'it does not start with the GGUF magic')
    const version = await u32()
    if (version < 2 || version > 3) throw new GgufMetadataError(path, `GGUF version ${version} is not supported`)
    await u64() // tensor count
    const count = Number(await u64()), values = new Map<string, GgufValue>()
    for (let i = 0; i < count; i += 1) values.set(await str(), await readValue(await u32()))
    return values
  } finally { await handle.close() }
}

const positive = (v: GgufValue | undefined): number | undefined => {
  const n = typeof v === 'bigint' ? Number(v) : v
  return typeof n === 'number' && Number.isFinite(n) && n > 0 ? n : undefined
}

function perLayer(value: GgufValue | undefined, layers: number): number[] | undefined {
  if (Array.isArray(value)) {
    const counts = value.map(v => (typeof v === 'bigint' ? Number(v) : typeof v === 'number' ? v : 0))
    return counts.length === layers ? counts : undefined
  }
  const single = positive(value)
  return single === undefined ? undefined : Array.from({ length: layers }, () => single)
}

export function ggufAttention(path: string, metadata: ReadonlyMap<string, GgufValue>): GgufAttention {
  const architecture = metadata.get('general.architecture')
  if (typeof architecture !== 'string' || architecture === '') throw new GgufMetadataError(path, 'general.architecture is missing')
  const field = (name: string) => metadata.get(`${architecture}.${name}`)
  const blockCount = positive(field('block_count'))
  if (blockCount === undefined) throw new GgufMetadataError(path, `${architecture}.block_count is missing`)
  const headCount = perLayer(field('attention.head_count'), blockCount), kvHeads = perLayer(field('attention.head_count_kv'), blockCount) ?? headCount
  if (kvHeads === undefined) throw new GgufMetadataError(path, `${architecture}.attention.head_count_kv is missing`)
  const embedding = positive(field('embedding_length'))
  const fallbackWidth = embedding !== undefined && headCount !== undefined && headCount[0]! > 0 ? embedding / headCount[0]! : undefined
  const keyWidth = positive(field('attention.key_length')) ?? fallbackWidth, valueWidth = positive(field('attention.value_length')) ?? keyWidth
  if (keyWidth === undefined || valueWidth === undefined) throw new GgufMetadataError(path, `${architecture}.attention.key_length is missing`)
  const interval = positive(field('full_attention_interval'))
  let elements = 0, cachedLayers = 0
  for (let layer = 0; layer < blockCount; layer += 1) {
    if (interval !== undefined && (layer + 1) % interval !== 0) continue
    const heads = kvHeads[layer] ?? 0
    if (heads > 0) { cachedLayers += 1; elements += heads * (keyWidth + valueWidth) }
  }
  const contextLength = positive(field('context_length'))
  return { architecture, blockCount, cachedLayers, kvBytesPerToken: elements * CACHE_BYTES_PER_ELEMENT, ...(contextLength === undefined ? {} : { contextLength }) }
}
