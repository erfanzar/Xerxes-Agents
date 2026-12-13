// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { GgufMetadataError, ggufAttention, readGgufMetadata } from '../src/local/ggufMetadata.js'
import type { HardwareProfile } from '../src/local/hardware.js'
import { FIT_RESERVE_BYTES, MIN_FIT_WINDOW, fitWindow, freeMemoryBytes, parseVmStat } from '../src/local/memoryFit.js'
import { withTempDir } from './support/tempWorkspace.js'

const GIB = 1024 ** 3

function gguf(entries: ReadonlyArray<readonly [string, number, unknown]>): Buffer {
  const u32 = (v: number) => { const b = Buffer.alloc(4); b.writeUInt32LE(v); return b }
  const u64 = (v: number) => { const b = Buffer.alloc(8); b.writeBigUInt64LE(BigInt(v)); return b }
  const str = (v: string) => Buffer.concat([u64(Buffer.byteLength(v)), Buffer.from(v, 'utf8')])
  const enc = (t: number, v: unknown): Buffer => {
    if (t === 4) return u32(v as number)
    if (t === 8) return str(v as string)
    if (t === 9) { const [et, items] = v as [number, unknown[]]; return Buffer.concat([u32(et), u64(items.length), ...items.map(i => enc(et, i))]) }
    throw new Error(`test encoder has no type ${t}`)
  }
  const parts: Buffer[] = [Buffer.from('GGUF', 'latin1'), u32(3), u64(0), u64(entries.length)]
  for (const [k, t, v] of entries) parts.push(str(k), u32(t), enc(t, v))
  return Buffer.concat(parts)
}

test('a GGUF header gives the cache per token, counting only the full-attention layers of a hybrid model', () => withTempDir(async dir => {
  const path = join(dir, 'hybrid.gguf')
  await writeFile(path, gguf([
    ['general.architecture', 8, 'qwen35'], ['tokenizer.ggml.tokens', 9, [8, Array.from({ length: 5000 }, (_, i) => `tok${i}`)]],
    ['qwen35.block_count', 4, 8], ['qwen35.attention.head_count', 4, 4], ['qwen35.attention.head_count_kv', 4, 2],
    ['qwen35.attention.key_length', 4, 64], ['qwen35.attention.value_length', 4, 64], ['qwen35.full_attention_interval', 4, 4], ['qwen35.context_length', 4, 1000],
  ]))
  expect(ggufAttention(path, await readGgufMetadata(path))).toEqual({ architecture: 'qwen35', blockCount: 8, cachedLayers: 2, kvBytesPerToken: 1024, contextLength: 1000 })
}, 'xerxes-gguf-'))

test('a dense model without key_length uses embedding width over heads, and a bad file is a typed error', () => withTempDir(async dir => {
  const dense = join(dir, 'dense.gguf'), notGguf = join(dir, 'model.gguf'), noShape = join(dir, 'empty.gguf')
  await writeFile(dense, gguf([['general.architecture', 8, 'llama'], ['llama.block_count', 4, 2], ['llama.embedding_length', 4, 512], ['llama.attention.head_count', 4, 8], ['llama.attention.head_count_kv', 4, 2]]))
  expect(ggufAttention(dense, await readGgufMetadata(dense)).kvBytesPerToken).toBe(1024)
  await writeFile(notGguf, 'not a model')
  await expect(readGgufMetadata(notGguf)).rejects.toBeInstanceOf(GgufMetadataError)
  await writeFile(noShape, gguf([['general.architecture', 8, 'llama']]))
  expect(() => ggufAttention(noShape, new Map([['general.architecture', 'llama']]))).toThrow('llama.block_count is missing')
}, 'xerxes-gguf-'))

test('the window is half the memory left after weights and reserve, capped at the model window', () => {
  const base = { weightsBytes: 8 * GIB, kvBytesPerToken: 64 * 1024, maxWindow: 262_144 }
  expect(fitWindow({ freeBytes: 16 * GIB, ...base })).toEqual({ fits: true, ctxSize: 57_344 })
  expect(fitWindow({ freeBytes: 200 * GIB, ...base })).toEqual({ fits: true, ctxSize: 262_144 })
  expect(fitWindow({ freeBytes: 8 * GIB + FIT_RESERVE_BYTES, ...base })).toEqual({ fits: false, ctxSize: MIN_FIT_WINDOW })
})

test('free memory comes from nvidia-smi, vm_stat or /proc/meminfo, and is undefined when unreadable', async () => {
  const base: HardwareProfile = { platform: 'darwin', arch: 'arm64', totalMemBytes: 24 * GIB, appleSilicon: true, gpu: { vendor: 'apple' } }
  const vmStat = 'Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free:  100.\nPages active:  999.\nPages inactive:  50.\nPages speculative:  25.\nPages purgeable:  25.\n'
  expect(parseVmStat(vmStat)).toBe(200 * 16384)
  expect(await freeMemoryBytes(base, async argv => ({ exitCode: argv[0] === 'vm_stat' ? 0 : 1, stdout: vmStat }))).toBe(200 * 16384)
  const nvidia: HardwareProfile = { ...base, platform: 'linux', appleSilicon: false, gpu: { vendor: 'nvidia', vramBytes: 24 * GIB } }
  expect(await freeMemoryBytes(nvidia, async () => ({ exitCode: 0, stdout: '1000\n20000\n' }))).toBe(20000 * 1024 ** 2)
  const linux: HardwareProfile = { ...nvidia, gpu: { vendor: 'none' } }
  expect(await freeMemoryBytes(linux, async () => ({ exitCode: 0, stdout: 'MemTotal: 999 kB\nMemAvailable:    2048 kB\n' }))).toBe(2048 * 1024)
  expect(await freeMemoryBytes(linux, async () => { throw new Error('no cat') })).toBeUndefined()
})
