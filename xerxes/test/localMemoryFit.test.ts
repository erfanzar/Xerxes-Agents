// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { GgufMetadataError, ggufAttention, readGgufMetadata } from '../src/local/ggufMetadata.js'
import type { HardwareProfile } from '../src/local/hardware.js'
import { MIN_FIT_WINDOW, fitWindow, freeMemoryBytes, modelMemory, parseModelServers, parseVmStat, runningModelServers } from '../src/local/memoryFit.js'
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

test('the window is sized from total memory in doubling steps from 32K, and free memory only steps it down', () => {
  const base = { weightsBytes: 7.15 * GIB, kvBytesPerToken: 64 * 1024, maxWindow: 262_144 }
  const mac = (gib: number) => modelMemory({ platform: 'darwin', arch: 'arm64', totalMemBytes: gib * GIB, appleSilicon: true, gpu: { vendor: 'apple' } }).budgetBytes
  expect([16, 24, 32, 36, 48, 64].map(gib => fitWindow({ budgetBytes: mac(gib), ...base }).ctxSize)).toEqual([32_768, 65_536, 131_072, 131_072, 262_144, 262_144])
  expect(fitWindow({ budgetBytes: mac(24), freeBytes: 16 * GIB, ...base })).toEqual({ fits: true, ctxSize: 65_536, target: 65_536 })
  expect(fitWindow({ budgetBytes: mac(24), freeBytes: 11 * GIB, ...base })).toEqual({ fits: true, ctxSize: 32_768, target: 65_536 })
  expect(fitWindow({ budgetBytes: mac(24), freeBytes: 8 * GIB, ...base })).toEqual({ fits: false, ctxSize: MIN_FIT_WINDOW, target: 65_536 })
  expect(fitWindow({ budgetBytes: mac(24), freeBytes: 11 * GIB, mappedWeights: true, ...base })).toEqual({ fits: true, ctxSize: 65_536, target: 65_536 })
  expect(fitWindow({ budgetBytes: mac(24), freeBytes: 4 * GIB, mappedWeights: true, ...base })).toEqual({ fits: true, ctxSize: 32_768, target: 65_536 })
  expect(fitWindow({ budgetBytes: mac(24), ...base, maxWindow: 40_960 }).ctxSize).toBe(40_960)
  expect(fitWindow({ budgetBytes: mac(16), ...base, maxWindow: 40_960 }).ctxSize).toBe(32_768)
  expect(fitWindow({ budgetBytes: mac(16), ...base, maxWindow: 8192 }).ctxSize).toBe(8192)
})

test('a GPU with its own memory budgets most of it; shared memory budgets about half', () => {
  const nvidia: HardwareProfile = { platform: 'linux', arch: 'x64', totalMemBytes: 64 * GIB, appleSilicon: false, gpu: { vendor: 'nvidia', vramBytes: 24 * GIB } }
  expect(modelMemory(nvidia)).toEqual({ poolBytes: 24 * GIB, budgetBytes: 24 * GIB * 0.9, pool: 'GPU memory' })
  expect(modelMemory({ ...nvidia, gpu: { vendor: 'none' } })).toEqual({ poolBytes: 64 * GIB, budgetBytes: 64 * GIB * 0.55, pool: 'memory' })
})

test('running model servers are named from a ps listing', async () => {
  const ps = ['  2301 bin/llama-prism-b10743-adfffbe/llama-server -m models/x.gguf --port 8081', '  410 /opt/homebrew/bin/python3.12 -m mlx_lm.server --model m',
    '   77 /usr/local/bin/ollama serve', '   12 grep llama-server', '    9 /usr/bin/vim notes-on-llama-server.md'].join('\n')
  expect(parseModelServers(ps)).toEqual(['llama-server (pid 2301)', 'mlx_lm.server (pid 410)', 'ollama (pid 77)'])
  expect(await runningModelServers(async () => ({ exitCode: 0, stdout: ps }))).toHaveLength(3)
  expect(await runningModelServers(async () => { throw new Error('no ps') })).toEqual([])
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
