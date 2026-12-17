// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Tier 1 task set: small, fast-test private tasks (bun test, no network, no Python).
 * - The 4 playground native SWE tasks, ported with `privateTaskFromNative` (holdouts become hidden tests).
 * - 2 small handwritten tasks.
 * Regenerate the stored fixtures with: bun xerxes/bench/swe/tier1Tasks.ts
 */

import { rm, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { createNativeSweTasks } from '../../playground/sweTasks.js'
import { privateTaskFromNative, writePrivateTaskDir, type PrivateTask } from './manifest.js'

export const TIER1_DIR = import.meta.dir
export const TIER1_MANIFEST = join(TIER1_DIR, 'tier1.manifest.json')
export const TIER1_TASKS_DIR = join(TIER1_DIR, 'tasks')

const PACKAGE_JSON = `${JSON.stringify({ name: 'xerxes-bench-task', private: true, type: 'module' }, null, 2)}\n`

const SLUG_BUGGY = `export function slugify(input: string): string {
  return input.toLowerCase().replace(/[^a-z0-9]/g, '-')
}
`
const SLUG_GOLD = `export function slugify(input: string): string {
  return input.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '')
}
`
const SLUG_BASELINE = `import { expect, test } from 'bun:test'
import { slugify } from '../src/slug.ts'

test('plain words are lower-cased', () => {
  expect(slugify('abc')).toBe('abc')
  expect(slugify('ABC')).toBe('abc')
})
`
const SLUG_REPRO = `import { expect, test } from 'bun:test'
import { slugify } from '../src/slug.ts'

test('runs of separators collapse to one dash', () => {
  expect(slugify('Hello  World')).toBe('hello-world')
})
`
const SLUG_HIDDEN = `import { expect, test } from 'bun:test'
import { slugify } from '../../src/slug.ts'

test('leading and trailing separators are trimmed', () => {
  expect(slugify('--Hi there!--')).toBe('hi-there')
  expect(slugify('  spaced out  ')).toBe('spaced-out')
  expect(slugify('')).toBe('')
  expect(slugify('a.b_c')).toBe('a-b-c')
})
`

const LRU_BUGGY = `export class LruCache<K, V> {
  private readonly map = new Map<K, V>()
  private readonly capacity: number

  constructor(capacity: number) {
    this.capacity = capacity
  }

  get(key: K): V | undefined {
    return this.map.get(key)
  }

  set(key: K, value: V): void {
    if (this.map.has(key)) this.map.delete(key)
    this.map.set(key, value)
    if (this.map.size > this.capacity) {
      const oldest = this.map.keys().next().value as K
      this.map.delete(oldest)
    }
  }

  get size(): number {
    return this.map.size
  }
}
`
const LRU_GOLD = LRU_BUGGY.replace(
  '  get(key: K): V | undefined {\n    return this.map.get(key)\n  }',
  '  get(key: K): V | undefined {\n    if (!this.map.has(key)) return undefined\n    const value = this.map.get(key) as V\n    this.map.delete(key)\n    this.map.set(key, value)\n    return value\n  }',
)
const LRU_BASELINE = `import { expect, test } from 'bun:test'
import { LruCache } from '../src/lru.ts'

test('stores and returns values', () => {
  const cache = new LruCache<string, number>(2)
  cache.set('a', 1)
  expect(cache.get('a')).toBe(1)
  expect(cache.size).toBe(1)
})
`
const LRU_REPRO = `import { expect, test } from 'bun:test'
import { LruCache } from '../src/lru.ts'

test('reading a key makes it most recently used', () => {
  const cache = new LruCache<string, number>(2)
  cache.set('a', 1)
  cache.set('b', 2)
  expect(cache.get('a')).toBe(1)
  cache.set('c', 3)
  expect(cache.get('a')).toBe(1)
  expect(cache.get('b')).toBeUndefined()
})
`
const LRU_HIDDEN = `import { expect, test } from 'bun:test'
import { LruCache } from '../../src/lru.ts'

test('missing reads do not insert and capacity 1 keeps the latest read', () => {
  const cache = new LruCache<string, number | undefined>(1)
  expect(cache.get('nope')).toBeUndefined()
  expect(cache.size).toBe(0)
  cache.set('x', undefined)
  expect(cache.get('x')).toBeUndefined()
  expect(cache.size).toBe(1)
  const two = new LruCache<string, number>(2)
  two.set('a', 1); two.set('b', 2); two.get('a'); two.get('b'); two.get('a')
  two.set('c', 3)
  expect([two.get('a'), two.get('b'), two.get('c')]).toEqual([1, undefined, 3])
})
`

export const HANDWRITTEN_TASKS: readonly PrivateTask[] = [
  {
    kind: 'private', id: 'slugify-separators', difficulty: 'small-1',
    prompt: 'slugify() in src/slug.ts produces repeated dashes for runs of spaces or punctuation (e.g. "Hello  World" gives "hello--world"). Slugs must use single dashes between words.\n',
    repoFiles: [{ path: 'package.json', content: PACKAGE_JSON }, { path: 'src/slug.ts', content: SLUG_BUGGY }, { path: 'test/baseline.test.ts', content: SLUG_BASELINE }, { path: 'test/repro.test.ts', content: SLUG_REPRO }],
    canonicalTests: [{ path: 'test/baseline.test.ts', content: SLUG_BASELINE }, { path: 'test/repro.test.ts', content: SLUG_REPRO }],
    hiddenTests: [{ path: 'test/__holdout__/slug.holdout.test.ts', content: SLUG_HIDDEN }],
    testCommand: ['bun', 'test'], testTimeoutMs: 60_000,
    groundTruthFiles: ['src/slug.ts'],
    referenceFiles: [{ path: 'src/slug.ts', content: SLUG_GOLD }],
  },
  {
    kind: 'private', id: 'lru-get-recency', difficulty: 'small-2',
    prompt: 'LruCache in src/lru.ts evicts the wrong entry: reading a key with get() does not count as a use, so a recently read key can be evicted before an untouched one. Fix it so reads refresh recency.\n',
    repoFiles: [{ path: 'package.json', content: PACKAGE_JSON }, { path: 'src/lru.ts', content: LRU_BUGGY }, { path: 'test/baseline.test.ts', content: LRU_BASELINE }, { path: 'test/repro.test.ts', content: LRU_REPRO }],
    canonicalTests: [{ path: 'test/baseline.test.ts', content: LRU_BASELINE }, { path: 'test/repro.test.ts', content: LRU_REPRO }],
    hiddenTests: [{ path: 'test/__holdout__/lru.holdout.test.ts', content: LRU_HIDDEN }],
    testCommand: ['bun', 'test'], testTimeoutMs: 60_000,
    groundTruthFiles: ['src/lru.ts'],
    referenceFiles: [{ path: 'src/lru.ts', content: LRU_GOLD }],
  },
]

export function buildTier1Tasks(): PrivateTask[] {
  return [...createNativeSweTasks().map(privateTaskFromNative), ...HANDWRITTEN_TASKS]
}

export async function writeTier1Fixtures(): Promise<void> {
  const tasks = buildTier1Tasks()
  await rm(TIER1_TASKS_DIR, { recursive: true, force: true })
  for (const task of tasks) await writePrivateTaskDir(task, join(TIER1_TASKS_DIR, task.id))
  await writeFile(TIER1_MANIFEST, `${JSON.stringify({ version: 1, name: 'tier1', private: tasks.map(t => `tasks/${t.id}`) }, null, 2)}\n`, 'utf8')
}

if (import.meta.main) {
  await writeTier1Fixtures()
  console.log(`wrote ${buildTier1Tasks().length} tasks to ${TIER1_TASKS_DIR}`)
}
