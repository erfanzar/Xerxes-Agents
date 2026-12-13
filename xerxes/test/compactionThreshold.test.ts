// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { readFile, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import {
  compactionSettingsPath, compactionThresholdTokens, DEFAULT_AUTO_COMPACT_THRESHOLD, describeCompactionThreshold,
  optionalCompactionThreshold, parseCompactionThreshold, readCompactionSetting, saveCompactionSetting,
} from '../src/context/compactionThreshold.js'
import { withTempDir } from './support/tempWorkspace.js'

test('the default compacts at 60% of the prompt budget', () => {
  expect(DEFAULT_AUTO_COMPACT_THRESHOLD).toBe(0.6)
  expect(compactionThresholdTokens(1_048_576, DEFAULT_AUTO_COMPACT_THRESHOLD)).toBe(629_145)
})

test('a threshold is a share of the window or an absolute token count', () => {
  for (const [budget, threshold, expected] of [
    [1_048_576, 0.75, 786_432], [1_048_576, 400_000, 400_000], [200_000, 400_000, 120_000],
    [400_000, 400_000, 240_000], [1_048_576, 0, 0], [0, 0.6, 0], [100_000, 4, 100_000],
  ] as const) expect(compactionThresholdTokens(budget, threshold)).toBe(expected)
})

test('people can type percentages, fractions, token counts or off', () => {
  for (const [raw, expected] of [
    ['60%', 0.6], ['75', 0.75], [0.7, 0.7], [' 400k ', 400_000], ['400K tokens', 400_000],
    ['1m', 1_000_000], ['1,048,576', 1_048_576], [400_000, 400_000], ['off', 0], [0, 0],
  ] as const) expect(parseCompactionThreshold(raw)).toBe(expected)
  for (const bad of ['', 'soon', '150%', '-5%', '500', 512, -1, '0.5k', null, undefined, {}, Number.NaN]) {
    expect(() => parseCompactionThreshold(bad)).toThrow('auto_compact_threshold')
    expect(optionalCompactionThreshold(bad)).toBeUndefined()
  }
})

test('thresholds read back as people wrote them', () => {
  for (const [value, label] of [
    [0.6, '60%'], [0.725, '72.5%'], [400_000, '400K tokens'], [1_000_000, '1M tokens'], [1_048_576, '1,048,576 tokens'], [0, 'off'],
  ] as const) {
    expect(describeCompactionThreshold(value)).toBe(label)
    expect(parseCompactionThreshold(describeCompactionThreshold(value))).toBe(value)
  }
})

test('the saved threshold round-trips, and a bad value never reaches the file', async () => {
  await withTempDir(async home => {
    const file = compactionSettingsPath(home)
    expect(file).toBe(join(home, 'daemon', 'compaction.json'))
    expect(readCompactionSetting(file)).toBeUndefined()
    expect(saveCompactionSetting(file, '400k')).toBe(400_000)
    expect(readCompactionSetting(file)).toBe(400_000)
    expect(() => saveCompactionSetting(file, 'whenever')).toThrow('auto_compact_threshold')
    expect(readCompactionSetting(file)).toBe(400_000)
    expect(JSON.parse(await readFile(file, 'utf8'))).toEqual({ version: 1, auto_compact_threshold: 400_000 })
    await writeFile(file, '{not json')
    expect(readCompactionSetting(file)).toBeUndefined()
  }, 'xerxes-compaction-setting-')
})
