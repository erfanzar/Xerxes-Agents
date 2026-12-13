// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdirSync, readFileSync, renameSync, statSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'

import { ValidationError } from '../core/errors.js'
import { isRecord, lruGet, lruSet } from './shared.js'

export const DEFAULT_AUTO_COMPACT_THRESHOLD = 0.6
export const MIN_THRESHOLD_TOKENS = 1024

interface CachedSetting { readonly mtimeMs: number; readonly size: number; readonly ino: number; readonly value: number | undefined }
const settingCache = new Map<string, CachedSetting>()
const ensuredDirs = new Map<string, true>()
const MAX_SETTING_CACHE = 16
const MAX_ENSURED_DIRS = 64

export function normalizeCompactionThreshold(value: number): number {
  if (!Number.isFinite(value) || value <= 0) return 0
  return value <= 1 ? value : value < MIN_THRESHOLD_TOKENS ? 1 : Math.floor(value)
}

export function compactionThresholdTokens(promptBudget: number, threshold: number): number {
  const n = normalizeCompactionThreshold(threshold)
  if (n <= 0 || !Number.isFinite(promptBudget) || promptBudget <= 0) return 0
  const budget = Math.floor(promptBudget)
  return n <= 1 ? Math.floor(budget * n) : n < budget ? n : Math.floor(budget * DEFAULT_AUTO_COMPACT_THRESHOLD)
}

export function parseCompactionThreshold(value: unknown): number {
  const parsed = readThreshold(value)
  if (parsed === undefined) {
    throw new ValidationError(
      'auto_compact_threshold',
      `must be a percentage such as 60%, a fraction such as 0.6, a token count of at least ${MIN_THRESHOLD_TOKENS} such as 400k, or off`,
      value,
    )
  }
  return parsed
}

export const optionalCompactionThreshold = (value: unknown): number | undefined => readThreshold(value)

export function describeCompactionThreshold(value: number): string {
  const n = normalizeCompactionThreshold(value)
  if (n <= 0) return 'off'
  if (n <= 1) return `${Math.round(n * 1000) / 10}%`
  if (n % 1_000_000 === 0) return `${n / 1_000_000}M tokens`
  if (n % 1_000 === 0) return `${n / 1_000}K tokens`
  return `${n.toLocaleString('en-US')} tokens`
}

export const compactionSettingsPath = (home: string): string => join(home, 'daemon', 'compaction.json')

export function readCompactionSetting(file: string): number | undefined {
  let st: { mtimeMs: number; size: number; ino: number }
  try { st = statSync(file) } catch { settingCache.delete(file); return undefined }
  const hit = lruGet(settingCache, file, MAX_SETTING_CACHE)
  if (hit && hit.mtimeMs === st.mtimeMs && hit.size === st.size && hit.ino === st.ino) return hit.value
  let value: number | undefined
  try {
    const parsed: unknown = JSON.parse(readFileSync(file, 'utf8'))
    value = isRecord(parsed) ? optionalCompactionThreshold(parsed.auto_compact_threshold) : undefined
  } catch { value = undefined }
  lruSet(settingCache, file, { mtimeMs: st.mtimeMs, size: st.size, ino: st.ino, value }, MAX_SETTING_CACHE)
  return value
}

export function saveCompactionSetting(file: string, threshold: unknown): number {
  const parsed = parseCompactionThreshold(threshold)
  const dir = dirname(file)
  const temp = `${file}.tmp-${process.pid}`
  const payload = `${JSON.stringify({ version: 1, auto_compact_threshold: parsed })}\n`
  if (!ensuredDirs.has(dir)) { mkdirSync(dir, { recursive: true }); lruSet(ensuredDirs, dir, true, MAX_ENSURED_DIRS) }
  try { writeFileSync(temp, payload, { encoding: 'utf8', mode: 0o600 }) }
  catch { mkdirSync(dir, { recursive: true }); writeFileSync(temp, payload, { encoding: 'utf8', mode: 0o600 }) }
  renameSync(temp, file)
  try {
    const st = statSync(file)
    lruSet(settingCache, file, { mtimeMs: st.mtimeMs, size: st.size, ino: st.ino, value: parsed }, MAX_SETTING_CACHE)
  } catch { settingCache.delete(file) }
  return parsed
}

function readThreshold(value: unknown): number | undefined {
  const fromNum = (n: number): number | undefined =>
    !Number.isFinite(n) || n < 0 ? undefined : n <= 1 ? n : n <= 100 ? n / 100 : n >= MIN_THRESHOLD_TOKENS ? Math.floor(n) : undefined
  if (typeof value === 'number') return fromNum(value)
  if (typeof value !== 'string') return undefined
  const text = value.trim().toLowerCase().replace(/[\s,_]/g, '').replace(/tokens?$/, '')
  if (text === 'off') return 0
  const m = /^(\d+(?:\.\d+)?)(%|k|m)?$/.exec(text)
  if (!m) return undefined
  const amount = Number(m[1])
  const unit = m[2]
  if (unit === '%') return amount >= 0 && amount <= 100 ? amount / 100 : undefined
  if (unit === 'k') return amount * 1_000 >= MIN_THRESHOLD_TOKENS ? Math.floor(amount * 1_000) : undefined
  if (unit === 'm') return amount * 1_000_000 >= MIN_THRESHOLD_TOKENS ? Math.floor(amount * 1_000_000) : undefined
  return fromNum(amount)
}
