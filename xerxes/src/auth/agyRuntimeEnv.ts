// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { homedir } from 'node:os'
import { join } from 'node:path'

import { readJson } from '../core/atomicFs.js'
import { asRecord } from '../core/parse.js'

export const AGY_ALLOWED_ENV_KEYS = [
  'GEMINI_API_KEY', 'GOOGLE_GEMINI_BASE_URL', 'AGY_ADC_AUTH', 'GOOGLE_CLOUD_QUOTA_PROJECT', 'GOOGLE_CLOUD_LOCATION',
] as const

export type AgyEnvKey = (typeof AGY_ALLOWED_ENV_KEYS)[number]

export const AGY_OUTER_HOST_ENV_KEYS = [
  'AGY_ACP_FORCE_FILE_STORAGE', 'ANTIGRAVITY_AGENT', 'ANTIGRAVITY_AGENTAPI_EXE', 'ANTIGRAVITY_APP_DATA_DIR',
  'ANTIGRAVITY_CONVERSATION_ID', 'ANTIGRAVITY_CSRF_TOKEN', 'ANTIGRAVITY_LS_ADDRESS', 'ANTIGRAVITY_LS_VERSION',
  'ANTIGRAVITY_PROJECT_ID', 'ANTIGRAVITY_SOURCE_METADATA', 'ANTIGRAVITY_TRAJECTORY_ID',
] as const

const AGY_OUTER_SANDBOX_MARKER_KEYS = [
  'AGY_ACP_FORCE_FILE_STORAGE', 'ANTIGRAVITY_AGENT', 'ANTIGRAVITY_APP_DATA_DIR', 'ANTIGRAVITY_LS_ADDRESS',
] as const

export const AGY_STRIPPED_XERXES_ENV_KEYS = [
  'XERXES_BUN_DAEMON', 'XERXES_CWD', 'XERXES_DAEMON_BUILD_ID', 'XERXES_HOME',
  'XERXES_PROJECT_DIR', 'XERXES_SOCKET_PATH', 'CHROME_CRASHPAD_PIPE_NAME', 'ELECTRON_RUN_AS_NODE',
] as const

const ALLOWED_SET: ReadonlySet<string> = new Set(AGY_ALLOWED_ENV_KEYS)

export const hasOuterAgyHostEnv = (env: Readonly<Record<string, string | undefined>>): boolean =>
  AGY_OUTER_SANDBOX_MARKER_KEYS.some(key => typeof env[key] === 'string' && env[key]!.trim().length > 0)

export function buildAgySubprocessEnv(baseEnv: Readonly<Record<string, string | undefined>>): Record<string, string | undefined> {
  const sanitized: Record<string, string | undefined> = { ...baseEnv }
  for (const key of AGY_OUTER_HOST_ENV_KEYS) sanitized[key] = undefined
  for (const key of AGY_STRIPPED_XERXES_ENV_KEYS) sanitized[key] = undefined
  for (const key of Object.keys(baseEnv)) {
    if (key.startsWith('XERXES_') && !key.startsWith('XERXES_TEST_')) sanitized[key] = undefined
  }
  if (hasOuterAgyHostEnv(baseEnv)) sanitized.GEMINI_HOME = undefined
  sanitized.PYTHONUNBUFFERED = '1'
  return sanitized
}

export const agyRuntimeEnvPath = (home = homedir()): string =>
  join(home, '.xerxes', 'provider-accounts', 'agy', 'env.json')

export async function loadAgyRuntimeEnv(home = homedir()): Promise<Record<string, string>> {
  const parsed = asRecord(await readJson(agyRuntimeEnvPath(home)))
  if (!parsed) return {}
  const env: Record<string, string> = {}
  for (const [key, value] of Object.entries(parsed)) {
    if (!ALLOWED_SET.has(key) || typeof value !== 'string') continue
    const trimmed = value.trim()
    if (trimmed === '' || trimmed.length > 16_384 || /[\0\r\n]/.test(trimmed)) continue
    env[key] = trimmed
  }
  return env
}
