// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { chmod, mkdir, writeFile } from 'node:fs/promises'
import { dirname } from 'node:path'

import { DEFAULT_PERMISSION_MODE } from '../streaming/permissions.js'

export type SetupValidator = (value: unknown) => boolean
export interface SetupStep { readonly default?: unknown; readonly key: string; readonly optional?: boolean; readonly prompt: string; readonly validator?: SetupValidator }
export interface WizardResult { readonly answers: Readonly<Record<string, unknown>>; readonly skipped: readonly string[] }
export interface RunWizardOptions { readonly steps?: readonly SetupStep[] }

export const DEFAULT_SETUP_STEPS: readonly SetupStep[] = Object.freeze([
  { key: 'provider', prompt: 'Which LLM provider? (any provider Xerxes can drive)' },
  { key: 'model', prompt: 'Model id (blank: the first model the provider reports)', optional: true },
  { key: 'api_key', prompt: 'API key (paste or skip if an environment variable is set)', optional: true },
  { key: 'permission_mode', prompt: 'Permission mode [auto/accept-all/manual]', default: DEFAULT_PERMISSION_MODE },
  { key: 'enable_voice', prompt: 'Enable voice mode? [y/N]', default: 'n' },
  { key: 'messaging_platform', prompt: 'Bridge a messaging platform? [none/telegram/discord/slack]', default: 'none' },
])

export function runSetupWizard(answers: Readonly<Record<string, unknown>> = {}, options: RunWizardOptions = {}): WizardResult {
  const resolved: Record<string, unknown> = {}
  const skipped: string[] = []
  for (const step of options.steps ?? DEFAULT_SETUP_STEPS) {
    const raw = answers[step.key]
    const value = raw === undefined || raw === null || raw === '' ? step.default : raw
    if (step.optional && (value === undefined || value === null || value === '')) { skipped.push(step.key); continue }
    if (step.validator && !step.validator(value)) throw new Error(`invalid value for setup step ${JSON.stringify(step.key)}`)
    resolved[step.key] = value
  }
  return Object.freeze({ answers: Object.freeze({ ...resolved }), skipped: Object.freeze([...skipped]) })
}

const yamlScalar = (v: unknown): string =>
  typeof v === 'number' || typeof v === 'boolean' ? String(v) : (v === undefined || v === null) ? 'null' : JSON.stringify(v)

export async function writeSetupConfig(answers: Readonly<Record<string, unknown>>, target: string): Promise<string> {
  await mkdir(dirname(target), { recursive: true, mode: 0o700 })
  const body = `${Object.entries(answers).map(([k, v]) => `${k}: ${yamlScalar(v)}`).join('\n')}\n`
  await writeFile(target, body, { encoding: 'utf8', mode: 0o600 })
  await chmod(target, 0o600)
  return target
}
