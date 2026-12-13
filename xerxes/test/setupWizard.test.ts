// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { readFile } from 'node:fs/promises'
import { join } from 'node:path'

import { expect, test } from 'bun:test'

import { runSetupWizard, writeSetupConfig, type SetupStep } from '../src/runtime/setupWizard.js'
import { withTempDir } from './support/tempWorkspace.js'

test('setup wizard applies defaults, preserves supplied answers, and records skipped optional values', () => {
  const res = runSetupWizard({ provider: 'openai', api_key: '' })
  expect(res.answers).toMatchObject({ provider: 'openai', permission_mode: 'accept-all' })
  expect(res.answers).not.toHaveProperty('model')
  expect(res.skipped).toEqual(['model', 'api_key'])
  expect(Object.isFrozen(res.answers)).toBe(true)
})

test('setup wizard validates required answers against caller-provided steps', () => {
  const steps: readonly SetupStep[] = [{ key: 'port', prompt: 'Port', validator: v => typeof v === 'number' && v > 0 }]
  expect(() => runSetupWizard({ port: 0 }, { steps })).toThrow('invalid value for setup step')
  expect(runSetupWizard({ port: 11996 }, { steps }).answers).toEqual({ port: 11996 })
})

test('setup wizard writes safe YAML-compatible scalars without a Python/YAML runtime', () =>
  withTempDir(async dir => {
    const target = join(dir, 'nested', 'config.yaml')
    await writeSetupConfig({ enabled: true, model: 'gpt "quoted"', retries: 2 }, target)
    expect(await readFile(target, 'utf8')).toBe('enabled: true\nmodel: "gpt \\"quoted\\""\nretries: 2\n')
  }, 'xerxes-bun-setup-'))
