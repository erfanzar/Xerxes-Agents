// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { resolve } from 'node:path'

import { expect, test } from 'bun:test'

import {
  BUN_POWERSHELL_INSTALL_SNIPPET, BUN_SHELL_INSTALL_SNIPPET, TERMUX_UNSUPPORTED_PACKAGES,
  detectPlatform, filterTermuxDependencies, isTermuxUnsupportedPackage, renderHomebrewFormula, resolveTuiEntry,
} from '../src/runtime/distribution.js'

test('TUI entry resolution supports staged packages and source workspaces', () => {
  const pkgBin = '/tmp/xerxes-release/bin', pkgEntry = resolve(pkgBin, '../ui/entry.js')
  const wsMod = '/workspace/xerxes/dist', wsEntry = resolve(wsMod, 'ui/entry.js')
  const srcMod = '/workspace/xerxes/src', srcBundle = resolve(srcMod, '../dist/ui/entry.js'), srcEntry = resolve(srcMod, 'ui/opentui/entry.tsx')
  expect(resolveTuiEntry(pkgBin, p => p === pkgEntry)).toBe(pkgEntry)
  expect(resolveTuiEntry(wsMod, p => p === wsEntry)).toBe(wsEntry)
  expect(resolveTuiEntry(srcMod, p => p === srcBundle)).toBe(srcBundle)
  expect(resolveTuiEntry(srcMod, p => p === srcEntry)).toBe(srcEntry)
  expect(resolveTuiEntry(srcMod, p => p === srcBundle || p === srcEntry)).toBe(srcBundle)
  expect(resolveTuiEntry(pkgBin, () => false)).toBeUndefined()
})

test('Bun platform detection identifies Termux and WSL from injected host values', () => {
  const termux = detectPlatform({
    bunVersion: '1.3.12', environment: { PREFIX: '/data/data/com.termux/files/usr' }, platform: 'linux', release: '6.1.0-android',
  })
  expect(termux).toEqual({
    bunVersion: '1.3.12', isDarwin: false, isLinux: true, isTermux: true, isWindows: false, isWsl: false, platform: 'linux', release: '6.1.0-android',
  })
  expect(Object.isFrozen(termux)).toBe(true)
  expect(detectPlatform({
    bunVersion: '1.3.12', environment: { WSL_DISTRO_NAME: 'Ubuntu-24.04' }, platform: 'linux', release: '6.6.87.2-microsoft-standard-WSL2',
  })).toMatchObject({ isLinux: true, isTermux: false, isWsl: true })
  expect(detectPlatform({ bunVersion: '1.3.12', platform: 'win32', release: '10.0.26100' }))
    .toMatchObject({ isDarwin: false, isLinux: false, isWindows: true })
})

test('Termux filtering copies npm dependency maps and only removes declared unsupported packages', () => {
  const deps = { '@playwright/test': '^1.52.0', fastify: '^5.3.0', 'onnxruntime-node': '^1.22.0', playwright: '^1.52.0' }
  const filtered = filterTermuxDependencies(deps)
  expect(filtered).toEqual({ fastify: '^5.3.0' })
  expect(deps).toHaveProperty('playwright', '^1.52.0')
  expect(isTermuxUnsupportedPackage('PLAYWRIGHT_CORE')).toBe(true)
  expect(isTermuxUnsupportedPackage('fastify')).toBe(false)
  expect(TERMUX_UNSUPPORTED_PACKAGES).toContain('@playwright/test')
  expect(Object.isFrozen(filtered)).toBe(true)
})

test('the Homebrew renderer emits a Bun source formula without Python packaging claims', () => {
  const formula = renderHomebrewFormula({ sha256: 'deadbeef', tarballUrl: 'https://example.test/xerxes-agent-0.3.0.tar.gz', version: '0.3.0' })
  for (const s of [
    'class XerxesAgent < Formula', 'version "0.3.0"', 'sha256 "deadbeef"', 'depends_on "oven-sh/bun/bun"',
    '"install", "--production", "--frozen-lockfile"', 'xerxes/src/cli.ts', 'system bin/"xerxes", "--help"',
  ]) expect(formula).toContain(s)
  expect(formula).not.toContain('Language::Python')
  expect(formula).not.toContain('python@3.11')
  expect(() => renderHomebrewFormula({ sha256: 'a', tarballUrl: 'https://example.test/archive\nmalicious', version: '0.3.0' })).toThrow('tarballUrl must not contain a newline')
  expect(() => renderHomebrewFormula({ entrypoint: '../cli.ts', sha256: 'a', tarballUrl: 'https://example.test/archive', version: '0.3.0' })).toThrow('entrypoint must be a relative')
})

test('Bun install snippets require a release-approved spec instead of asserting a registry publication', () => {
  for (const s of ['https://bun.sh/install', 'XERXES_PACKAGE', 'bun add --global "$XERXES_PACKAGE"']) expect(BUN_SHELL_INSTALL_SNIPPET).toContain(s)
  expect(BUN_SHELL_INSTALL_SNIPPET).not.toContain('uv pip install')
  for (const s of ['bun.sh/install.ps1', 'XERXES_PACKAGE', 'bun add --global $env:XERXES_PACKAGE']) expect(BUN_POWERSHELL_INSTALL_SNIPPET).toContain(s)
  expect(BUN_POWERSHELL_INSTALL_SNIPPET).not.toContain('uv tool install')
})
