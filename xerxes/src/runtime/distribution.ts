// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { existsSync } from 'node:fs'
import { release as osRelease } from 'node:os'
import { resolve } from 'node:path'

const DEFAULT_HOMEPAGE = 'https://github.com/erfanzar/Xerxes-Agents'
const DEFAULT_BUN_FORMULA = 'oven-sh/bun/bun'
const DEFAULT_ENTRYPOINT = 'xerxes/src/cli.ts'

export interface PlatformInfo {
  readonly bunVersion: string; readonly isDarwin: boolean; readonly isLinux: boolean; readonly isTermux: boolean
  readonly isWindows: boolean; readonly isWsl: boolean; readonly platform: string; readonly release: string
}
export interface DetectPlatformOptions {
  readonly bunVersion?: string; readonly environment?: Readonly<Record<string, string | undefined>>
  readonly platform?: string; readonly release?: string
}
export interface HomebrewFormulaOptions {
  readonly bunFormula?: string; readonly entrypoint?: string; readonly homepage?: string
  readonly sha256: string; readonly tarballUrl: string; readonly version: string
}

export const resolveTuiEntry = (moduleDirectory: string, fileExists: (path: string) => boolean = existsSync): string | undefined =>
  ['../ui/entry.js', 'ui/entry.js', '../dist/ui/entry.js', 'ui/opentui/entry.tsx']
    .map(p => resolve(moduleDirectory, p))
    .find(fileExists)

export function detectPlatform(options: DetectPlatformOptions = {}): PlatformInfo {
  const platform = options.platform ?? process.platform
  const release = options.release ?? osRelease()
  const env = options.environment ?? process.env
  const normRel = release.toLowerCase()
  return Object.freeze({
    bunVersion: options.bunVersion ?? Bun.version,
    isDarwin: platform === 'darwin', isLinux: platform === 'linux', isWindows: platform === 'win32',
    isTermux: (env.PREFIX ?? '').startsWith('/data/data/com.termux/') || normRel.includes('termux') || env.TERMUX_VERSION !== undefined,
    isWsl: normRel.includes('microsoft') || env.WSL_DISTRO_NAME !== undefined,
    platform, release,
  })
}

export const TERMUX_UNSUPPORTED_PACKAGES: ReadonlySet<string> = new Set([
  '@playwright/test', 'onnxruntime-node', 'playwright', 'playwright-core',
])

export const isTermuxUnsupportedPackage = (packageName: string): boolean =>
  TERMUX_UNSUPPORTED_PACKAGES.has(packageName.trim().toLowerCase().replaceAll('_', '-'))

export function filterTermuxDependencies(dependencies: Readonly<Record<string, string>>): Readonly<Record<string, string>> {
  const filtered: Record<string, string> = {}
  for (const [name, version] of Object.entries(dependencies)) if (!isTermuxUnsupportedPackage(name)) filtered[name] = version
  return Object.freeze(filtered)
}

export const HOMEBREW_BUN_FORMULA_TEMPLATE = `class XerxesAgent < Formula
  desc "Multi-agent orchestration framework + terminal coding agent"
  homepage {homepage}
  url {tarball_url}
  version {version}
  sha256 {sha256}
  license "Apache-2.0"

  depends_on {bun_formula}

  def install
    libexec.install Dir["*"]
    cd libexec do
      system Formula[{bun_formula}].opt_bin/"bun", "install", "--production", "--frozen-lockfile"
    end
    (bin/"xerxes").write <<~EOS
      #!/bin/bash
      exec "#{Formula[{bun_formula}].opt_bin}/bun" "#{libexec}/{entrypoint}" "$@"
    EOS
    chmod 0755, bin/"xerxes"
  end

  test do
    system bin/"xerxes", "--help"
  end
end
`

export function renderHomebrewFormula(options: HomebrewFormulaOptions): string {
  return HOMEBREW_BUN_FORMULA_TEMPLATE
    .replaceAll('{homepage}', rubyString(options.homepage ?? DEFAULT_HOMEPAGE, 'homepage'))
    .replaceAll('{tarball_url}', rubyString(options.tarballUrl, 'tarballUrl'))
    .replaceAll('{version}', rubyString(options.version, 'version'))
    .replaceAll('{sha256}', rubyString(options.sha256, 'sha256'))
    .replaceAll('{bun_formula}', rubyString(options.bunFormula ?? DEFAULT_BUN_FORMULA, 'bunFormula'))
    .replaceAll('{entrypoint}', formulaPath(options.entrypoint ?? DEFAULT_ENTRYPOINT, 'entrypoint'))
}

export const BUN_SHELL_INSTALL_SNIPPET = `#!/usr/bin/env bash
set -euo pipefail
if ! command -v bun >/dev/null 2>&1; then
  echo "Installing Bun..."
  curl -fsSL https://bun.sh/install | bash
  export BUN_INSTALL="\${BUN_INSTALL:-$HOME/.bun}"
  export PATH="$BUN_INSTALL/bin:$PATH"
fi
: "\${XERXES_PACKAGE:?Set XERXES_PACKAGE to a release-approved npm package or source spec.}"
bun add --global "$XERXES_PACKAGE"
echo "Xerxes installed through Bun. Restart your shell, then run 'xerxes'."
`

export const BUN_POWERSHELL_INSTALL_SNIPPET = `$ErrorActionPreference = 'Stop'
if (-not (Get-Command bun -ErrorAction SilentlyContinue)) {
  Write-Host "Installing Bun..."
  powershell -c "irm bun.sh/install.ps1|iex"
}
if (-not $env:XERXES_PACKAGE) {
  throw "Set XERXES_PACKAGE to a release-approved npm package or source spec."
}
bun add --global $env:XERXES_PACKAGE
Write-Host "Xerxes installed through Bun."
`

function rubyString(value: string, field: string): string {
  if (!value.trim()) throw new TypeError(`${field} must not be empty`)
  if (value.includes('\r') || value.includes('\n')) throw new TypeError(`${field} must not contain a newline`)
  return JSON.stringify(value)
}

function formulaPath(value: string, field: string): string {
  if (!value.trim()) throw new TypeError(`${field} must not be empty`)
  if (value.startsWith('/') || value.includes('\\') || value.includes('\r') || value.includes('\n') || value.split('/').some(s => s === '..')) {
    throw new TypeError(`${field} must be a relative, newline-free path`)
  }
  return value
}
