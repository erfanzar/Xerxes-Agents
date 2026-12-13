// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { access, mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'

interface CommandResult { readonly exitCode: number; readonly stderr: string; readonly stdout: string }

/** Install a packed release into an empty project and exercise its CLI and OpenTUI module. */
export async function smokeReleasePackage(archivePath: string): Promise<void> {
  const archive = resolve(archivePath)
  await access(archive)
  const dir = await mkdtemp(join(tmpdir(), 'xerxes-release-smoke-'))
  try {
    await writeFile(join(dir, 'package.json'), `${JSON.stringify({ name: 'xerxes-release-smoke', private: true }, null, 2)}\n`, 'utf8')
    await runChecked([process.execPath, 'add', '--exact', archive], dir, 'install packed release')
    const pkgDir = join(dir, 'node_modules', '@xsimurgh', 'xerxes-agents')
    const version = await runChecked([process.execPath, join(pkgDir, 'bin/xerxes'), '--version'], dir, 'run packed CLI')
    if (!/^\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)?$/u.test(version.stdout.trim())) throw new Error(`Packed CLI returned an invalid version: ${version.stdout.trim()}`)
    const probe = 'const core = await import("@opentui/core"); const react = await import("@opentui/react"); if (typeof core.createCliRenderer !== "function" || typeof react.createRoot !== "function") throw new Error("OpenTUI runtime exports are unavailable"); console.log("opentui-runtime-ok");'
    const openTui = await runChecked([process.execPath, '--eval', probe], dir, 'load packed OpenTUI runtime dependencies')
    if (openTui.stdout.trim() !== 'opentui-runtime-ok') throw new Error(`Packed OpenTUI runtime probe returned unexpected output: ${openTui.stdout.trim()}`)
    const tui = await runChecked([process.execPath, join(pkgDir, 'ui/entry.js')], dir, 'load packed OpenTUI entry')
    if (!tui.stdout.includes('xerxes-tui: no TTY')) throw new Error(`Packed OpenTUI smoke returned unexpected output: ${tui.stdout.trim()}`)
  } finally { await rm(dir, { force: true, recursive: true }) }
}

async function runChecked(command: readonly string[], cwd: string, action: string): Promise<CommandResult> {
  const child = Bun.spawn([...command], { cwd, env: process.env, stdin: 'ignore', stderr: 'pipe', stdout: 'pipe' })
  const [stdout, stderr, exitCode] = await Promise.all([new Response(child.stdout).text(), new Response(child.stderr).text(), child.exited])
  if (exitCode !== 0) throw new Error(`Failed to ${action} (exit ${exitCode}): ${stderr.trim() || stdout.trim()}`)
  return { exitCode, stderr, stdout }
}

if (import.meta.main) {
  const archivePath = process.argv.slice(2).find(a => a !== '--')
  if (!archivePath) { console.error('Usage: bun smokeReleasePackage.ts <release.tgz>'); process.exitCode = 2 }
  else { await smokeReleasePackage(archivePath); console.log(`Release smoke passed: ${resolve(archivePath)}`) }
}
