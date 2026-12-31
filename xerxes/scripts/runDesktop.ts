// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Launches the branded bundle on macOS and the Electron host elsewhere. */

import { execFileSync } from 'node:child_process'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

import { bundleMainPids } from './desktopProcesses.js'

const packageDirectory = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const bundle = join(packageDirectory, 'dist', 'Xerxes Agents.app')
const bundleBinary = join(bundle, 'Contents', 'MacOS', 'Xerxes Agents')

// A running instance holds the OLD renderer in memory: Electron's
// single-instance handoff means launching again just focuses the stale
// window, and the freshly built bundle (new daemon fingerprint, new UI)
// never loads. Terminate the old instance first so `bun run desktop` always
// opens what it just built. scoped to this exact bundle path — other apps
// named alike are untouched.
if (process.platform === 'darwin') {
  const running = (): number[] => bundleMainPids(execFileSync('ps', ['-axo', 'pid=,ppid=,command='], { encoding: 'utf8', maxBuffer: 32 * 1024 * 1024 }), bundle)
  const pids = running()
  for (const pid of pids) {
    try {
      process.kill(pid, 'SIGTERM')
    } catch {
      // already gone
    }
  }
  if (pids.length) {
    const alive = (): boolean => pids.some(pid => {
      try {
        process.kill(pid, 0)
        return true
      } catch {
        return false
      }
    })
    const deadline = Date.now() + 10_000
    while (alive() && Date.now() < deadline) await new Promise(resolve => setTimeout(resolve, 100))
    if (alive()) {
      console.error('The previous Xerxes Agents window is still closing. Quit it, then run this command again.')
      process.exit(1)
    }
  }
}

const command = process.platform === 'darwin'
  ? [bundleBinary]
  : ['bunx', '--bun', '--no-install', 'electron', join(packageDirectory, 'dist', 'desktop')]

const desktop = Bun.spawn(command, {
  cwd: packageDirectory,
  stdin: 'inherit',
  stdout: 'inherit',
  stderr: 'inherit',
})
process.exitCode = await desktop.exited
