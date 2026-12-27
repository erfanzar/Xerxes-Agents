// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { execFile } from 'node:child_process'

import { appName, isNote, OPENS_WITH_JXA, readerOf } from '../../core/fileOpeners.js'

type Run = (command: string, args: readonly string[]) => Promise<string>
const run: Run = (command, args) => new Promise((resolve, reject) => {
  execFile(command, [...args], { timeout: 5_000, env: { PATH: '/usr/bin:/bin', LANG: 'en_US.UTF-8' } }, (error, stdout) => { if (error) reject(error); else resolve(stdout) })
})

/** Opens a file in its app, and a note in TextEdit where this Mac would start Xcode for it. Returns what went wrong, or ''. */
export async function openDocument(path: string, open: (path: string) => Promise<string>, options: { readonly platform?: NodeJS.Platform; readonly run?: Run } = {}): Promise<string> {
  if ((options.platform ?? process.platform) === 'darwin' && isNote(path)) {
    try {
      const start = options.run ?? run, app = appName(await start('/usr/bin/osascript', ['-l', 'JavaScript', '-e', OPENS_WITH_JXA, path]))
      if (app && readerOf(path, app) !== app) { await start('/usr/bin/open', ['-e', path]); return '' }
    } catch { /* its own app will do */ }
  }
  return open(path)
}
