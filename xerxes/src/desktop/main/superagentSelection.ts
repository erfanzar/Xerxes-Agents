// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { lstat, mkdir, mkdtemp, readdir, realpath, rm, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { ATTACH_LIMIT, IMAGE_LIMIT, type AttachmentResult } from '../superagentDrop.js'

let pending = 0

/** Only the isolated preload invokes this port. Keep native paths intact for anchored reads and policy checks. */
export async function registerSelection(home: string, source: unknown, extension: unknown, attach: (path: string) => Promise<AttachmentResult>): Promise<AttachmentResult> {
  if (pending >= 4) return { ok: false, error: ATTACH_LIMIT }
  pending++
  try {
    if (typeof source === 'string') return await attach(source)
    if (!(source instanceof Uint8Array) || typeof extension !== 'string' || !/^(png|jpeg|gif|webp)$/.test(extension)) throw new Error('Unsupported clipboard image.')
    if (source.length > IMAGE_LIMIT) throw new Error('Image too large (24 MiB maximum).')
    const root = join(home, 'superagent-clipboard')
    await mkdir(root, { mode: 0o700, recursive: true })
    const info = await lstat(root)
    if (!info.isDirectory() || (info.mode & 0o777) !== 0o700 || info.uid !== process.getuid?.() || await realpath(root) !== root) {
      throw new Error('XERXES needs a private clipboard directory (0700).')
    }
    // A previous process may have crashed between writing the image and removing it.
    let active = 0
    for (const entry of await readdir(root)) {
      if (!/^paste-\w{6}$/.test(entry)) continue
      const path = join(root, entry)
      const stat = await lstat(path).catch(error => { if (error.code !== 'ENOENT') throw error; return null })
      if (stat && stat.mtimeMs < Date.now() - 3600_000) await rm(path, { recursive: true, force: true })
      else if (stat) active++
    }
    if (active >= 4) return { ok: false, error: 'Clipboard storage is full. Try again after the temporary files expire.' }
    const dir = await mkdtemp(join(root, 'paste-'))
    try {
      const file = join(dir, 'Pasted image.' + extension)
      await writeFile(file, source, { flag: 'wx', mode: 0o600 })
      return await attach(file)
    } finally { await rm(dir, { recursive: true, force: true }) }
  } catch (error) {
    return { ok: false, error: error instanceof Error ? error.message : 'Could not attach the selected file.' }
  } finally { pending-- }
}
