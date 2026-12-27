// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Puts an attached file where the agent can read it: left alone inside the chat's folder, otherwise copied into it. */

import { constants } from 'node:fs'
import { copyFile, lstat, mkdir, realpath, stat, writeFile } from 'node:fs/promises'
import { basename, extname, isAbsolute, join, relative, sep } from 'node:path'

import { ATTACHMENTS_FOLDER, type AttachFileRequest, type AttachFileResult } from '../attachFilesShared.js'

const codeOf = (error: unknown): unknown => typeof error === 'object' && error !== null && 'code' in error ? error.code : undefined

function reasonOf(error: unknown): string {
  const code = codeOf(error)
  if (code === 'ENOENT' || code === 'ENOTDIR') return 'It is no longer there.'
  if (code === 'EACCES' || code === 'EPERM') return 'Xerxes is not allowed to read it, or to write to this chat’s folder.'
  return code === 'ENOSPC' ? 'This disk is full.' : 'It could not be copied into this chat’s folder.'
}

const isInside = (folder: string, path: string): boolean => { const inner = relative(folder, path); return !inner || (!isAbsolute(inner) && inner.split(sep)[0] !== '..') }

/** A name that is safe on every system and cannot leave the folder. */
export function attachmentName(name: string): string {
  const clean = basename(name.replaceAll('\\', '/')).replace(/[<>:"|?*\x00-\x1f\x7f]/g, '-').replace(/^\.+/, '').trim()
  return clean.slice(-180) || 'file'
}

export async function attachFile(request: AttachFileRequest): Promise<AttachFileResult> {
  const name = attachmentName(request.name)
  try {
    // The folder can be gone (moved, or on a drive that was taken out); that is a different answer from a missing file.
    const root = await realpath(request.cwd).catch(() => undefined)
    if (root === undefined) return { ok: false, error: `Could not attach “${name}”. This chat’s folder is no longer there. Choose another folder below the message box.` }
    if (typeof request.source === 'string') {
      const source = await realpath(request.source), inside = relative(root, source), info = await stat(source)
      if (inside && !isAbsolute(inside) && inside.split(sep)[0] !== '..') return { ok: true, file: { name, path: inside.split(sep).join('/') } }
      if (info.isDirectory()) return { ok: false, error: `“${name}” is a folder. Open it as this chat’s folder instead, from the folder name below the message box.` }
      // The copy would sit in a folder the cloud model works in. A chat in the private folder itself needs none.
      const kept = (await Promise.all((request.privateFolders ?? []).map(f => realpath(f).catch(() => undefined)))).find(f => f !== undefined && isInside(f, source) && !isInside(f, root))
      if (kept !== undefined) return { ok: false, error: `“${name}” is in a folder you keep private, so it was not copied into this chat’s folder, where the cloud model can open files. Start a chat in “${basename(kept)}” to work with it.` }
      if (!info.isFile()) return { ok: false, error: `“${name}” is not a file Xerxes can attach.` }
    }
    const folder = join(root, ATTACHMENTS_FOLDER)
    await mkdir(folder, { recursive: true })
    // A link here could point the copy somewhere else.
    if (!(await lstat(folder)).isDirectory()) return { ok: false, error: `Could not attach “${name}”. “${ATTACHMENTS_FOLDER}” in this chat’s folder is not a folder.` }
    const ext = extname(name), stem = name.slice(0, name.length - ext.length)
    for (let n = 1; n <= 200; n++) {
      const file = n === 1 ? name : `${stem} ${n}${ext}`, target = join(folder, file)
      try {
        if (typeof request.source === 'string') await copyFile(request.source, target, constants.COPYFILE_EXCL | constants.COPYFILE_FICLONE)
        else await writeFile(target, request.source, { flag: 'wx' })
        return { ok: true, file: { name: file, path: `${ATTACHMENTS_FOLDER}/${file}` } }
      } catch (error) { if (codeOf(error) !== 'EEXIST') throw error }
    }
    return { ok: false, error: `Could not attach “${name}”. This chat’s folder already has many files with that name.` }
  } catch (error) {
    return { ok: false, error: `Could not attach “${name}”. ${reasonOf(error)}` }
  }
}
