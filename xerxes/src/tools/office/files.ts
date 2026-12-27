// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdir, readFile, stat, writeFile } from 'node:fs/promises'
import { dirname, extname, isAbsolute, join } from 'node:path'
import { fileURLToPath } from 'node:url'

import { isAlreadyExistsError, isMissingFileError } from '../../core/atomicFs.js'
import { ValidationError } from '../../core/errors.js'
import { errorMessage } from '../../core/parse.js'
import type { DocxLengthOptions } from './docxPages.js'
import { pictureInfo, type PictureInfo } from './package.js'

export interface OfficeToolOptions {
  /** Resolve a workspace path to write. Called again after the folder exists, so a swapped-in symlink is caught. */
  readonly resolvePath: (candidate: string) => Promise<string>
  /** Resolve a path to read. Defaults to resolvePath. */
  readonly resolveReadable?: (candidate: string) => Promise<string>
  readonly now?: () => Date
  /** How the length of a Word file is measured; tests replace it. */
  readonly length?: DocxLengthOptions
}

export const MAX_OFFICE_BYTES = 100_000_000
const MAX_PICTURE_BYTES = 20_000_000, MAX_PICTURES_BYTES = 60_000_000, MAX_WARNINGS = 8

const readable = (options: OfficeToolOptions): (path: string) => Promise<string> => options.resolveReadable ?? options.resolvePath

export async function readInputFile(path: string, field: string, maxBytes: number, options: OfficeToolOptions): Promise<Uint8Array> {
  const resolved = await readable(options)(path)
  try {
    const info = await stat(resolved)
    if (!info.isFile()) throw new ValidationError(field, 'is not a file', path)
    if (info.size > maxBytes) throw new ValidationError(field, `is larger than ${Math.round(maxBytes / 1_000_000)} MB`, path)
    return new Uint8Array(await readFile(resolved))
  } catch (error) {
    if (isMissingFileError(error)) throw new ValidationError(field, 'does not exist', path)
    throw error
  }
}

/** Refuse early, before any work, when the file is there and may not be replaced. */
export async function assertWritable(path: string, field: string, overwrite: boolean, options: OfficeToolOptions): Promise<void> {
  const target = await options.resolvePath(path)
  if (overwrite) return
  try { await stat(target) } catch (error) { if (isMissingFileError(error)) return; throw error }
  throw new ValidationError(field, 'already exists; pass overwrite=true to replace it', path)
}

export async function writeOfficeFile(path: string, field: string, bytes: Uint8Array, overwrite: boolean, options: OfficeToolOptions): Promise<void> {
  await mkdir(dirname(await options.resolvePath(path)), { recursive: true })
  const checked = await options.resolvePath(path)
  try { await writeFile(checked, bytes, overwrite ? {} : { flag: 'wx' }) }
  catch (error) { if (isAlreadyExistsError(error)) throw new ValidationError(field, 'already exists; pass overwrite=true to replace it', path); throw error }
}

/** Read the pictures a document names. One that cannot be used is left out, and the warning says why. */
export async function loadPictures(sources: readonly string[], baseDir: string | undefined, options: OfficeToolOptions): Promise<{ readonly pictures: ReadonlyMap<string, PictureInfo>; readonly warnings: string[] }> {
  const pictures = new Map<string, PictureInfo>(), warnings: string[] = []
  let total = 0
  for (const src of new Set(sources)) {
    const shown = src.length > 80 ? `${src.slice(0, 79)}…` : src
    try {
      let bytes: Uint8Array
      const data = /^data:image\/[\w.+-]+;base64,([A-Za-z0-9+/=\s]+)$/iu.exec(src)
      if (data) bytes = new Uint8Array(Buffer.from(data[1]!, 'base64'))
      else if (/^(?!file:)[a-z][\w+.-]+:/iu.test(src) || src.startsWith('//')) { warnings.push(`Image ${shown} was left out: web pictures are not downloaded. Save it in the folder first.`); continue }
      else {
        const path = /^file:/iu.test(src) ? fileURLToPath(src) : safeDecode(src)
        bytes = await readInputFile(baseDir === undefined || isAbsolute(path) ? path : join(baseDir, path), 'image', MAX_PICTURE_BYTES, options)
      }
      if ((total += bytes.byteLength) > MAX_PICTURES_BYTES) { warnings.push(`Image ${shown} was left out: the pictures together are too large.`); continue }
      const picture = pictureInfo(bytes)
      if (!picture) { warnings.push(`Image ${shown} was left out: use a PNG, JPEG or GIF picture.`); continue }
      pictures.set(src, picture)
    } catch (error) { warnings.push(`Image ${shown} was left out: ${errorMessage(error)}`) }
  }
  return { pictures, warnings: warnings.length > MAX_WARNINGS ? [...warnings.slice(0, MAX_WARNINGS), `${warnings.length - MAX_WARNINGS} more pictures were left out.`] : warnings }
}

const safeDecode = (path: string): string => { try { return decodeURIComponent(path) } catch { return path } }
export const hasExtension = (path: string, extension: string): boolean => extname(path).toLowerCase() === extension
