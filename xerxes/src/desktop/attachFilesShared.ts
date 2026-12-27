// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Contract for files dropped on, pasted into or chosen for the message box. */

import { isAbsolutePath } from './chatMediaShared.js'

export const ATTACH_FILES_CHANNEL = 'desktop:attach-file'
/** Files from outside the chat's folder are copied here, so the agent can read them. */
export const ATTACHMENTS_FOLDER = 'Attachments'
export const MAX_ATTACHED_FILES = 20
/** Pasted data without a file behind it travels through memory; real files are copied on disk instead. */
export const MAX_PASTED_BYTES = 50 * 1024 * 1024

export interface AttachFileRequest { readonly cwd: string; readonly source: string | Uint8Array; readonly name: string; /** Folders whose files are not copied to where a cloud model could open them. */ readonly privateFolders?: readonly string[] }
export interface AttachedFile { readonly name: string; /** Relative to the chat's folder, with forward slashes. */ readonly path: string }
export type AttachFileResult = { readonly ok: true; readonly file: AttachedFile } | { readonly ok: false; readonly error: string }

const plainText = (v: unknown, max = 4096): v is string => typeof v === 'string' && v.length > 0 && v.length <= max && !/[\x00-\x1f\x7f]/.test(v)

export function attachFileRequestOf(value: unknown): AttachFileRequest | { readonly error: string } {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return { error: 'the file request is not valid' }
  const { cwd, source, name, privateFolders } = value as Record<string, unknown>
  if (privateFolders !== undefined && !(Array.isArray(privateFolders) && privateFolders.every(f => plainText(f)))) return { error: 'the list of private folders is not valid' }
  if (!plainText(cwd) || !isAbsolutePath(cwd)) return { error: 'the chat has no folder yet' }
  if (!plainText(name, 255)) return { error: 'the file name is not valid' }
  if (source instanceof Uint8Array ? source.length > MAX_PASTED_BYTES : !plainText(source) || !isAbsolutePath(source)) return { error: source instanceof Uint8Array ? 'the file is larger than 50 MB. Save it first, then attach it' : 'the file could not be read' }
  return { cwd, source: source as string | Uint8Array, name, ...(privateFolders === undefined ? {} : { privateFolders: privateFolders as string[] }) }
}

/** The lines added to a message so the agent knows which files came with it. */
export function withAttachedFiles(text: string, files: readonly AttachedFile[]): string {
  if (!files.length) return text
  const list = `Attached ${files.length === 1 ? 'file' : 'files'}:\n${files.map(f => `- ${f.path}`).join('\n')}`
  return text ? `${text}\n\n${list}` : list
}
