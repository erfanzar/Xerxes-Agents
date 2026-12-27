// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { realpath, stat } from 'node:fs/promises'
import { isAbsolute, relative, resolve } from 'node:path'
import { resolveProjectFileMentionRoot } from './projectFileMentions.js'

export const MAX_ATTACHMENT_BYTES = 100 * 1024
export const MAX_ATTACHMENT_FILES = 20

const UNQUOTED_AT_RE = /(?:^|\s)@([\w\-./\\~][\w\-./\\~:#]*)/g, QUOTED_AT_RE = /(?:^|\s)@"([^"]+)"/g
const ENCODER = new TextEncoder()

/** `ask`: the person decides when the model opens the file, so its contents are not in the message. */
export type MayAttach = (path: string) => boolean | 'ask' | Promise<boolean | 'ask'>

export interface AtMentionedFile { readonly endLine?: number; readonly filePath: string; readonly raw: string; readonly startLine?: number }
export interface RawAtMentionedResource { readonly path: string; readonly text: string; readonly truncated: boolean }
export interface ProcessedAtMentions {
  readonly enhancedMessage: string; readonly mentionedFiles: readonly string[]; readonly resources?: readonly RawAtMentionedResource[]
}

const utf8Bytes = (s: string): number => Buffer.byteLength(s, 'utf8')
const utf8Prefix = (s: string, max: number): string => {
  const buf = ENCODER.encode(s)
  return buf.byteLength <= max ? s : new TextDecoder().decode(buf.subarray(0, max), { stream: true })
}
const escapeXmlAttr = (s: string): string => s.replaceAll('&', '&amp;').replaceAll('"', '&quot;').replaceAll('<', '&lt;').replaceAll('>', '&gt;')

export function extractAtMentionedFiles(text: string): AtMentionedFile[] {
  const mentions: AtMentionedFile[] = [], seen = new Set<string>()
  for (const re of [QUOTED_AT_RE, UNQUOTED_AT_RE]) {
    re.lastIndex = 0
    for (let m = re.exec(text); m; m = re.exec(text)) {
      const raw = m[1] ?? ''
      if (!raw || seen.has(raw)) continue
      seen.add(raw)
      const hash = raw.lastIndexOf('#'), range = hash >= 0 ? /^L(\d+)(?:-L?(\d+))?$/.exec(raw.slice(hash + 1)) : null
      if (!range) { mentions.push({ raw, filePath: raw }); continue }
      const parsedEnd = range[2] ? Number.parseInt(range[2], 10) : undefined
      mentions.push({ raw, filePath: raw.slice(0, hash), startLine: Number.parseInt(range[1] ?? '1', 10), ...(parsedEnd === undefined ? {} : { endLine: parsedEnd }) })
    }
  }
  return mentions
}

/** `mayAttach` answers for a file's real path; one it refuses is named to the model without its contents. */
export async function processAtMentions(text: string, cwd: string, workspaceRoot?: string, mayAttach: MayAttach = () => true): Promise<ProcessedAtMentions> {
  const mentions = extractAtMentionedFiles(text)
  if (!mentions.length) return { enhancedMessage: text, mentionedFiles: [] }
  let root: string | undefined
  try { const c = await realpath(resolve(workspaceRoot ?? (await resolveProjectFileMentionRoot(cwd)))); if ((await stat(c)).isDirectory()) root = c } catch { /* missing */ }
  if (!root) return { enhancedMessage: text, mentionedFiles: [] }

  const fileBlocks: string[] = [], mentionedFiles: string[] = [], resources: RawAtMentionedResource[] = []
  let remaining = MAX_ATTACHMENT_BYTES - utf8Bytes('<attached_files>\n\n</attached_files>')
  const kb = MAX_ATTACHMENT_BYTES / 1024

  for (const mention of mentions.slice(0, MAX_ATTACHMENT_FILES)) {
    const sepBytes = fileBlocks.length ? 2 : 0
    if (remaining <= sepBytes) break
    const file = await readMentionedFile(mention, cwd, root, remaining - sepBytes, mayAttach)
    if (!file) continue
    if ('kept' in file) {
      const block = `<file path="${escapeXmlAttr(file.kept)}">\n<!-- ${file.asks ? 'Not attached: it looks sensitive. Open it with your file tool and the person is asked whether you may read it.' : 'Not attached: the person keeps this file private on this computer, so a cloud model does not get its contents.'} -->\n</file>`
      const bytes = utf8Bytes(block) + sepBytes
      if (bytes > remaining) break
      fileBlocks.push(block); remaining -= bytes
      continue
    }
    const escaped = escapeXmlAttr(file.path), prefix = `<file path="${escaped}">\n`, suffix = '\n</file>'
    const baseBudget = remaining - sepBytes - utf8Bytes(`${prefix}${suffix}`)
    const note = file.truncated
      ? `\n<!-- Note: ${escaped} was truncated (attachment limit is ${kb}KB). Use read_file for the full content. -->`
      : utf8Bytes(file.content) > baseBudget
        ? `\n<!-- Note: ${escaped} was truncated by the ${kb}KB aggregate attachment limit. Use read_file for the full content. -->` : ''
    const contentBudget = remaining - sepBytes - utf8Bytes(`${prefix}${suffix}${note}`)
    if (contentBudget <= 0) break
    const block = `${prefix}${utf8Prefix(file.content, contentBudget)}${suffix}${note}`, blockBytes = utf8Bytes(block) + sepBytes
    if (blockBytes > remaining) break
    mentionedFiles.push(file.path)
    resources.push({ path: file.path, text: utf8Prefix(file.rawContent, contentBudget), truncated: file.truncated || utf8Bytes(file.rawContent) > contentBudget })
    fileBlocks.push(block); remaining -= blockBytes
  }
  if (!fileBlocks.length) return { enhancedMessage: text, mentionedFiles: [], resources: [] }
  return { enhancedMessage: `<attached_files>\n${fileBlocks.join('\n\n')}\n</attached_files>\n\n${text}`, mentionedFiles, resources }
}

async function readMentionedFile(mention: AtMentionedFile, cwd: string, root: string, maxBytes: number, mayAttach: MayAttach) {
  const candidate = isAbsolute(mention.filePath) ? mention.filePath : resolve(cwd, mention.filePath)
  try {
    const canonical = await realpath(candidate), rel = relative(root, canonical)
    if ((rel !== '' && (rel.startsWith('..') || isAbsolute(rel))) || !(await stat(canonical)).isFile()) return undefined
    const may = await mayAttach(canonical)
    if (may !== true) return { kept: canonical, asks: may === 'ask' }
    const blob = Bun.file(canonical), sourceTruncated = blob.size > maxBytes
    const bytes = new Uint8Array(await blob.slice(0, Math.min(blob.size, maxBytes + 1)).arrayBuffer())
    const raw = new TextDecoder('utf-8', { fatal: true }).decode(bytes, { stream: sourceTruncated })
    if (raw.includes('\0')) return undefined
    const lines = raw.split('\n'), start = Math.max(0, (mention.startLine ?? 1) - 1)
    if (start >= lines.length) return undefined
    const end = Math.min(lines.length, Math.max(start + 1, mention.endLine ?? lines.length)), selected = lines.slice(start, end)
    const rawContent = selected.join('\n'), total = sourceTruncated ? `at least ${lines.length}` : String(lines.length)
    const content = `[${canonical}: lines ${start + 1}-${end} of ${total}]\n${selected.map((l, i) => `${start + i + 1} | ${l}`).join('\n')}`
    const truncated = sourceTruncated || utf8Bytes(content) > maxBytes
    return { content: truncated ? utf8Prefix(content, maxBytes) : content, path: canonical, rawContent: sourceTruncated || utf8Bytes(rawContent) > maxBytes ? utf8Prefix(rawContent, maxBytes) : rawContent, truncated }
  } catch { return undefined }
}
