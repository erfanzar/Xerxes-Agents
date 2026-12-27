// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** How the data boundary compares paths, and how it reads the files a command names. */

import { realpathSync } from 'node:fs'
import { homedir } from 'node:os'
import { basename, dirname, join, resolve, sep } from 'node:path'

import type { JsonObject } from '../types/toolCalls.js'
import { analyzeShellCommand } from './shellAnalysis.js'

export type ShellInput =
  | { readonly kind: 'argv'; readonly command: string; readonly args: readonly string[]; readonly workdir?: string; readonly stdin?: string }
  | { readonly kind: 'shell'; readonly text: string; readonly workdir?: string; readonly stdin?: string }

export const SHELL_TOOLS = new Set(['exec_command', 'ExecuteShell', 'Bash', 'shell', 'pty_open', 'pty_write'])
export const WRITE_TOOLS = new Set([
  'Write', 'WriteFile', 'write_file', 'Edit', 'FileEditTool', 'ApplyPatchTool', 'find_and_replace', 'MultiEdit',
  'AppendFile', 'NotebookEdit', 'NotebookEditTool', 'copy_file', 'move_file', 'delete_file', 'XlsxWriter', 'XlsxConvert', 'PdfWriter',
  'PdfEditor', 'DocxWriter', 'SlidesWriter', 'OfficeEditor', 'generate_image',
])
export const DIRECTORY_LIST_TOOLS = new Set(['ListDir', 'list_directory'])
export const CONTENT_SEARCH_TOOLS = new Set(['GrepTool', 'Grep'])
export const NAME_GLOB_TOOLS = new Set(['GlobTool', 'Glob'])
export const PATH_KEYS = ['file_path', 'path', 'directory_path', 'directory', 'notebook_path', 'source', 'destination', 'output_path', 'repo_path', 'source_path', 'template_path', 'append_to'] as const
const FOLD_CASE = process.platform === 'darwin' || process.platform === 'win32'

const strField = (v: unknown): string | undefined => (typeof v === 'string' ? v : undefined)

export function shellInput(name: string, inputs: JsonObject): ShellInput | undefined {
  if (!SHELL_TOOLS.has(name)) return undefined
  const workdir = strField(inputs.workdir) ?? strField(inputs.cwd), where = workdir === undefined ? {} : { workdir }
  if (name === 'exec_command') {
    const command = (strField(inputs.cmd) ?? strField(inputs.command))?.trim()
    if (!command) return undefined
    const extra = { ...where, ...(typeof inputs.stdin === 'string' ? { stdin: inputs.stdin } : {}) }, args = inputs.args
    if (Array.isArray(args) && args.every(v => typeof v === 'string')) return { kind: 'argv', command, args: args as string[], ...extra }
    return args !== undefined || /\s|[;&|`$()<>]/.test(command) ? { kind: 'shell', text: command, ...extra } : { kind: 'argv', command, args: [], ...extra }
  }
  const text = name === 'pty_write' ? strField(inputs.chars) : strField(inputs.command) ?? strField(inputs.cmd)
  return text?.trim() ? { kind: 'shell', text, ...where } : undefined
}

export const shellTokens = (text: string): string[] => text.split(/[\s;&|<>()`'"=,${}]+/).filter(Boolean)
export const unescaped = (text: string): string => text.replace(/\\(.)/g, '$1')

/** Everything in a command, or in the script given to it, that could be the name of a file, names with spaces included. */
export function commandWords(shell: ShellInput): readonly string[] {
  const texts = (shell.kind === 'argv' ? [shell.command, ...shell.args] : [shell.text]).concat(shell.stdin ?? []).map(t => t.replace(/\$(?:HOME\b|\{HOME\})/g, () => homedir()))
  const whole = shell.kind === 'argv' ? shell.args : analyzeShellCommand(texts[0]!).segments.flatMap(s => s.args)
  // What stands between any two quotes: which of them open and close depends on what they are nested in.
  const inQuotes = texts.flatMap(t => [...t.split(/(?<!\\)"/), ...t.split("'")]).filter(part => part.length < 1_024 && !part.includes('\n')).flatMap(part => [part.trim(), unescaped(part.trim())])
  const withSpaces = texts.flatMap(t => t.match(/(?:[^\s\\'"]|\\.)+/g) ?? []).filter(t => t.includes('\\ ')).map(unescaped)
  return [...new Set([...whole, ...inQuotes, ...withSpaces, ...texts.flatMap(shellTokens)])].filter(word => word && !word.startsWith('-') && !word.includes('://') && isPathLike(word))
}

export function literalPrefix(pattern: string): string {
  const i = pattern.search(/[*?[{]/)
  if (i < 0) return pattern
  const head = pattern.slice(0, i)
  return !head ? '' : head.endsWith('/') ? head.slice(0, -1) : dirname(head) === '.' ? '' : dirname(head)
}

export function canonicalPath(path: string): string {
  const missing: string[] = []
  let cur = resolve(path)
  for (;;) {
    try { return join(realpathSync.native(cur), ...[...missing].reverse()) }
    catch { const p = dirname(cur); if (p === cur) return resolve(path); missing.push(basename(cur)); cur = p }
  }
}

/** Whether an argument could be one file name, rather than a script or a text given to the command. */
export const isPathLike = (arg: string): boolean => arg.length <= 1024 && !arg.includes('\n')
export const toPosix = (v: string): string => (sep === '/' ? v : v.split(sep).join('/'))
export const fold = (v: string): string => (FOLD_CASE ? v.normalize('NFC').toLowerCase() : v)
export const pathKey = (p: string): string => fold(toPosix(p))
export const insideKey = (root: string, key: string): string | undefined => key === root ? '' : key.startsWith(root.endsWith('/') ? root : `${root}/`) ? key.slice(root.endsWith('/') ? root.length : root.length + 1) : undefined
export const isAncestorOrEqual = (a: string, p: string): boolean => insideKey(a, p) !== undefined
