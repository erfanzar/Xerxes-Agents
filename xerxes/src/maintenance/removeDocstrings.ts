// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { errorMessage, parseFileArguments, readUtf8Text, writeTextFile, type WriteOptions } from './io.js'
import { analyzePythonSource, applySourceEdits, barePlainStringTokens, normalizeStrippedSource, type PythonStatement, type SourceEdit } from './pythonSource.js'

export interface DocstringRemovalResult { changed: boolean; commentsRemoved: number; docstringsRemoved: number; emptySuitesPreserved: number; text: string; valid: boolean }
export interface DocstringRemovalFileResult extends DocstringRemovalResult { path: string }

const noopRes = (text: string, valid: boolean): DocstringRemovalResult => ({ changed: false, commentsRemoved: 0, docstringsRemoved: 0, emptySuitesPreserved: 0, text, valid })

export function removeDocstringsAndComments(source: string): DocstringRemovalResult {
  const analysis = analyzePythonSource(source)
  if (!analysis.valid) return noopRes(source, false)
  const removable = new Set<PythonStatement>(), preserveWithPass = new Set<PythonStatement>()
  for (const ctx of analysis.contexts) {
    if (!barePlainStringTokens(ctx.statement)) continue
    const k = ctx.scope.kind
    if (k === 'class' || k === 'module' || (ctx.firstInScope && k === 'function')) removable.add(ctx.statement)
  }
  for (const sc of analysis.scopes) {
    if ((sc.kind === 'class' || sc.kind === 'function') && sc.statements.length && sc.statements.every(s => removable.has(s))) preserveWithPass.add(sc.statements[0]!)
  }
  const docEdits: SourceEdit[] = analysis.contexts.filter(c => removable.has(c.statement))
    .map(c => ({ end: c.statement.end, replacement: preserveWithPass.has(c.statement) ? 'pass' : '', start: c.statement.start }))
  const commentEdits = analysis.comments.filter(cm => !docEdits.some(e => cm.start >= e.start && cm.end <= e.end))
    .map(cm => ({ end: cm.end, replacement: '', start: cm.start }))
  const edits = [...docEdits, ...commentEdits]
  if (!edits.length) return noopRes(source, true)
  const stripped = normalizeStrippedSource(applySourceEdits(source, edits), source.endsWith('\n'))
  if (!analyzePythonSource(stripped).valid) return noopRes(source, false)
  return { changed: stripped !== source, commentsRemoved: analysis.comments.length, docstringsRemoved: removable.size, emptySuitesPreserved: preserveWithPass.size, text: stripped, valid: true }
}

export async function removeDocstringsFromFiles(paths: readonly string[], options: WriteOptions = {}): Promise<DocstringRemovalFileResult[]> {
  const results: DocstringRemovalFileResult[] = []
  for (const path of paths) {
    const result = removeDocstringsAndComments(await readUtf8Text(path))
    if (result.changed) await writeTextFile(path, result.text, options)
    results.push({ ...result, path })
  }
  return results
}

export async function main(args: readonly string[] = process.argv.slice(2)): Promise<number> {
  try {
    const parsed = parseFileArguments(args, 'Usage: bun removeDocstrings.ts [--dry-run] [--no-atomic] <file1.py> [file2.py ...]')
    if (!parsed) return 0
    if (!parsed.paths.length) throw new Error('At least one Python source path is required.')
    for (const r of await removeDocstringsFromFiles(parsed.paths, parsed)) {
      console.log(!r.valid ? `SKIP (lexically invalid Python): ${r.path}` : `${r.changed ? (parsed.dryRun ? 'WOULD PROCESS' : 'PROCESSED') : 'NO CHANGES'}: ${r.path}`)
    }
    return 0
  } catch (e) { console.error(`remove-docstrings: ${errorMessage(e)}`); return 1 }
}
if (import.meta.main) process.exitCode = await main()
