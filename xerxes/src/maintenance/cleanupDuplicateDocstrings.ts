// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { errorMessage, parseFileArguments, readUtf8Text, writeTextFile, type WriteOptions } from './io.js'
import { analyzePythonSource, applySourceEdits, barePlainStringTokens, lineRemovalRange } from './pythonSource.js'

export interface DuplicateDocstringResult { changed: boolean; removed: number; text: string; valid: boolean }
export interface DuplicateDocstringFileResult extends DuplicateDocstringResult { path: string }

export function cleanupDuplicateDocstrings(source: string): DuplicateDocstringResult {
  const analysis = analyzePythonSource(source)
  if (!analysis.valid) return { changed: false, removed: 0, text: source, valid: false }
  const removals = analysis.contexts
    .filter(c => (c.scope.kind === 'class' || c.scope.kind === 'module') && !c.firstInScope && barePlainStringTokens(c.statement) !== undefined)
    .map(c => lineRemovalRange(source, c.statement.start, c.statement.end))
  const text = applySourceEdits(source, removals)
  return analyzePythonSource(text).valid ? { changed: text !== source, removed: removals.length, text, valid: true } : { changed: false, removed: 0, text: source, valid: false }
}

export async function cleanupDuplicateDocstringFiles(paths: readonly string[], options: WriteOptions = {}): Promise<DuplicateDocstringFileResult[]> {
  const results: DuplicateDocstringFileResult[] = []
  for (const path of paths) {
    const result = cleanupDuplicateDocstrings(await readUtf8Text(path))
    if (result.changed) await writeTextFile(path, result.text, options)
    results.push({ ...result, path })
  }
  return results
}

export async function main(args: readonly string[] = process.argv.slice(2)): Promise<number> {
  try {
    const parsed = parseFileArguments(args, 'Usage: bun cleanupDuplicateDocstrings.ts [--dry-run] [--no-atomic] <file1.py> [file2.py ...]')
    if (!parsed) return 0
    if (!parsed.paths.length) throw new Error('At least one Python source path is required.')
    let total = 0
    for (const r of await cleanupDuplicateDocstringFiles(parsed.paths, parsed)) {
      if (!r.valid) console.log(`  SKIP (lexically invalid Python): ${r.path}`)
      else if (r.changed) { total += 1; console.log(`  ${parsed.dryRun ? 'WOULD CLEAN' : 'CLEANED'}: ${r.path}`) }
    }
    console.log(`\nTotal files ${parsed.dryRun ? 'that would be cleaned' : 'cleaned'}: ${total}`)
    return 0
  } catch (e) { console.error(`cleanup-duplicate-docstrings: ${errorMessage(e)}`); return 1 }
}
if (import.meta.main) process.exitCode = await main()
