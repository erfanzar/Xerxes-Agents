// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { relative } from 'node:path'

import { errorMessage } from '../core/parse.js'
import { buildBunDocsSite } from './siteBuilder.js'

const USAGE = [
  'Usage: bun docs/cli.ts [--config <path>] [--source <directory>] [--output <directory>]',
  '                         [--api-source <directory>] [--api-package <name>] [--title <title>] [--dry-run]',
  '',
  'The native builder reads Markdown sources and emits static HTML with a generated TypeScript API reference.',
].join('\n')

const FLAG_MAP = {
  '--config': 'configPath', '--source': 'sourceDirectory', '--output': 'outputDirectory',
  '--api-source': 'apiSourceDirectory', '--api-package': 'apiPackageName', '--title': 'title',
} as const

export async function main(args: readonly string[] = process.argv.slice(2)): Promise<number> {
  try {
    const options = parseArguments(args)
    if (options === undefined) return 0
    const result = await buildBunDocsSite(options)
    console.log(`${result.dryRun ? 'Would update' : 'Updated'} ${result.documents.length} static documentation pages and ${result.typeScriptApiModules} TypeScript API modules.`)
    for (const c of result.changes) if (c.action !== 'unchanged') console.log(`  ${c.action.toUpperCase()}: ${relative(result.outputDirectory, c.path) || c.path}`)
    for (const d of result.diagnostics) console.warn(`  WARNING ${d.source}${d.line === undefined ? '' : `:${d.line}`}: ${d.message}`)
    return 0
  } catch (error) {
    console.error(`bun-docs: ${errorMessage(error)}`)
    return 1
  }
}

if (import.meta.main) process.exitCode = await main()

function parseArguments(args: readonly string[]): Parameters<typeof buildBunDocsSite>[0] | undefined {
  const options: Record<string, string | boolean> = {}
  for (let i = 0; i < args.length; i += 1) {
    const arg = args[i]!
    if (arg === '--help' || arg === '-h') { console.log(USAGE); return undefined }
    if (arg === '--dry-run') { options.dryRun = true; continue }
    const val = args[i + 1]
    if (val === undefined || val.startsWith('--')) throw new Error(`Missing value for ${arg}`)
    const key = FLAG_MAP[arg as keyof typeof FLAG_MAP]
    if (!key) throw new Error(`Unknown argument: ${arg}`)
    options[key] = val; i += 1
  }
  return options as Parameters<typeof buildBunDocsSite>[0]
}
