// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { errorMessage } from '../../core/parse.js'
import { createBasicGrpoTrainingRequest, describeBasicGrpoTrainingRequest, runBasicGrpoTraining } from './basicGrpoTraining.js'
import { loadGsm8kTrainingDataset, mapGsm8kExamples, parseGsm8kJsonl } from './dataset.js'
import type { GrpoDatasetExample, GrpoTrainingDependencies, Gsm8kDatasetPort } from './types.js'

export const GRPO_TEMPLATE_CLI_USAGE = `Usage: xerxes skill grpo-rl-training (--dry-run | --run) [options]

Commands:
  --dry-run [--dataset <gsm8k.jsonl>]  Validate data and print a host-execution plan.
  --run --dataset <gsm8k.jsonl>        Run only when explicit host ports are injected programmatically.
  --run --gsm8k [--split <name>]       Use an injected GSM8K dataset port.
  --help                               Print this help.

This Bun template does not install or invoke Python, PyTorch, Transformers, or TRL.
Actual model loading, accelerator allocation, optimization, and artifact storage belong
to explicitly injected Bun/TypeScript host provider and storage ports.`

export interface GrpoTemplateCliDependencies {
  readonly dataset?: Gsm8kDatasetPort
  readonly readTextFile?: (path: string) => string | Promise<string>
  readonly training?: GrpoTrainingDependencies
  readonly writeLine?: (line: string) => void | Promise<void>
}

export async function runGrpoTemplateCli(args: readonly string[], deps: GrpoTemplateCliDependencies = {}): Promise<number> {
  const writeLine = deps.writeLine ?? (line => console.log(line))
  let parsed: ReturnType<typeof parseArgs>
  try { parsed = parseArgs(args) } catch (error) { await writeLine(`${errorMessage(error)}\n\n${GRPO_TEMPLATE_CLI_USAGE}`); return 2 }
  if (parsed.help) { await writeLine(GRPO_TEMPLATE_CLI_USAGE); return 0 }
  try {
    const request = createBasicGrpoTrainingRequest(await loadDataset(parsed, deps))
    if (parsed.dryRun) { await writeLine(JSON.stringify(describeBasicGrpoTrainingRequest(request), null, 2)); return 0 }
    if (deps.training === undefined) {
      await writeLine('Cannot start GRPO training: inject explicit host accelerator and storage ports. Use --dry-run to inspect the request.')
      return 2
    }
    const result = await runBasicGrpoTraining(request, deps.training)
    await writeLine(JSON.stringify({ kind: 'xerxes.grpo-training-result.v1', ...result }, null, 2))
    return 0
  } catch (error) {
    await writeLine(`GRPO template error: ${errorMessage(error)}`)
    return 1
  }
}

export const main = (args: readonly string[] = process.argv.slice(2)): Promise<number> =>
  runGrpoTemplateCli(args, { readTextFile: path => Bun.file(path).text() })

function parseArgs(args: readonly string[]) {
  let datasetPath: string | undefined, dryRun = false, help = false, run = false, split = 'train', useGsm8k = false
  const req = (v: string | undefined, flag: string) => { if (typeof v !== 'string' || !v.trim()) throw new TypeError(`${flag} requires a non-empty value`); return v.trim() }
  for (let i = 0; i < args.length; i += 1) {
    const a = args[i]
    if (a === '--help' || a === '-h') help = true
    else if (a === '--dry-run') dryRun = true
    else if (a === '--run') run = true
    else if (a === '--gsm8k') useGsm8k = true
    else if (a === '--dataset') datasetPath = req(args[++i], '--dataset')
    else if (a === '--split') split = req(args[++i], '--split')
    else throw new TypeError(`unknown argument: ${String(a)}`)
  }
  if (help) return { help, dryRun: false, split, useGsm8k: false }
  if (dryRun === run) throw new TypeError('provide exactly one of --dry-run or --run')
  if (datasetPath !== undefined && useGsm8k) throw new TypeError('choose either --dataset or --gsm8k, not both')
  if (datasetPath === undefined && !useGsm8k) throw new TypeError('provide --dataset <gsm8k.jsonl> or --gsm8k')
  return { ...(datasetPath === undefined ? {} : { datasetPath }), dryRun, help: false, split, useGsm8k }
}

async function loadDataset(args: ReturnType<typeof parseArgs>, deps: GrpoTemplateCliDependencies): Promise<readonly GrpoDatasetExample[]> {
  if (args.datasetPath !== undefined) {
    if (deps.readTextFile === undefined) throw new TypeError('a --dataset path requires an explicit text-file reader')
    return mapGsm8kExamples(parseGsm8kJsonl(await deps.readTextFile(args.datasetPath)))
  }
  if (deps.dataset === undefined) throw new TypeError('--gsm8k requires an explicit caller-owned GSM8K dataset port')
  return loadGsm8kTrainingDataset(deps.dataset, args.split)
}

if (import.meta.main) process.exitCode = await main()
