// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { readFile } from 'node:fs/promises'

import { errorMessage } from '../../core/parse.js'
import { addSlide, cleanUnusedFiles, mergeDocumentRuns, packOfficeDirectory, simplifyDocumentRedlines } from './index.js'
import { BunOfficePackageDirectory } from './package.js'

export const POWERPOINT_CLI_USAGE = `Usage: xerxes skill powerpoint <command> [arguments]

Commands:
  add-slide <unpacked-dir> <slideN.xml|slideLayoutN.xml>
  clean <unpacked-dir>
  pack <unpacked-dir> <output.docx|output.pptx|output.xlsx> [--original <file>] [--validate true|false]
  merge-runs <unpacked-docx-dir>
  simplify-redlines <unpacked-docx-dir>

All commands use the Bun-native OOXML package editor. The optional --original
baseline receives structural validation; schema/rendering validation and
undocumented auto-repairs are intentionally not performed.`

export interface PowerPointCliDependencies {
  readonly readBytes?: (path: string) => Promise<Uint8Array>
  readonly writeLine?: (line: string) => void | Promise<void>
}

class UsageError extends Error { constructor(m: string) { super(m); this.name = 'PowerPointCliUsageError' } }
const isHelp = (v: string): boolean => v === '--help' || v === '-h' || v === 'help'
const oneArg = (args: readonly string[], usage: string): string => {
  if (args.length !== 1 || args[0] === undefined || isHelp(args[0])) throw new UsageError(usage)
  return args[0]
}

export async function runPowerPointCli(args: readonly string[], deps: PowerPointCliDependencies = {}): Promise<number> {
  const writeLine = deps.writeLine ?? (line => console.log(line))
  const [command, ...rest] = args
  try {
    if (command === undefined || isHelp(command)) { await writeLine(POWERPOINT_CLI_USAGE); return 0 }
    if (command === 'add-slide') {
      if (rest.length !== 2 || rest[0] === undefined || rest[1] === undefined) {
        throw new UsageError('Usage: powerpoint add-slide <unpacked-dir> <slideN.xml|slideLayoutN.xml>')
      }
      const added = await addSlide(new BunOfficePackageDirectory(rest[0]), rest[1])
      await writeLine(`Created ${added.slideFileName} from ${added.source.fileName}`)
      await writeLine(`Add to presentation.xml <p:sldIdLst>: ${added.presentationEntry}`)
    } else if (command === 'clean') {
      const removed = await cleanUnusedFiles(new BunOfficePackageDirectory(oneArg(rest, 'Usage: powerpoint clean <unpacked-dir>')))
      if (!removed.length) await writeLine('No unreferenced files found')
      else { await writeLine(`Removed ${removed.length} unreferenced files:`); for (const p of removed) await writeLine(`  ${p}`) }
    } else if (command === 'pack') {
      const opts = parsePack(rest)
      const originalPackage = opts.originalPath === undefined
        ? undefined
        : await (deps.readBytes ?? (async p => new Uint8Array(await readFile(p))))(opts.originalPath)
      const packed = await packOfficeDirectory(opts.inputDirectory, opts.outputFile, {
        ...(originalPackage === undefined ? {} : { originalPackage }), validate: opts.validate,
      })
      await writeLine(packed.message)
      if (packed.validation?.message) await writeLine(packed.validation.message)
    } else if (command === 'merge-runs') {
      await writeLine((await mergeDocumentRuns(new BunOfficePackageDirectory(oneArg(rest, 'Usage: powerpoint merge-runs <unpacked-docx-dir>')))).message)
    } else if (command === 'simplify-redlines') {
      await writeLine((await simplifyDocumentRedlines(new BunOfficePackageDirectory(oneArg(rest, 'Usage: powerpoint simplify-redlines <unpacked-docx-dir>')))).message)
    } else {
      throw new UsageError(`Unknown PowerPoint command: ${command}`)
    }
    return 0
  } catch (error) {
    const message = errorMessage(error)
    if (error instanceof UsageError) { await writeLine(`${message}\n\n${POWERPOINT_CLI_USAGE}`); return 2 }
    await writeLine(`PowerPoint command failed: ${message}`)
    return 1
  }
}

export const main = (args: readonly string[] = process.argv.slice(2)): Promise<number> => runPowerPointCli(args)

function parsePack(args: readonly string[]) {
  const pos: string[] = []
  let originalPath: string | undefined, validate = true
  const reqVal = (i: number, flag: string): string => {
    const v = args[i]
    if (v === undefined || !v.trim()) throw new UsageError(`${flag} requires a value`)
    return v
  }
  for (let i = 0; i < args.length; i += 1) {
    const a = args[i]
    if (a === undefined) continue
    if (a === '--original') originalPath = reqVal(++i, '--original')
    else if (a === '--validate') {
      const v = reqVal(++i, '--validate')
      if (v !== 'true' && v !== 'false') throw new UsageError('--validate must be true or false')
      validate = v === 'true'
    } else if (isHelp(a)) throw new UsageError('Usage: powerpoint pack <unpacked-dir> <output-file>')
    else if (a.startsWith('-')) throw new UsageError(`Unknown powerpoint pack option: ${a}`)
    else pos.push(a)
  }
  if (pos.length !== 2 || pos[0] === undefined || pos[1] === undefined) {
    throw new UsageError('Usage: powerpoint pack <unpacked-dir> <output.docx|output.pptx|output.xlsx> [--original <file>] [--validate true|false]')
  }
  return { inputDirectory: pos[0], ...(originalPath === undefined ? {} : { originalPath }), outputFile: pos[1], validate }
}
