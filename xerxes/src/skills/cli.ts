// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { readFile } from 'node:fs/promises'

import { errorMessage } from '../core/parse.js'
import { ArxivClient, formatArxivResult } from './arxiv.js'
import { uploadExcalidrawDocument } from './excalidraw.js'
import { runGoogleWorkspaceCli, type GoogleWorkspaceCliDependencies } from './googleWorkspace/cli.js'
import { runGrpoTemplateCli, type GrpoTemplateCliDependencies } from './grpoTraining/cli.js'
import type { SkillFetch } from './http.js'
import { FindNearbyClient, formatNearbyPlaces, type GeographicPoint, type NearbyPlace } from './nearby.js'
import { runOcrDocumentsCli, type OcrDocumentsCliDependencies } from './ocrDocuments/cli.js'
import { runPowerPointCli, type PowerPointCliDependencies } from './powerpoint/cli.js'
import { YoutubeTranscriptClient } from './youtubeTranscript.js'

export const BUNDLED_SKILL_CLI_USAGE = `Usage: xerxes skill <skill> [arguments]

Native bundled skills:
  excalidraw upload <file.excalidraw>
  find-nearby (--near <place> | --lat <latitude> --lon <longitude>) [--type <amenity>] [--radius <meters>] [--limit <count>] [--json]
  youtube-transcript <url-or-id> [--language <codes>] [--timestamps] [--text-only]
  arxiv [query] [--author <name>] [--category <category>] [--id <ids>] [--max <count>] [--sort relevance|date|updated]
  google-workspace [--adapter <module>] <service> <action> [arguments]
  powerpoint <add-slide|clean|pack|merge-runs|simplify-redlines> [arguments]
  ocr-and-documents [--adapter <module>] <pymupdf|marker> [arguments]
  grpo-rl-training --dry-run --dataset <gsm8k.jsonl>

These skill commands use native Bun/TypeScript implementations. Google Workspace
requires an explicit caller-selected adapter for OAuth and credential storage.
OCR/document extraction requires an explicit caller-selected Bun-native converter.
GRPO execution requires explicitly injected accelerator and storage ports.
No Python executable, Python package, or Python skill script is used.`

export interface BundledSkillCliDependencies {
  readonly fetchImplementation?: SkillFetch
  readonly readTextFile?: (path: string) => Promise<string> | string
  readonly writeLine?: (line: string) => Promise<void> | void
  readonly googleWorkspace?: Omit<GoogleWorkspaceCliDependencies, 'writeLine'>
  readonly powerpoint?: Omit<PowerPointCliDependencies, 'writeLine'>
  readonly ocrDocuments?: Omit<OcrDocumentsCliDependencies, 'writeDiagnostic' | 'writeLine'>
  readonly grpoTraining?: Omit<GrpoTemplateCliDependencies, 'writeLine'>
}

type WriteLine = (line: string) => Promise<void> | void
type SkillHandler = (args: readonly string[], deps: BundledSkillCliDependencies, writeLine: WriteLine) => Promise<number>

class SkillCliUsageError extends Error {
  constructor(message: string) { super(message); this.name = 'SkillCliUsageError' }
}

const fetchOpt = (deps: BundledSkillCliDependencies): { readonly fetchImplementation?: SkillFetch } =>
  deps.fetchImplementation === undefined ? {} : { fetchImplementation: deps.fetchImplementation }

const SKILL_HANDLERS: Readonly<Record<string, SkillHandler>> = {
  excalidraw: async (args, deps, writeLine) => {
    const usage = 'Usage: xerxes skill excalidraw upload <file.excalidraw>'
    if (args.some(isHelp)) { await writeLine(usage); return 0 }
    const [action, path, ...extra] = args
    if (action !== 'upload' || path === undefined || extra.length) throw new SkillCliUsageError(usage)
    const contents = await (deps.readTextFile ?? (file => readFile(file, 'utf8')))(path)
    await writeLine(await uploadExcalidrawDocument(contents, fetchOpt(deps)))
    return 0
  },
  'find-nearby': async (args, deps, writeLine) => {
    const p = parseFlags(args, { bools: ['--help', '--json'], values: ['--lat', '--lon', '--near', '--type', '--radius', '--limit'] })
    if (p.has('--help')) {
      await writeLine('Usage: xerxes skill find-nearby (--near <place> | --lat <latitude> --lon <longitude>) [--type <amenity>] [--radius <meters>] [--limit <count>] [--json]')
      return 0
    }
    if (p.pos.length) throw new SkillCliUsageError('find-nearby does not accept positional arguments')
    const near = p.opt('--near'), lat = p.opt('--lat'), lon = p.opt('--lon')
    if (near !== undefined && (lat !== undefined || lon !== undefined)) {
      throw new SkillCliUsageError('find-nearby accepts either --near or --lat with --lon, not both')
    }
    const client = new FindNearbyClient(fetchOpt(deps))
    const origin = near !== undefined ? await client.geocode(near) : coordinatesFromFlags(lat, lon)
    const radius = parseIntFlag(p.opt('--radius') ?? '1500', '--radius', 1)
    const limit = parseIntFlag(p.opt('--limit') ?? '15', '--limit', 0)
    const types = p.all('--type')
    const amenities = types.length ? types : ['restaurant']
    const places = await client.findNearby(origin, { limit, radius, types: amenities })
    await writeLine(
      p.has('--json')
        ? JSON.stringify({ count: places.length, origin, results: places.map(nearbyJsonResult) }, null, 2)
        : formatNearbyPlaces(places, amenities, radius),
    )
    return 0
  },
  'youtube-transcript': async (args, deps, writeLine) => {
    const p = parseFlags(args, { aliases: { '-h': '--help', '-l': '--language', '-t': '--timestamps' }, bools: ['--help', '--timestamps', '--text-only'], values: ['--language'] })
    if (p.has('--help')) {
      await writeLine('Usage: xerxes skill youtube-transcript <url-or-id> [--language en,tr] [--timestamps] [--text-only]')
      return 0
    }
    if (p.pos.length !== 1) throw new SkillCliUsageError('youtube-transcript requires one YouTube URL or video ID')
    const language = p.opt('--language')
    const languages = language === undefined ? undefined : language.split(',').map(v => v.trim()).filter(Boolean)
    const timestamps = p.has('--timestamps')
    const summary = await new YoutubeTranscriptClient(fetchOpt(deps)).summarize(p.pos[0] ?? '', {
      ...(languages === undefined ? {} : { languages }),
      ...(timestamps ? { timestamps: true } : {}),
    })
    if (p.has('--text-only')) {
      await writeLine(timestamps ? (summary.timestampedText ?? '') : summary.fullText)
      return 0
    }
    await writeLine(JSON.stringify({
      duration: summary.duration, full_text: summary.fullText, segment_count: summary.segmentCount,
      ...(summary.timestampedText === undefined ? {} : { timestamped_text: summary.timestampedText }),
      video_id: summary.videoId,
    }, null, 2))
    return 0
  },
  arxiv: async (args, deps, writeLine) => {
    const p = parseFlags(args, { bools: ['--help'], values: ['--author', '--category', '--id', '--max', '--sort'] })
    if (p.has('--help')) {
      await writeLine('Usage: xerxes skill arxiv [query] [--author <name>] [--category <category>] [--id <ids>] [--max <count>] [--sort relevance|date|updated]')
      return 0
    }
    const author = p.opt('--author'), category = p.opt('--category'), ids = p.opt('--id'), max = p.opt('--max'), sort = p.opt('--sort')
    const result = await new ArxivClient(fetchOpt(deps)).search({
      ...(p.pos.length ? { query: p.pos.join(' ') } : {}),
      ...(author === undefined ? {} : { author }),
      ...(category === undefined ? {} : { category }),
      ...(ids === undefined ? {} : { ids }),
      ...(max === undefined ? {} : { maxResults: parseIntFlag(max, '--max', 0) }),
      ...(sort === undefined ? {} : { sort }),
    })
    await writeLine(formatArxivResult(result))
    return 0
  },
  'google-workspace': (args, deps, writeLine) => runGoogleWorkspaceCli(args, { ...(deps.googleWorkspace ?? {}), writeLine }),
  powerpoint: (args, deps, writeLine) => runPowerPointCli(args, { ...(deps.powerpoint ?? {}), writeLine }),
  'ocr-and-documents': (args, deps, writeLine) => runOcrDocumentsCli(args, { ...(deps.ocrDocuments ?? {}), writeLine }),
  'grpo-rl-training': (args, deps, writeLine) => runGrpoTemplateCli(args, {
    ...(deps.grpoTraining ?? {}),
    readTextFile: deps.grpoTraining?.readTextFile ?? (path => readFile(path, 'utf8')),
    writeLine,
  }),
}

/** The names `xerxes skill` answers to. */
export const SKILL_COMMANDS: readonly string[] = Object.keys(SKILL_HANDLERS)

export async function runBundledSkillCli(args: readonly string[], dependencies: BundledSkillCliDependencies = {}): Promise<number> {
  const writeLine: WriteLine = dependencies.writeLine ?? (line => console.log(line))
  const [skill, ...rest] = args
  if (skill === undefined || isHelp(skill)) { await writeLine(BUNDLED_SKILL_CLI_USAGE); return 0 }
  try {
    const handler = SKILL_HANDLERS[skill]
    if (!handler) throw new SkillCliUsageError(`Unknown native bundled skill: ${skill}`)
    return await handler(rest, dependencies, writeLine)
  } catch (error) {
    await writeLine(errorMessage(error))
    return error instanceof SkillCliUsageError ? 2 : 1
  }
}

export const main = (args: readonly string[] = process.argv.slice(2)): Promise<number> => runBundledSkillCli(args)

function parseFlags(
  args: readonly string[],
  spec: { readonly aliases?: Readonly<Record<string, string>>; readonly bools?: readonly string[]; readonly values?: readonly string[] },
) {
  const aliases = spec.aliases ?? {}, bools = new Set(spec.bools ?? []), vals = new Set(spec.values ?? [])
  const flags = new Map<string, string[]>(), pos: string[] = []
  let positionalOnly = false
  for (let i = 0; i < args.length; i += 1) {
    const arg = args[i]
    if (arg === undefined) continue
    if (arg === '--') { positionalOnly = true; continue }
    const name = aliases[arg] ?? arg
    if (!positionalOnly && bools.has(name)) { pushFlag(flags, name, 'true'); continue }
    if (!positionalOnly && vals.has(name)) {
      const value = args[++i]
      if (value === undefined) throw new SkillCliUsageError(`${name} requires a value`)
      pushFlag(flags, name, value)
      continue
    }
    if (!positionalOnly && arg.startsWith('-')) throw new SkillCliUsageError(`Unknown option: ${arg}`)
    pos.push(arg)
  }
  return {
    pos,
    has: (name: string) => flags.has(name),
    all: (name: string): readonly string[] => flags.get(name) ?? [],
    opt: (name: string): string | undefined => {
      const found = flags.get(name) ?? []
      if (found.length > 1) throw new SkillCliUsageError(`${name} may only be provided once`)
      return found[0]
    },
  }
}

const pushFlag = (flags: Map<string, string[]>, name: string, value: string): void => {
  const list = flags.get(name)
  if (list) list.push(value)
  else flags.set(name, [value])
}

function coordinatesFromFlags(lat: string | undefined, lon: string | undefined): GeographicPoint {
  if (lat === undefined || lon === undefined) throw new SkillCliUsageError('find-nearby requires --near or both --lat and --lon')
  const point = { lat: parseFinite(lat, '--lat'), lon: parseFinite(lon, '--lon') }
  if (point.lat < -90 || point.lat > 90) throw new SkillCliUsageError('--lat must be between -90 and 90')
  if (point.lon < -180 || point.lon > 180) throw new SkillCliUsageError('--lon must be between -180 and 180')
  return point
}

const nearbyJsonResult = (place: NearbyPlace): Readonly<Record<string, unknown>> => ({
  ...(place.address === undefined ? {} : { address: place.address }),
  ...(place.cuisine === undefined ? {} : { cuisine: place.cuisine }),
  directions_url: place.directionsUrl, distance_m: place.distanceMeters,
  ...(place.hours === undefined ? {} : { hours: place.hours }),
  lat: place.lat, lon: place.lon, maps_url: place.mapsUrl, name: place.name,
  ...(place.phone === undefined ? {} : { phone: place.phone }),
  type: place.type,
  ...(place.website === undefined ? {} : { website: place.website }),
})

function parseIntFlag(value: string, name: string, min: 0 | 1): number {
  if (!/^[-+]?\d+$/.test(value)) throw new SkillCliUsageError(`${name} must be an integer`)
  const parsed = Number(value)
  if (!Number.isSafeInteger(parsed)) throw new SkillCliUsageError(`${name} must be a safe integer`)
  if (parsed < min) throw new SkillCliUsageError(`${name} must be a ${min === 1 ? 'positive' : 'non-negative'} integer`)
  return parsed
}

function parseFinite(value: string, name: string): number {
  const parsed = Number(value)
  if (!Number.isFinite(parsed)) throw new SkillCliUsageError(`${name} must be a finite number`)
  return parsed
}

const isHelp = (value: string): boolean => value === '--help' || value === '-h' || value === 'help'

if (import.meta.main) process.exitCode = await main()
