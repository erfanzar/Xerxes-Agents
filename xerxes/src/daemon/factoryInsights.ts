// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash, randomUUID } from 'node:crypto'
import { lstatSync, mkdirSync, readFileSync, realpathSync } from 'node:fs'
import { dirname, isAbsolute, join, relative, resolve, sep } from 'node:path'
import type { FactoryBoardRow } from '../client/factoryBoard.js'
import {
  FACTORY_RECIPES, FACTORY_RECIPE_VERSION, factoryRecipeMatches, factorySample, isFactoryDigest, isFactoryInsightRequest, isFactoryPreferences,
  type FactoryInsightResult, type FactoryPreferences, type FactoryProposal, type FactoryRecipe,
} from '../client/factoryInsights.js'
import { isPlainObject } from '../client/wireSchema.js'
import { atomicWriteJsonSync } from '../core/atomicFs.js'
import { withFileLock } from '../session/daemonTranscript.js'
import { resolveProjectDirectory, xerxesHome } from './paths.js'

export type { FactoryPreferences } from '../client/factoryInsights.js'

interface Saved {
  readonly schema: 1
  readonly preferences: FactoryPreferences
  readonly dismissed: Partial<Record<FactoryRecipe, string>>
}
const digest = (...parts: unknown[]): string => createHash('sha256').update(JSON.stringify(parts)).digest('hex')
const stale = () => new Error('Jobs or preferences changed. Refresh insights before trying again.')
const unsafe = () => new Error('Cannot access private project preferences. Check the local Xerxes home and its permissions.')
const check = (eligible: () => boolean): void => { if (!eligible()) throw new Error('Reopen a private Desktop chat.') }

function privateEntry(path: string, kind: 'home' | 'directory' | 'file'): boolean {
  const entry = lstatSync(path, { throwIfNoEntry: false })
  if (!entry) return false
  if (kind === 'file' ? !entry.isFile() || entry.nlink !== 1 || entry.size > 4096 : !entry.isDirectory()) throw unsafe()
  if (process.platform !== 'win32' && (entry.uid !== process.getuid?.() || (entry.mode & (kind === 'home' ? 0o022 : 0o077)))) throw unsafe()
  return true
}

function location(cwd: string, home: string, create: boolean) {
  if (!isAbsolute(cwd) || !isAbsolute(home)) throw unsafe()
  const project = resolveProjectDirectory(cwd), root = resolve(home)
  const exists = privateEntry(root, 'home')
  // Resolve ancestor aliases even for a not-yet-created home (e.g. /tmp on macOS).
  const canonical = exists ? realpathSync(root) : resolve(realpathSync(dirname(root)), relative(dirname(root), root))
  const directory = join(root, 'factory-preferences'), key = digest(project)
  for (const [workspace, host] of [[project, join(canonical, 'factory-preferences')], [resolve(cwd), directory]] as const) {
    const part = relative(workspace, host)
    if (!isAbsolute(part) && part !== '..' && !part.startsWith(`..${sep}`)) throw unsafe()
  }
  if (create && !exists) mkdirSync(root, { mode: 0o700 })
  if (!privateEntry(directory, 'directory') && create) {
    mkdirSync(directory, { mode: 0o700, recursive: true })
    privateEntry(directory, 'directory')
  }
  return { path: join(directory, `${key}.json`), key }
}

function load({ path, key }: ReturnType<typeof location>): Saved {
  if (!privateEntry(path, 'file')) return { schema: 1, preferences: {
    revision: digest(key, 'initial'), concurrency: 2, earlyPreflight: false, fullReview: false,
  }, dismissed: {} }
  let value: unknown
  try { value = JSON.parse(readFileSync(path, 'utf8')) } catch { throw unsafe() }
  if (!isPlainObject(value) || Object.keys(value).length !== 3 || value.schema !== 1 || !isFactoryPreferences(value.preferences) ||
      !isPlainObject(value.dismissed) || !Object.entries(value.dismissed).every(([k, v]) => FACTORY_RECIPES.some(r => r === k) && isFactoryDigest(v))) throw unsafe()
  return { schema: 1, preferences: value.preferences, dismissed: value.dismissed }
}

export async function factoryPreferences(cwd: string, home = xerxesHome()): Promise<FactoryPreferences> {
  return load(location(cwd, home, false)).preferences
}

// A dismissal survives edits to these jobs. An adoption, in contrast, must
// match the exact revisions that the user reviewed, not merely the same IDs.
const pattern = (recipe: FactoryRecipe, matches: readonly FactoryBoardRow[]) =>
  digest(FACTORY_RECIPE_VERSION, recipe, matches.map(row => row.id).sort())

/** Only a bounded set of host facts can select a recipe. No generated title, instruction or output becomes policy. */
function insights(rows: readonly FactoryBoardRow[], { preferences, dismissed }: Saved): FactoryInsightResult {
  const sample = factorySample(rows), proposals: FactoryProposal[] = []
  for (const recipe of FACTORY_RECIPES) {
    if (preferences[recipe]) continue
    const matches = sample.filter(row => factoryRecipeMatches(recipe, row))
    if (matches.length < 2 || dismissed[recipe] === pattern(recipe, matches)) continue
    const id = digest(FACTORY_RECIPE_VERSION, recipe, matches.map(r => [r.id, r.sessionId, r.revision, r.workflowVersion, r.issues]))
    const examples = matches.slice(0, 3).map(({ id, sessionId, revision }) => ({ id, sessionId, revision }))
    proposals.push({ recipe, version: FACTORY_RECIPE_VERSION, id, count: matches.length, examples })
  }
  return { preferences, proposals }
}

export async function factoryInsightAction(cwd: string, rows: readonly FactoryBoardRow[], input: Readonly<Record<string, unknown>>,
  eligible: () => boolean, home = xerxesHome()): Promise<FactoryInsightResult> {
  check(eligible)
  // Transport fields are authenticated by rpcFactory, never used to choose the project or home.
  const { session_id: _session, session_key: _key, proof: _proof, project_dir: _project, ...request } = input
  if (!isFactoryInsightRequest(request)) throw new Error('Invalid project preference request.')
  const target = location(cwd, home, request.action === 'preference')
  if (request.action === 'insights') {
    const result = insights(rows, load(target))
    check(eligible)
    return result
  }
  return withFileLock(`${target.path}.lock`, async () => {
    check(eligible)
    const fresh = location(cwd, home, false)
    if (fresh.path !== target.path) throw stale()
    const saved = load(fresh), { change } = request
    if (!isFactoryInsightRequest(request) || saved.preferences.revision !== request.revision) throw stale()
    const preferences = { ...saved.preferences, revision: digest(target.key, randomUUID()) }
    if (change.kind === 'concurrency') preferences.concurrency = change.value
    else if (change.kind === 'rollback') {
      if (!preferences[change.recipe]) throw stale()
      preferences[change.recipe] = false
    } else {
      const proposal = insights(rows, saved).proposals.find(p => p.recipe === change.recipe && p.id === change.proposalId)
      if (!proposal) throw stale()
      if (change.kind === 'dismiss') {
        const matches = factorySample(rows).filter(row => factoryRecipeMatches(proposal.recipe, row))
        saved.dismissed[proposal.recipe] = pattern(proposal.recipe, matches)
      } else preferences[proposal.recipe] = true
    }
    const next = { ...saved, preferences }
    // No await between the last identity check, the compare-and-swap and atomic publication.
    check(eligible)
    atomicWriteJsonSync(fresh.path, next, { mode: 0o600 })
    return insights(rows, next)
  }, { label: 'project preferences', waitMs: 3000, staleMs: 30000 })
}
