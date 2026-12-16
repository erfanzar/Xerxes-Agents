// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash } from 'node:crypto'
import { basename, dirname, isAbsolute, join, normalize } from 'node:path'

/**
 * Owner-confirmed local macOS update planning. Everything here is read-only:
 * it inspects exactly one installed Xerxes bundle and exactly one staged
 * candidate in approved locations and returns a plan whose `revision` binds
 * both digests. Nothing in this module changes trust, quarantine or files.
 */

export const XERXES_BUNDLE_ID = 'dev.xerxes.agents'
export const XERXES_APP_DIR = 'Xerxes Agents.app'
export const APP_UPDATE_TARGET = 'xerxes-app'
export const UPDATE_HELPER_RELATIVE = 'Contents/Resources/runtime/update-helper.js'
export const RUNTIME_CLI_RELATIVE = 'Contents/Resources/runtime/cli.js'
export const RUNTIME_BUILD_ID_RELATIVE = 'Contents/Resources/runtime/build-id'
const INFO_PLIST_RELATIVE = 'Contents/Info.plist'
const STAGE_ID_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/
const BUILD_ID_RE = /^[a-f0-9]{16,64}$/
const VERSION_RE = /^(\d{1,6})\.(\d{1,6})\.(\d{1,6})(?:[-+][0-9A-Za-z.-]{1,32})?$/
/** Copy plus headroom for the incoming copy and the rollback bundle on the same volume. */
export const UPDATE_SPACE_MARGIN_BYTES = 512 * 1024 * 1024
const MAX_CLI_BYTES = 128 * 1024 * 1024

export type PathKind = 'dir' | 'file' | 'symlink' | 'other'
export interface CodeSignature {
  readonly valid: boolean; readonly detail: string; readonly identifier?: string; readonly cdhash?: string
  readonly designated?: string; readonly authority?: string; readonly teamId?: string
}
export interface GatekeeperVerdict { readonly accepted: boolean; readonly origin?: string; readonly detail: string }

/** Injected read-only host probes; production uses lstat/realpath/codesign/spctl/xattr/statfs. */
export interface BundleProbe {
  node(path: string): Promise<string>
  kind(path: string): Promise<PathKind | undefined>
  realpath(path: string): Promise<string>
  list(dir: string): Promise<readonly string[]>
  readText(path: string, maxBytes: number): Promise<string>
  sha256(path: string, maxBytes: number): Promise<string>
  codesign(app: string): Promise<CodeSignature>
  gatekeeper(app: string): Promise<GatekeeperVerdict>
  quarantined(app: string): Promise<boolean>
  bundleBytes(app: string): Promise<number>
  freeBytes(dir: string): Promise<number>
  writable(dir: string): Promise<boolean>
}

export interface BundleIdentity {
  readonly path: string; readonly identifier: string; readonly version: string; readonly buildId: string
  readonly cdhash: string; readonly designated: string; readonly authority?: string; readonly teamId?: string
  readonly cliSha256: string; readonly helperSha256?: string; readonly signatureValid: boolean; readonly digest: string
}

export type UpdateBlockerCode =
  | 'not_macos' | 'not_packaged' | 'unapproved_location' | 'not_xerxes' | 'unreadable' | 'signature_invalid'
  | 'identity_mismatch' | 'gatekeeper_untrusted' | 'quarantined' | 'same_build' | 'downgrade' | 'helper_missing'
  | 'insufficient_space' | 'not_writable' | 'no_candidate' | 'multiple_candidates'
export interface UpdateBlocker { readonly code: UpdateBlockerCode; readonly message: string }

export interface UpdateTrust {
  readonly signer?: string; readonly sameIdentity: boolean; readonly signatureValid: boolean
  readonly gatekeeper: 'accepted' | 'rejected' | 'unknown'; readonly gatekeeperDetail?: string; readonly installedGatekeeper?: 'accepted' | 'rejected' | 'unknown'
  readonly quarantined: boolean
}

export interface UpdatePlan {
  readonly installedNode?: string; readonly previous?: ManagedRollback
  readonly status: 'ready' | 'blocked'
  readonly installed?: BundleIdentity; readonly candidate?: BundleIdentity
  readonly revision?: string; readonly blockers: readonly UpdateBlocker[]
  readonly trust?: UpdateTrust; readonly impact: readonly string[]; readonly rollback: string
  readonly checkedAt: number
}

export interface UpdateLocations {
  readonly platform: string
  /** The bundle the running Desktop/runtime was launched from, derived from the executable path. */
  readonly runningApp: string | undefined
  /** Exact absolute bundle paths an installed app may live at (e.g. /Applications/Xerxes Agents.app). */
  readonly approvedInstalls: readonly string[]
  /** `<XERXES_HOME>/app-update/staged`; a candidate must be `<root>/<id>/Xerxes Agents.app`. */
  readonly stagingRoot: string
}

export class UpdateCheckError extends Error {
  constructor(readonly code: UpdateBlockerCode, message: string) { super(message); this.name = 'UpdateCheckError' }
}

const sha256 = (text: string): string => createHash('sha256').update(text, 'utf8').digest('hex')
const short = (id: string): string => id.slice(0, 8)

/** Reads one `<key>K</key><string>V</string>` entry from an XML plist. Binary plists fail closed. */
export function plistString(xml: string, key: string): string | undefined {
  if (!xml.trimStart().startsWith('<?xml')) return undefined
  const m = new RegExp(`<key>${key.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}</key>\\s*<string>([^<]{1,256})</string>`).exec(xml)
  return m?.[1]?.trim() || undefined
}

export function compareVersions(a: string, b: string): number {
  const pa = VERSION_RE.exec(a), pb = VERSION_RE.exec(b)
  if (!pa || !pb) throw new UpdateCheckError('unreadable', `Unreadable version ${!pa ? a : b}`)
  for (let i = 1; i <= 3; i++) { const d = Number(pa[i]) - Number(pb[i]); if (d !== 0) return Math.sign(d) }
  return 0
}

/** The app bundle an executable lives in, e.g. `/Applications/Xerxes Agents.app/Contents/Resources/bun`. */
export function bundleOfExecutable(executable: string): string | undefined {
  if (!isAbsolute(executable)) return undefined
  const marker = `/${XERXES_APP_DIR}/Contents/`, i = executable.indexOf(marker)
  return i < 0 ? undefined : executable.slice(0, i + 1 + XERXES_APP_DIR.length)
}

export function approvedInstallPaths(home: string): readonly string[] {
  return [`/Applications/${XERXES_APP_DIR}`, join(home, 'Applications', XERXES_APP_DIR)]
}

function requireCanonical(path: string, label: string): void {
  if (!isAbsolute(path) || normalize(path) !== path || path.endsWith('/') || /[\0\r\n]/.test(path)) {
    throw new UpdateCheckError('unapproved_location', `${label} path is not a canonical absolute path`)
  }
}

/** Inspects one bundle: identity, build, signature, and a digest over the signed code and runtime. */
export async function inspectBundle(path: string, probe: BundleProbe, opts: { readonly anyName?: boolean } = {}): Promise<BundleIdentity> {
  requireCanonical(path, 'Bundle')
  // The swap helper digests its own `.Xerxes Agents.app.incoming-<id>`/rollback copies; planning never does.
  if (opts.anyName !== true && basename(path) !== XERXES_APP_DIR) throw new UpdateCheckError('not_xerxes', `Only ${XERXES_APP_DIR} can be updated`)
  const kind = await probe.kind(path)
  if (kind === 'symlink') throw new UpdateCheckError('unapproved_location', `${path} is a symbolic link`)
  if (kind !== 'dir') throw new UpdateCheckError('not_xerxes', `${path} is not an app bundle`)
  if (await probe.realpath(path) !== path) throw new UpdateCheckError('unapproved_location', `${path} resolves through a symbolic link`)
  for (const rel of [INFO_PLIST_RELATIVE, RUNTIME_CLI_RELATIVE, RUNTIME_BUILD_ID_RELATIVE]) {
    if (await probe.kind(join(path, rel)) !== 'file' || await probe.realpath(join(path, rel)) !== join(path, rel)) throw new UpdateCheckError('not_xerxes', `${basename(rel)} is missing or redirected in ${path}`)
  }
  const plist = await probe.readText(join(path, INFO_PLIST_RELATIVE), 64 * 1024)
  const identifier = plistString(plist, 'CFBundleIdentifier'), version = plistString(plist, 'CFBundleShortVersionString')
  if (identifier !== XERXES_BUNDLE_ID) throw new UpdateCheckError('not_xerxes', `Bundle identifier ${identifier ?? '(none)'} is not ${XERXES_BUNDLE_ID}`)
  if (!version || !VERSION_RE.test(version)) throw new UpdateCheckError('unreadable', 'Bundle version is missing or malformed')
  const buildId = (await probe.readText(join(path, RUNTIME_BUILD_ID_RELATIVE), 256)).trim()
  if (!BUILD_ID_RE.test(buildId)) throw new UpdateCheckError('unreadable', 'Runtime build id is missing or malformed')
  const cliSha256 = await probe.sha256(join(path, RUNTIME_CLI_RELATIVE), MAX_CLI_BYTES)
  const helperKind = await probe.kind(join(path, UPDATE_HELPER_RELATIVE))
  if (helperKind && await probe.realpath(join(path, UPDATE_HELPER_RELATIVE)) !== join(path, UPDATE_HELPER_RELATIVE)) throw new UpdateCheckError('unapproved_location', 'Redirected update helper')
  const helperSha256 = helperKind === 'file' ? await probe.sha256(join(path, UPDATE_HELPER_RELATIVE), 16 * 1024 * 1024) : undefined
  const sig = await probe.codesign(path)
  const cdhash = sig.cdhash ?? '', designated = sig.designated?.trim() ?? ''
  const digest = sha256(JSON.stringify([identifier, version, buildId, cdhash, designated, cliSha256, helperSha256 ?? '']))
  return {
    path, identifier, version, buildId, cdhash, designated, cliSha256, signatureValid: sig.valid && sig.identifier === XERXES_BUNDLE_ID && !!cdhash && !!designated, digest,
    ...(sig.authority ? { authority: sig.authority } : {}), ...(sig.teamId ? { teamId: sig.teamId } : {}), ...(helperSha256 ? { helperSha256 } : {}),
  }
}

/** Finds the single staged candidate. The model never supplies a path. */
export async function findStagedCandidate(stagingRoot: string, probe: BundleProbe): Promise<string> {
  requireCanonical(stagingRoot, 'Staging root')
  const rootKind = await probe.kind(stagingRoot)
  if (rootKind !== 'dir' || await probe.realpath(stagingRoot) !== stagingRoot) throw new UpdateCheckError('no_candidate', 'No staged update was found')
  const found: string[] = []
  for (const id of await probe.list(stagingRoot)) {
    if (!STAGE_ID_RE.test(id)) continue
    const dir = join(stagingRoot, id), app = join(dir, XERXES_APP_DIR)
    const dirKind = await probe.kind(dir), appKind = dirKind === 'dir' ? await probe.kind(app) : undefined
    if (dirKind === 'symlink' || appKind === 'symlink') throw new UpdateCheckError('unapproved_location', `Staged entry ${id} is a symbolic link`)
    if (appKind === 'dir') found.push(app)
  }
  if (found.length === 0) throw new UpdateCheckError('no_candidate', 'No staged update was found')
  if (found.length > 1) throw new UpdateCheckError('multiple_candidates', `${found.length} staged updates were found; keep exactly one`)
  return found[0]!
}

export interface ManagedRollback { readonly id: string; readonly digest: string; readonly node: string; readonly build: string }

export function updateRevision(installed: BundleIdentity, candidate: BundleIdentity, node: string, previous?: ManagedRollback): string {
  return `appupd:${sha256(JSON.stringify([installed.path, installed.digest, installed.buildId, candidate.path, candidate.digest, candidate.buildId, node,
    previous && [previous.id, previous.digest, previous.node, previous.build]])).slice(0, 40)}`
}

const ROLLBACK_TEXT = 'Xerxes keeps the current app as a rollback copy. If the new build does not report healthy in time, the current app is restored once and reopened.'

/** Builds a fail-closed plan. Any probe failure becomes a blocker; `revision` exists only when ready. */
export async function planUpdate(loc: UpdateLocations, probe: BundleProbe, now: () => number = Date.now, previous?: ManagedRollback): Promise<UpdatePlan> {
  const blockers: UpdateBlocker[] = []
  const block = (code: UpdateBlockerCode, message: string) => { if (!blockers.some(b => b.code === code)) blockers.push({ code, message }) }
  const fail = (e: unknown, fallback: UpdateBlockerCode) => e instanceof UpdateCheckError ? block(e.code, e.message) : block(fallback, e instanceof Error ? e.message.slice(0, 300) : String(e))
  const done = (extra: Partial<UpdatePlan> = {}): UpdatePlan => ({ status: 'blocked', blockers, impact: [], rollback: ROLLBACK_TEXT, checkedAt: now(), ...extra })

  if (loc.platform !== 'darwin') { block('not_macos', 'In-app updates are only available on macOS'); return done() }
  const running = loc.runningApp
  if (!running) { block('not_packaged', 'This runtime is not running from an installed Xerxes Agents app'); return done() }
  if (!loc.approvedInstalls.includes(running)) { block('unapproved_location', `The running app is at ${running}, which is not an approved install location`); return done() }

  let installed: BundleIdentity | undefined, candidate: BundleIdentity | undefined
  try { installed = await inspectBundle(running, probe) } catch (e) { fail(e, 'unreadable') }
  try { candidate = await inspectBundle(await findStagedCandidate(loc.stagingRoot, probe), probe) } catch (e) { fail(e, 'no_candidate') }
  if (!installed || !candidate) return done({ ...(installed ? { installed } : {}), ...(candidate ? { candidate } : {}) })
  if (candidate.path.startsWith(installed.path + '/') || installed.path.startsWith(dirname(candidate.path) + '/')) block('unapproved_location', 'The staged update overlaps the installed app')

  if (!installed.signatureValid) block('signature_invalid', 'The installed app signature is not valid, so a safe rollback cannot be verified')
  if (!candidate.signatureValid) block('signature_invalid', 'The staged update is not validly signed as Xerxes Agents')
  const sameIdentity = installed.designated !== '' && installed.designated === candidate.designated
  if (!sameIdentity) block('identity_mismatch', 'The staged update is signed by a different identity than the installed app')

  let gk: GatekeeperVerdict | undefined, installedGk: GatekeeperVerdict | undefined, quarantined = false
  try { gk = await probe.gatekeeper(candidate.path) } catch (e) { fail(e, 'gatekeeper_untrusted') }
  try { installedGk = await probe.gatekeeper(installed.path) } catch { installedGk = undefined }
  try { quarantined = await probe.quarantined(candidate.path) } catch (e) { fail(e, 'quarantined') }
  if (!gk?.accepted) {
    block('gatekeeper_untrusted', `macOS Gatekeeper does not trust the staged update${gk?.origin ? ` (signed by ${gk.origin})` : ''}. Xerxes will not bypass Gatekeeper or change trust settings. Sign it with a trusted Developer ID and notarize it, or install it yourself.`)
  }
  if (quarantined) block('quarantined', 'The staged update is quarantined by macOS. Xerxes will not remove the quarantine mark; open it once from Finder so Gatekeeper can review it.')
  if (!installedGk?.accepted) block('gatekeeper_untrusted', 'Gatekeeper must also accept the installed app for rollback. Xerxes will not bypass Gatekeeper.')
  try { if (await probe.quarantined(installed.path)) block('quarantined', 'The installed app is quarantined') } catch (e) { fail(e, 'quarantined') }

  try {
    const order = compareVersions(candidate.version, installed.version)
    if (order < 0) block('downgrade', `The staged update (${candidate.version}) is older than the installed app (${installed.version})`)
    if (candidate.buildId === installed.buildId) block('same_build', `The staged update is the build already installed (${short(installed.buildId)})`)
  } catch (e) { fail(e, 'unreadable') }
  if (!installed.helperSha256 || !candidate.helperSha256) block('helper_missing', 'Both builds must include the signed update helper')

  const parent = dirname(installed.path)
  let installedNode = ''
  try {
    installedNode = await probe.node(installed.path)
    const managed = (await probe.list(parent)).filter(name => /^\.Xerxes Agents\.app\.(rollback|failed|incoming)-/.test(name))
    if (managed.length !== (previous ? 1 : 0) || (previous && managed[0] !== `.${XERXES_APP_DIR}.rollback-${previous.id}`)) throw new Error('Unrecognized update siblings; review them manually')
    if (previous) {
      const path = join(parent, managed[0]!), old = await inspectBundle(path, probe, { anyName: true })
      if (!old.signatureValid || old.designated !== installed.designated || old.digest !== previous.digest || old.buildId !== previous.build ||
          await probe.node(path) !== previous.node || !(await probe.gatekeeper(path)).accepted || await probe.quarantined(path)) throw new Error('Previous managed rollback changed')
    }
  } catch (e) { fail(e, 'unapproved_location') }
  try { if (!await probe.writable(parent)) block('not_writable', `Xerxes cannot write to ${parent}. It will not ask for administrator rights.`) } catch (e) { fail(e, 'not_writable') }
  try {
    const need = await probe.bundleBytes(candidate.path) + UPDATE_SPACE_MARGIN_BYTES, free = await probe.freeBytes(parent)
    if (!(free >= need)) block('insufficient_space', `Not enough free space: ${Math.ceil(need / 1048576)} MB needed, ${Math.floor(free / 1048576)} MB free`)
  } catch (e) { fail(e, 'insufficient_space') }

  const trust: UpdateTrust = {
    ...(candidate.authority ? { signer: candidate.authority } : {}), sameIdentity, signatureValid: candidate.signatureValid,
    gatekeeper: gk === undefined ? 'unknown' : gk.accepted ? 'accepted' : 'rejected', ...(gk?.detail ? { gatekeeperDetail: gk.detail.slice(0, 200) } : {}),
    installedGatekeeper: installedGk === undefined ? 'unknown' : installedGk.accepted ? 'accepted' : 'rejected', quarantined,
  }
  const impact = [
    `Quits Xerxes Agents and reopens it on ${candidate.version} (build ${short(candidate.buildId)}); now ${installed.version} (build ${short(installed.buildId)})`,
    'The local runtime restarts. Saved chats and drafts reopen; nothing is resent',
    'Waits instead if any task, agent, goal or schedule is still running',
  ]
  const ready = blockers.length === 0
  const rollback = previous ? `After a healthy update, delete the managed rollback of build ${previous.build} (${previous.id}). ${ROLLBACK_TEXT}` : ROLLBACK_TEXT
  return { status: ready ? 'ready' : 'blocked', installed, candidate, blockers, trust, impact, rollback, checkedAt: now(), installedNode,
    ...(previous ? { previous } : {}), ...(ready ? { revision: updateRevision(installed, candidate, installedNode, previous) } : {}) }
}
