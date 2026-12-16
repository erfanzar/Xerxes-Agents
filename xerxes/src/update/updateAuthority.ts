// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { homedir } from 'node:os'
import { basename, dirname, join } from 'node:path'
import { approvedInstallPaths, compareVersions, findStagedCandidate, inspectBundle, updateRevision, type BundleProbe } from './appUpdate.js'
import { failedPath, incomingPath, previousPath, rollbackPath, type SwapJournal } from './swapTransaction.js'
import { parseJournal, updateStagingRoot } from './updateStore.js'

export async function trustedBundle(path: string, probe: BundleProbe) {
  const b = await inspectBundle(path, probe, { anyName: true })
  if (!b.signatureValid || !b.helperSha256 || !(await probe.gatekeeper(path)).accepted || await probe.quarantined(path)) throw new Error(`Invalid signature or trust at ${path}`)
  return b
}

/** Called with a checkpoint-verified transaction, before executing any helper
 * code from disk and again in the detached process at each side effect. */
export async function authorizeLayout(home: string, j: SwapJournal, probe: BundleProbe, userHome = homedir()) {
  const app = j.installedPath, parent = dirname(app), staged = updateStagingRoot(home)
  if (!parseJournal(j) || !approvedInstallPaths(userHome).includes(app) || await probe.realpath(parent) !== parent ||
      await findStagedCandidate(staged, probe) !== j.candidatePath || staged.startsWith(app + '/') || app.startsWith(staged + '/')) throw new Error('Unapproved update location')
  const old = rollbackPath(j), copy = incomingPath(j), failed = failedPath(j), prior = previousPath(j)
  const names = new Set([old, copy, failed, ...(prior ? [prior] : [])].map(p => basename(p)))
  for (const name of await probe.list(parent)) {
    if (/^\.Xerxes Agents\.app\.(rollback|failed|incoming)-/i.test(name) && !names.has(name)) throw new Error('Unrecognized update sibling')
  }
  const present = async (path: string) => await probe.kind(path) !== undefined
  const hasOld = await present(old), hasApp = await present(app), hasCopy = await present(copy), hasFailed = await present(failed)
  if ((j.phase === 'installed_new' && !hasOld) || (j.phase === 'moved_old' && !hasCopy) ||
      (j.phase === 'restoring' && hasOld && !hasApp && !hasCopy && !hasFailed) ||
      (j.phase === 'reopening' && (hasFailed || hasCopy))) throw new Error('Missing or ambiguous recovery evidence')
  const source = hasOld ? old : app
  const installed = await trustedBundle(source, probe), candidate = await trustedBundle(j.candidatePath, probe)
  if (installed.digest !== j.installedDigest || installed.buildId !== j.installedBuildId || installed.helperSha256 !== j.helperSha256 ||
      await probe.node(source) !== j.installedNode || candidate.digest !== j.candidateDigest || candidate.buildId !== j.candidateBuildId ||
      candidate.designated !== installed.designated || candidate.buildId === installed.buildId || compareVersions(candidate.version, installed.version) < 0 ||
      updateRevision({ ...installed, path: app }, candidate, j.installedNode, j.previous) !== j.revision) throw new Error('Confirmed update identities changed')
  if (prior && j.previous && (j.phase !== 'committing' || await present(prior))) {
    const b = await trustedBundle(prior, probe)
    if (b.digest !== j.previous.digest || b.buildId !== j.previous.build || b.designated !== installed.designated || await probe.node(prior) !== j.previous.node) throw new Error('Managed rollback changed')
  }
  // The staged copy has exactly one location throughout the two renames.
  const locations = [hasOld && hasApp ? app : '', hasCopy ? copy : '', hasFailed ? failed : ''].filter(Boolean)
  if (locations.length > 1 || (hasOld && ['prepared', 'waiting_quit', 'staged_new', 'reopening'].includes(j.phase)) ||
      (hasFailed && j.phase !== 'restoring') || (['launched', 'rolling_back', 'committing'].includes(j.phase) && !(hasOld && hasApp)) ||
      (['staged_new', 'moved_old', 'installed_new'].includes(j.phase) && locations.length !== 1)) throw new Error('Ambiguous update layout')
  for (const path of locations) {
    const b = await trustedBundle(path, probe)
    if (!j.incomingNode || await probe.node(path) !== j.incomingNode || b.digest !== candidate.digest || b.designated !== installed.designated) throw new Error('Unconfirmed candidate copy')
  }
  if (!await probe.writable(parent)) throw new Error('Install directory no longer writable')
  return { source, old, copy, app, failed, prior, candidate, installed }
}
