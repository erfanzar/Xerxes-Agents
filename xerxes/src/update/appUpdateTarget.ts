// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { APP_UPDATE_RISK_TARGET, RiskActionRefused, type RiskHandlerContext, type TypedRiskTarget } from '../hub/supervisor/abilities/riskHost.js'
import { planUpdate, type BundleProbe, type UpdateLocations, type UpdatePlan } from './appUpdate.js'
import { TERMINAL_PHASES, type SwapJournal } from './swapTransaction.js'
import type { JournalStore } from './updateStore.js'

/** Host side effects for scheduling an owner-confirmed update. Production wiring lives in the daemon. */
export interface AppUpdatePorts {
  locations(): UpdateLocations
  readonly probe: BundleProbe
  readonly journal: JournalStore
  /** Human-readable blockers for running work; empty when the runtime is idle. */
  busy(): Promise<readonly string[]>
  /** Persist sessions and drafts before anything quits. */
  flush(): Promise<void>
  helperAlive(): Promise<boolean>
  /** Copy the verified helper out of the bundle and start it detached. Must not return before it is running. */
  launchHelper(journal: SwapJournal, helperSha256: string): Promise<void>
  /** Ask the Desktop app to quit gracefully for this transaction. */
  requestQuit(transactionId: string): void
  now(): number
  newId(): string
}

/** Plans older than this are re-checked before their revision is trusted. */
export const PLAN_TTL_MS = 10 * 60 * 1000

export interface UpdatePreviewWire {
  readonly revision: string; readonly from: { readonly version: string; readonly build: string }; readonly to: { readonly version: string; readonly build: string }
  readonly impact: readonly string[]; readonly rollback: string
  readonly trust: { readonly signer?: string; readonly same_identity: boolean; readonly signature_valid: boolean; readonly gatekeeper: string; readonly quarantined: boolean }
}

export function previewOf(plan: UpdatePlan): UpdatePreviewWire | undefined {
  if (plan.status !== 'ready' || !plan.revision || !plan.installed || !plan.candidate || !plan.trust) return undefined
  const t = plan.trust
  return {
    revision: plan.revision, from: { version: plan.installed.version, build: plan.installed.buildId }, to: { version: plan.candidate.version, build: plan.candidate.buildId },
    impact: plan.impact, rollback: plan.rollback,
    trust: { ...(t.signer ? { signer: t.signer } : {}), same_identity: t.sameIdentity, signature_valid: t.signatureValid, gatekeeper: t.gatekeeper, quarantined: t.quarantined },
  }
}

/** The single typed target for `app.update`. It never accepts a path, URL or command from the model. */
export class AppUpdateTarget implements TypedRiskTarget {
  private plan: UpdatePlan | undefined
  constructor(private readonly ports: AppUpdatePorts) {}

  private async fresh(): Promise<UpdatePlan> {
    const last = await this.ports.journal.read()
    if (last && (!TERMINAL_PHASES.has(last.phase) || last.phase === 'failed')) throw new RiskActionRefused('An unfinished or failed update needs review first')
    const previous = last?.phase === 'healthy'
      ? { id: last.id, digest: last.installedDigest, build: last.installedBuildId, node: last.installedNode }
      : last?.previous
    const plan = await planUpdate(this.ports.locations(), this.ports.probe, () => this.ports.now(), previous)
    this.plan = plan
    return plan
  }

  /** Current plan for the Settings/status surface (read-only). */
  async check(): Promise<UpdatePlan> { return this.fresh() }

  async prepare(target: string): Promise<void> {
    if (target !== APP_UPDATE_RISK_TARGET) throw new RiskActionRefused(`app.update only accepts the target ${APP_UPDATE_RISK_TARGET}`)
    const plan = await this.fresh()
    if (plan.status !== 'ready') throw new RiskActionRefused(`Update & Restart is not available: ${plan.blockers.map(b => b.message).join(' ')}`.slice(0, 900))
  }

  revision(target: string): string | undefined {
    const p = this.plan
    if (target !== APP_UPDATE_RISK_TARGET || p?.status !== 'ready' || this.ports.now() - p.checkedAt > PLAN_TTL_MS) return undefined
    return p.revision
  }

  /** Server-authored card detail, only for the exact revision the card is bound to. */
  preview(revision: string): UpdatePreviewWire | undefined {
    const p = this.plan
    return p?.revision === revision && this.ports.now() - p.checkedAt <= PLAN_TTL_MS ? previewOf(p) : undefined
  }

  async execute(ctx: RiskHandlerContext): Promise<Readonly<Record<string, unknown>>> {
    ctx.signal?.throwIfAborted()
    if (ctx.target !== APP_UPDATE_RISK_TARGET) throw new RiskActionRefused('Wrong update target')
    // Revalidate at use: the bundles must still be exactly the ones the owner confirmed.
    const plan = await this.fresh()
    if (plan.status !== 'ready' || plan.revision !== ctx.expectedRevision || !plan.installed || !plan.candidate) {
      throw new RiskActionRefused('The installed app or the staged update changed after you confirmed, so nothing was changed. Ask XERXES again.')
    }
    if (!plan.installed.helperSha256 || !plan.installedNode) throw new RiskActionRefused('The installed app has no update helper; install this update yourself once.')
    const busy = await this.ports.busy()
    if (busy.length > 0) throw new RiskActionRefused(`Later: work is still running (${busy.slice(0, 4).join('; ')}). Nothing was changed. Ask again when it finishes.`)
    const existing = await this.ports.journal.read()
    if ((existing && !TERMINAL_PHASES.has(existing.phase)) || await this.ports.helperAlive()) throw new RiskActionRefused('Another update is already in progress. Nothing new was started.')
    ctx.signal?.throwIfAborted()
    await this.ports.flush()
    const now = this.ports.now()
    const journal: SwapJournal = {
      version: 1, id: this.ports.newId(), revision: plan.revision, installedPath: plan.installed.path, candidatePath: plan.candidate.path,
      installedDigest: plan.installed.digest, candidateDigest: plan.candidate.digest, installedBuildId: plan.installed.buildId, candidateBuildId: plan.candidate.buildId,
      installedNode: plan.installedNode, helperSha256: plan.installed.helperSha256, ...(plan.previous ? { previous: plan.previous } : {}),
      phase: 'prepared', rollbackUsed: false, startedAt: now, updatedAt: now,
    }
    ctx.signal?.throwIfAborted()
    await this.ports.journal.begin(journal)
    try { await this.ports.launchHelper(journal, plan.installed.helperSha256) } catch (e) {
      await this.ports.journal.write({ ...journal, phase: 'aborted', outcome: 'helper_failed', updatedAt: this.ports.now(), error: e instanceof Error ? e.message.slice(0, 300) : 'helper failed' })
      throw new RiskActionRefused('The update helper could not start, so nothing was changed.')
    }
    this.ports.requestQuit(journal.id)
    return {
      operation: 'app.update', scheduled: true, transaction: journal.id,
      from: { version: plan.installed.version, build: plan.installed.buildId }, to: { version: plan.candidate.version, build: plan.candidate.buildId },
      note: 'Xerxes Agents will quit, update and reopen. The result is reported when it is back.',
    }
  }
}
