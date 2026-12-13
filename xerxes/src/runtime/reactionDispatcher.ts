// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { errorMessage } from '../core/parse.js'
import type { ReactionClaim, ReactionMailbox, ReactionUsage } from './reactionMailbox.js'
import { ReactionExecutionError } from './reactionUsage.js'

export interface ReactionExecutor {
  admit(owner: string, work: () => Promise<void>): Promise<void>
  run(claim: ReactionClaim, signal: AbortSignal): Promise<ReactionUsage | void>
}

export class ReactionDispatcher {
  private readonly active = new Map<string, { controller: AbortController; promise: Promise<void>; requested: boolean; runId?: string; reaction?: AbortController }>()
  private closed = false
  private readonly unsubscribe: () => void

  constructor(private readonly mailbox: ReactionMailbox, private readonly executor: ReactionExecutor) {
    this.unsubscribe = mailbox.subscribeCancellation((owner, runId) => {
      const e = this.active.get(owner)
      if (!e) return
      if (runId === undefined) e.controller.abort(new Error('Reaction cancelled by user'))
      else if (e.runId === runId) e.reaction?.abort(new Error('Reaction cancelled by user'))
    })
  }

  dispatch(owner: string): Promise<void> {
    if (this.closed) return Promise.reject(new Error('Reaction dispatcher is closed'))
    const prev = this.active.get(owner)
    if (prev) { prev.requested = true; return prev.promise }
    const controller = new AbortController()
    const promise = Promise.resolve().then(async () => {
      try {
        let claimed: boolean, firstFailure: { error: unknown } | undefined
        do {
          claimed = false
          const draining = this.active.get(owner); if (draining) draining.requested = false
          await this.executor.admit(owner, async () => {
            if (controller.signal.aborted || this.closed) return
            const claim = this.mailbox.claim(owner); if (!claim) return
            claimed = true
            const reaction = new AbortController(), signal = AbortSignal.any([controller.signal, reaction.signal]), entry = this.active.get(owner)
            if (entry) { entry.runId = claim.runId; entry.reaction = reaction }
            const timeout = setTimeout(() => reaction.abort(new Error('Reaction deadline exceeded')), Math.max(0, claim.deadline - Date.now()))
            timeout.unref?.()
            try {
              if (!this.mailbox.isAuthorized(claim)) { this.mailbox.settle(claim, 'cancelled'); return }
              let usage: ReactionUsage | void, failure: { error: unknown } | undefined
              try { usage = await this.executor.run(claim, signal) }
              catch (error) { failure = { error }; firstFailure ??= failure; usage = error instanceof ReactionExecutionError ? error.usage : undefined }
              this.mailbox.settle(claim, signal.aborted || !this.mailbox.isAuthorized(claim) ? 'cancelled' : failure ? 'failed' : 'completed', failure ? errorMessage(failure.error) : undefined, usage || undefined)
            } finally { clearTimeout(timeout); if (entry?.reaction === reaction) { delete entry.reaction; delete entry.runId } }
          })
        } while ((claimed || this.active.get(owner)?.requested) && !controller.signal.aborted && !this.closed)
        if (firstFailure) throw firstFailure.error
      } finally { if (this.active.get(owner)?.controller === controller) this.active.delete(owner) }
    })
    this.active.set(owner, { controller, promise, requested: false })
    return promise
  }

  reconcile(owner: string, evidenceCursor: (runId: string) => number): Promise<void> {
    if (this.closed) return Promise.reject(new Error('Reaction dispatcher is closed'))
    for (const runId of this.mailbox.recoverableRuns(owner)) { const c = evidenceCursor(runId); if (c > 0) this.mailbox.offer(owner, runId, c) }
    return this.dispatch(owner)
  }

  cancel(owner: string, runId?: string): void { this.mailbox.cancel(owner, runId) }

  async close(): Promise<void> {
    this.closed = true
    for (const { controller } of this.active.values()) controller.abort(new Error('Reaction dispatcher stopping'))
    await Promise.allSettled([...this.active.values()].map(e => e.promise))
    this.unsubscribe()
  }
}
