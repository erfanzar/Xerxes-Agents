// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { memberCanSeeChannel, memberExplicitlySubscribedToChannel } from './channels.js'
import { memberMatchesGroupPrefix } from './roster.js'
import { COORDINATOR_NAME, WILDCARD_CHANNEL, type SwarmBoardMessage, type SwarmMemberRecord, type SwarmWorkerErrorInfo } from './types.js'

const QUOTA_OR_CAPACITY_PATTERN = /\b429\b|quota|rate[\s_-]?limit|too many requests|exhausted|capacity|overloaded|insufficient_quota/iu

export const isQuotaOrCapacityError = (message: string): boolean => QUOTA_OR_CAPACITY_PATTERN.test(message)

export function doesMessageWakeCoordinator(message: SwarmBoardMessage, since: number, mentionsOnly: boolean): boolean {
  if (message.seq <= since || message.agent === COORDINATOR_NAME) return false
  if (!mentionsOnly || message.broadcast || message.mentions.includes(COORDINATOR_NAME)) return true
  return message.channel_mentions.length > 0
}

function messageTargetsMember(member: SwarmMemberRecord, msg: SwarmBoardMessage, allMemberNames: ReadonlySet<string>): boolean {
  if (msg.broadcast || msg.mentions.includes(member.name)) return true
  for (const mention of msg.mentions) if (memberMatchesGroupPrefix(member, mention, allMemberNames)) return true
  for (const ch of msg.channel_mentions) if (memberExplicitlySubscribedToChannel(member.role, member.channels, ch)) return true
  return false
}

export function doesMessageWakeWorker(
  member: SwarmMemberRecord, message: SwarmBoardMessage, since: number, mentionsOnly: boolean, allMemberNames: ReadonlySet<string>,
): boolean {
  if (member.killed || message.seq <= since || message.agent === member.name) return false
  if (!memberCanSeeChannel(member.role, member.channels, message.channel)) return false
  return !mentionsOnly || messageTargetsMember(member, message, allMemberNames)
}

export function doesMessageReviveStoppedWorker(
  member: SwarmMemberRecord, message: SwarmBoardMessage, allMemberNames: ReadonlySet<string>,
): boolean {
  if (member.killed || member.state !== 'stopped' || message.agent === member.name) return false
  if (!memberCanSeeChannel(member.role, member.channels, message.channel)) return false
  return messageTargetsMember(member, message, allMemberNames)
}

export const formatBoardWakeNotice = (head: number, lastReadSeq: number): string =>
  `[board] the latest message is #${head} (you have read up to #${lastReadSeq}).`

export function formatWorkerErrorWakeNotice(err: SwarmWorkerErrorInfo): string {
  return err.quota_exhausted
    ? `[swarm] Worker "${err.member_name}" failed with a quota/capacity error: ${err.message}. Call swarm{action:"models"} to inspect available models and call swarm{action:"model", name:"${err.member_name}", model:"<model>", reason:"quota exhausted"} to switch it in place while preserving its conversation (never kill and add a replacement).`
    : `[swarm] Worker "${err.member_name}" failed and is now waiting: ${err.message}. Inspect the worker with read_board or swarm{action:"status"} and decide whether to retry, switch models via swarm{action:"model"}, or intervene.`
}

export type CoordinatorWaitOutcome =
  | { readonly kind: 'board'; readonly woke: true; readonly message: SwarmBoardMessage }
  | { readonly kind: 'worker_error'; readonly woke: true; readonly worker_error: SwarmWorkerErrorInfo }
  | { readonly kind: 'steered'; readonly woke: false; readonly steered: true }

interface PendingCoordinatorWaiter {
  readonly since: number; readonly mentionsOnly: boolean
  readonly resolve: (result: CoordinatorWaitOutcome) => void; readonly cleanup: () => void
}

export class CoordinatorWaitHub {
  private readonly waiters = new Set<PendingCoordinatorWaiter>()

  get hasActiveWaiters(): boolean { return this.waiters.size > 0 }

  waitForMessage(params: {
    readonly since: number; readonly mentionsOnly: boolean; readonly signal?: AbortSignal; readonly wakeSignal?: AbortSignal
  }): Promise<CoordinatorWaitOutcome> {
    if (params.signal?.aborted) return Promise.reject(new DOMException('swarm_wait cancelled', 'AbortError'))
    if (params.wakeSignal?.aborted) return Promise.resolve({ kind: 'steered', woke: false, steered: true })
    return new Promise((resolve, reject) => {
      const onAbort = (): void => { waiter.cleanup(); reject(new DOMException('swarm_wait cancelled', 'AbortError')) }
      const onSteer = (): void => { waiter.cleanup(); resolve({ kind: 'steered', woke: false, steered: true }) }
      const waiter: PendingCoordinatorWaiter = {
        since: params.since, mentionsOnly: params.mentionsOnly,
        resolve: (outcome) => { waiter.cleanup(); resolve(outcome) },
        cleanup: () => {
          this.waiters.delete(waiter)
          params.signal?.removeEventListener('abort', onAbort)
          params.wakeSignal?.removeEventListener('abort', onSteer)
        },
      }
      params.signal?.addEventListener('abort', onAbort, { once: true })
      params.wakeSignal?.addEventListener('abort', onSteer, { once: true })
      this.waiters.add(waiter)
    })
  }

  notifyMessage(message: SwarmBoardMessage): boolean {
    let consumed = false
    for (const w of [...this.waiters]) {
      if (doesMessageWakeCoordinator(message, w.since, w.mentionsOnly)) {
        consumed = true
        w.resolve({ kind: 'board', woke: true, message })
      }
    }
    return consumed
  }

  notifyWorkerError(err: SwarmWorkerErrorInfo): boolean {
    if (this.waiters.size === 0) return false
    const snapshot: SwarmWorkerErrorInfo = { member_name: err.member_name, message: err.message, quota_exhausted: err.quota_exhausted }
    for (const w of [...this.waiters]) w.resolve({ kind: 'worker_error', woke: true, worker_error: snapshot })
    return true
  }

  dispose(): void { for (const w of [...this.waiters]) w.cleanup() }
}

export const coordinatorDefaultChannels = (): string[] => [WILDCARD_CHANNEL]
