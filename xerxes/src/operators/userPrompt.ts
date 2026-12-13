// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { PendingUserPrompt, UserPromptAnswer, UserPromptOption } from './types.js'

export interface UserPromptManagerOptions { readonly idFactory?: () => string; readonly now?: () => Date }
export interface UserPromptRequest { readonly allowFreeform?: boolean; readonly options?: readonly string[]; readonly placeholder?: string; readonly question: string }
interface Deferred<T> { readonly promise: Promise<T>; readonly reject: (reason?: unknown) => void; readonly resolve: (value: T) => void }

export class UserPromptManager {
  private readonly idFactory: () => string
  private readonly now: () => Date
  private pending: PendingUserPrompt | undefined
  private deferred: Deferred<UserPromptAnswer> | undefined

  constructor(options: UserPromptManagerOptions = {}) {
    this.idFactory = options.idFactory ?? (() => `user_prompt_${crypto.randomUUID().replaceAll('-', '').slice(0, 10)}`)
    this.now = options.now ?? (() => new Date())
  }

  getPending(): PendingUserPrompt | undefined {
    return this.pending ? Object.freeze({ ...this.pending, options: Object.freeze(this.pending.options.map(o => Object.freeze({ ...o }))) }) : undefined
  }

  hasPending(): boolean { return this.pending !== undefined }

  async request(request: UserPromptRequest, signal?: AbortSignal): Promise<UserPromptAnswer> {
    if (this.pending !== undefined) throw new Error('Another user question is already pending')
    const question = request.question.trim()
    if (!question) throw new TypeError('Question must not be empty')
    const options = (request.options ?? []).map(o => o.trim()).filter(Boolean).map(v => Object.freeze({ label: v, value: v }))
    const pending: PendingUserPrompt = Object.freeze({
      requestId: this.idFactory(), question, options: Object.freeze(options), allowFreeform: request.allowFreeform ?? true,
      ...(request.placeholder?.trim() ? { placeholder: request.placeholder.trim() } : {}), createdAt: this.now().toISOString(),
    })
    let resolve!: (value: UserPromptAnswer) => void, reject!: (reason?: unknown) => void
    const promise = new Promise<UserPromptAnswer>((res, rej) => { resolve = res; reject = rej })
    this.pending = pending
    this.deferred = { promise, resolve, reject }
    const abort = () => reject(signal?.reason ?? new Error('User prompt was cancelled'))
    if (signal?.aborted) abort()
    else signal?.addEventListener('abort', abort, { once: true })
    try { return await promise } finally {
      signal?.removeEventListener('abort', abort)
      if (this.pending?.requestId === pending.requestId) { this.pending = undefined; this.deferred = undefined }
    }
  }

  answer(rawInput: string): UserPromptAnswer {
    const pending = this.pending
    if (!pending) throw new Error('No pending user question.')
    const cleaned = rawInput.trim()
    if (!cleaned) throw new TypeError('Answer cannot be empty.')
    const selectedOption = selectOption(pending.options, cleaned)
    if (!selectedOption && !pending.allowFreeform) {
      throw new TypeError(pending.options.length
        ? `Choose one of the listed options: ${pending.options.map((o, i) => `${i + 1}:${o.label}`).join(', ')}`
        : 'This question requires choosing one of the provided options.')
    }
    const result: UserPromptAnswer = Object.freeze({
      requestId: pending.requestId, question: pending.question, answer: selectedOption?.value ?? cleaned, rawInput: cleaned,
      ...(selectedOption === undefined ? {} : { selectedOption }), usedFreeform: selectedOption === undefined,
    })
    this.deferred?.resolve(result)
    return result
  }

  cancel(reason = 'User prompt was cancelled'): void { if (this.pending) this.deferred?.reject(new Error(reason)) }
}

function selectOption(options: readonly UserPromptOption[], input: string): UserPromptOption | undefined {
  if (/^\d+$/.test(input)) { const idx = Number(input) - 1; return idx >= 0 && idx < options.length ? options[idx] : undefined }
  const lower = input.toLowerCase()
  return options.find(o => o.label.toLowerCase() === lower || o.value.toLowerCase() === lower)
}
