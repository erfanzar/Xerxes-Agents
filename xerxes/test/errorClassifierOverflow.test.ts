// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { classifyError, ErrorKind, reportedContextLimit } from '../src/runtime/errorClassifier.js'

const GEMINI = 'The input token count (1200000) exceeds the maximum number of tokens allowed (1048576).'
const BEDROCK = 'ValidationException: Input is too long for requested model.'

test('Gemini and Bedrock context-size refusals classify as overflow so compaction can run', () => {
  for (const message of [GEMINI, BEDROCK]) {
    expect(classifyError(new Error(message)).kind).toBe(ErrorKind.CONTEXT_OVERFLOW)
    // A structured HTTP 400 with the same text must also win over plain bad-request.
    const structured = Object.assign(new Error(message), { status: 400 })
    expect(classifyError(structured).kind).toBe(ErrorKind.CONTEXT_OVERFLOW)
  }
})

test('the window Gemini states in its refusal is recorded, and an unrelated bad request is not an overflow', () => {
  expect(reportedContextLimit(GEMINI)).toBe(1_048_576)
  expect(reportedContextLimit(BEDROCK)).toBeUndefined()
  const plain = Object.assign(new Error('max_tokens must be at most 32768'), { status: 400 })
  expect(classifyError(plain).kind).not.toBe(ErrorKind.CONTEXT_OVERFLOW)
})

test('xAI prompt-length refusals and HTTP 413 are overflows; xAI states its window', () => {
  const xai = "This model's maximum prompt length is 131072 but the request contains 140000 tokens."
  expect(classifyError(new Error(xai)).kind).toBe(ErrorKind.CONTEXT_OVERFLOW)
  expect(classifyError(Object.assign(new Error(xai), { status: 400 })).kind).toBe(ErrorKind.CONTEXT_OVERFLOW)
  expect(reportedContextLimit(xai)).toBe(131_072)
  const tooLarge = Object.assign(new Error('request_too_large: Request exceeds the maximum size'), { status: 413 })
  expect(classifyError(tooLarge).kind).toBe(ErrorKind.CONTEXT_OVERFLOW)
  // Neighbouring statuses keep their meaning.
  expect(classifyError(Object.assign(new Error('slow down'), { status: 429 })).kind).toBe(ErrorKind.RATE_LIMIT)
})

test('message-only authentication and permission errors classify as auth, not unknown', () => {
  for (const message of [
    'UNAUTHENTICATED: Request had invalid authentication credentials.',
    'PERMISSION_DENIED: The caller does not have permission',
    'API key not valid. Please pass a valid API key.',
    'Incorrect API key provided: sk-...',
    'permission_error: Your API key does not have permission',
    'authentication_error: invalid x-api-key',
  ]) {
    const classified = classifyError(new Error(message))
    expect(classified.kind).toBe(ErrorKind.AUTH)
    expect(classified.retryable).toBe(false)
  }
  // Prose that merely mentions permissions is not an auth failure.
  expect(classifyError(new Error('Asked the user for permission to continue')).kind).toBe(ErrorKind.UNKNOWN)
})

test('message-only gRPC outage names and server_error are retryable outages, not unknown', () => {
  for (const message of [
    'UNAVAILABLE: The service is currently unavailable.',
    'INTERNAL: An internal error has occurred',
    'server_error: The server had an error while processing your request',
  ]) {
    const classified = classifyError(new Error(message))
    expect(classified.kind).toBe(ErrorKind.PROVIDER_DOWN)
    expect(classified.retryable).toBe(true)
  }
  expect(classifyError(new Error('DEADLINE_EXCEEDED')).kind).toBe(ErrorKind.TIMEOUT)
  // Lower-case prose is not an outage signal.
  expect(classifyError(new Error('This model is unavailable in your region')).kind).toBe(ErrorKind.UNKNOWN)
})

test('retry hints beyond "retry after N" are read: retry in, try again in, RetryInfo, x-ratelimit-reset, minutes', () => {
  const backoff = (message: string) => classifyError(new Error(message)).suggestedBackoffSeconds
  expect(backoff('429 Rate limit reached. Please retry in 23.5s')).toBe(23.5)
  expect(backoff('429 rate limit, try again in 2m30s.')).toBe(150)
  expect(backoff('429 {"error":{"details":[{"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"17s"}]}}')).toBe(17)
  expect(backoff('429 x-ratelimit-reset: 30')).toBe(30)
  expect(backoff('429 x-ratelimit-reset-requests: 6m0s')).toBe(360)
  expect(backoff('rate limit retry-after: 1.5 minutes')).toBe(90)
  // Existing forms keep their meaning.
  expect(backoff('rate limit; Retry-After: 3600')).toBe(3600)
  expect(backoff('retry-after-ms: 250')).toBe(0.25)
  expect(backoff('Retry after 5 seconds: overloaded')).toBe(5)
  expect(backoff('429 Too many requests. Please try again in a moment')).toBeUndefined()
})

test('Cloudflare 520-524 are retryable outages; neighbouring statuses are not', () => {
  for (const status of [520, 522, 524]) {
    const classified = classifyError(Object.assign(new Error('origin error'), { status }))
    expect(classified.kind).toBe(ErrorKind.PROVIDER_DOWN)
    expect(classified.retryable).toBe(true)
  }
  expect(classifyError(new Error('error code: 524')).retryable).toBe(true)
  for (const status of [418, 505]) {
    expect(classifyError(Object.assign(new Error('x'), { status })).retryable).toBe(false)
  }
})

test('message-only Gemini RESOURCE_EXHAUSTED and per-minute quotas retry; per-day quotas stay exhausted', () => {
  for (const message of [
    'RESOURCE_EXHAUSTED: Resource has been exhausted',
    'Quota exceeded for quota metric Generate Content API requests per minute',
  ]) {
    const classified = classifyError(new Error(message))
    expect(classified.kind).toBe(ErrorKind.RATE_LIMIT)
    expect(classified.retryable).toBe(true)
  }
  for (const message of [
    'Quota exceeded for quota metric Generate Content API requests per day',
    'RESOURCE_EXHAUSTED: Quota exceeded for metric generate_content_free_tier_requests, limit: 50 per day',
  ]) {
    const classified = classifyError(new Error(message))
    expect(classified.kind).toBe(ErrorKind.QUOTA_EXCEEDED)
    expect(classified.retryable).toBe(false)
  }
  // Plan exhaustion wording is unaffected.
  expect(classifyError(new Error('You exceeded your current quota, please check your plan')).kind).toBe(ErrorKind.QUOTA_EXCEEDED)
})

test('message-only dropped-connection errors are retryable, not unknown', () => {
  for (const message of [
    'socket hang up',
    'read ECONNRESET',
    'Connection reset by peer',
    'upstream connect error or disconnect/reset before headers. reset reason: connection termination',
    'stream disconnected before completion: error sending request',
    'The socket connection was closed unexpectedly',
    'fetch failed',
    'Network connection lost.',
    'request ended without sending any chunks',
  ]) {
    expect(classifyError(new Error(message)).retryable).toBe(true)
  }
  // A used-up plan mentioned alongside a reset is still quota exhaustion, not retried.
  expect(classifyError(new Error('insufficient_quota after connection reset')).kind).toBe(ErrorKind.QUOTA_EXCEEDED)
  expect(classifyError(new Error('something odd happened')).kind).toBe(ErrorKind.UNKNOWN)
})
