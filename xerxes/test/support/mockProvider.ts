// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type {
  CompletionRequest,
  FetchImplementation,
  LlmClient,
  LlmCompletion,
  LlmDelta,
} from '../../src/llms/client.js'
import type { JsonObject, ToolCall } from '../../src/types/toolCalls.js'

/** Create a typed function `ToolCall` fixture. */
export function toolCall(name: string, arguments_: JsonObject = {}, id = crypto.randomUUID()): ToolCall {
  return { id, type: 'function', function: { name, arguments: arguments_ } }
}

export interface ScriptedLlmTurn {
  readonly text?: string
  readonly chunks?: readonly string[]
  readonly thinking?: string
  readonly toolCalls?: readonly ToolCall[]
  readonly usage?: { readonly inputTokens: number; readonly outputTokens: number }
  readonly error?: Error
}

/**
 * Deterministic offline `LlmClient` serving scripted turns via both `complete()` and `stream()`.
 * Optionally records every `CompletionRequest` received.
 */
export function scriptedLlm(
  turns: readonly ScriptedLlmTurn[],
  recorded?: CompletionRequest[],
): LlmClient {
  let cursor = 0
  const nextTurn = (request: CompletionRequest): ScriptedLlmTurn => {
    recorded?.push(request)
    const turn = turns[cursor++] ?? { text: 'Done.' }
    if (turn.error) throw turn.error
    return turn
  }

  return {
    async complete(request: CompletionRequest): Promise<LlmCompletion> {
      const turn = nextTurn(request)
      const content = turn.text ?? (turn.chunks ? turn.chunks.join('') : '')
      return {
        content,
        ...(turn.thinking === undefined ? {} : { thinking: turn.thinking }),
        toolCalls: turn.toolCalls ?? [],
        usage: turn.usage ?? { inputTokens: 12, outputTokens: 8 },
      }
    },
    async *stream(request: CompletionRequest): AsyncGenerator<LlmDelta> {
      const turn = nextTurn(request)
      if (turn.thinking) yield { thinking: turn.thinking }
      if (turn.chunks) {
        for (const chunk of turn.chunks) yield { content: chunk }
      } else if (turn.text) {
        yield { content: turn.text }
      }
      if (turn.toolCalls && turn.toolCalls.length > 0) {
        yield { toolCalls: [...turn.toolCalls] }
      }
      if (turn.usage) yield { usage: turn.usage }
    },
    async close() {},
  }
}

/** Factory adapter returning a shared `scriptedLlm` while tracking selected profile/model pairs. */
export function scriptedLlmFactory(
  turns: readonly ScriptedLlmTurn[],
  seenModels: Array<{ readonly profile: string; readonly model: string }> = [],
  recorded?: CompletionRequest[],
): (model: string, profile: { readonly name: string }) => LlmClient {
  const client = scriptedLlm(turns, recorded)
  return (model, profile) => {
    seenModels.push({ profile: profile.name, model })
    return client
  }
}

/** Fail-closed mock `LlmClient` asserting the native LLM path is never invoked. */
export function unusedLlm(message = 'Native LLM should not be invoked in this test'): LlmClient {
  return {
    async complete(): Promise<LlmCompletion> {
      throw new Error(message)
    },
    async *stream(): AsyncGenerator<LlmDelta> {
      throw new Error(message)
    },
  }
}

/** Build a streaming `text/event-stream` HTTP `Response` from SSE event strings. */
export function sseResponse(
  chunks: readonly string[],
  status = 200,
  headers: Readonly<Record<string, string>> = {},
): Response {
  const encoder = new TextEncoder()
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(encoder.encode(chunk))
      controller.close()
    },
  })
  return new Response(body, {
    status,
    headers: { 'content-type': 'text/event-stream', ...headers },
  })
}

export interface MockFetchRoute {
  readonly match: string | RegExp | ((url: string, init?: RequestInit) => boolean)
  readonly respond: (url: string, init?: RequestInit) => Response | Promise<Response>
}

/** Deterministic offline `FetchImplementation` dispatching requests against ordered route rules. */
export function mockFetchRouter(
  routes: readonly MockFetchRoute[],
  recorded?: Array<{ readonly url: string; readonly init: RequestInit | undefined }>,
): FetchImplementation {
  return async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
    const url = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url
    recorded?.push({ url, init })
    for (const route of routes) {
      const matched =
        typeof route.match === 'string'
          ? url.includes(route.match)
          : route.match instanceof RegExp
            ? route.match.test(url)
            : route.match(url, init)
      if (matched) return route.respond(url, init)
    }
    throw new Error(`Unexpected offline fetch: ${url}`)
  }
}
