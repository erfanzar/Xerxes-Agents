// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { ProviderError } from '../src/core/errors.js'
import {
  OpenAiCompatibleClient,
  ResponsesApiClient,
  clearResponsesApiFallback,
  createLlmClient,
  type CompletionRequest,
  type LlmDelta,
} from '../src/llms/client.js'
import { profileSessionOptions } from '../src/auth/profileSessionOptions.js'
import { classifyError } from '../src/runtime/errorClassifier.js'

test('Responses API client maps request tools and streamed events into neutral deltas', async () => {
  let endpoint = ''
  let payload: Record<string, unknown> | undefined
  const client = new ResponsesApiClient({
    providerName: 'openai',
    apiKey: 'test-key',
    baseUrl: 'https://example.invalid/v1',
    fetchImplementation: async (input, init) => {
      endpoint = String(input)
      payload = JSON.parse(String(init?.body)) as Record<string, unknown>
      return sseResponse([
        { type: 'response.output_text.delta', delta: 'Inspecting.' },
        {
          type: 'response.output_item.added',
          item: { type: 'function_call', id: 'call_1', name: 'ReadFile' },
        },
        { type: 'response.function_call_arguments.delta', item_id: 'call_1', delta: '{"path":"README.md"}' },
        { type: 'response.output_item.done', item: { type: 'function_call', id: 'call_1', name: 'ReadFile' } },
        {
          type: 'response.completed',
          response: { status: 'completed', usage: { input_tokens: 8, output_tokens: 3 } },
        },
      ])
    },
  })
  const request: CompletionRequest = {
    model: 'gpt-4o',
    messages: [{ role: 'user', content: 'Inspect the project.' }],
    toolChoice: 'any',
    tools: [{
      type: 'function',
      function: {
        name: 'ReadFile',
        description: 'Read a path.',
        parameters: { type: 'object', properties: {} },
      },
    }],
  }
  const events: LlmDelta[] = []
  for await (const event of client.stream(request)) events.push(event)

  expect(endpoint).toBe('https://example.invalid/v1/responses')
  expect(payload).toMatchObject({
    model: 'gpt-4o',
    stream: true,
    tool_choice: 'required',
    tools: [{
      type: 'function',
      name: 'ReadFile',
      parameters: { type: 'object', properties: {} },
    }],
  })
  expect(events).toEqual([
    { content: 'Inspecting.' },
    {
      finishReason: 'tool_calls',
      usage: { inputTokens: 8, outputTokens: 3 },
      toolCalls: [{
        id: 'call_1',
        type: 'function',
        function: { name: 'ReadFile', arguments: { path: 'README.md' } },
      }],
    },
  ])
})

test('Responses function tools preserve optional arguments instead of silently enabling strict required fields', async () => {
  let payload: Record<string, unknown> | undefined
  const parameters = { type: 'object', additionalProperties: false, properties: {
    workspace_id: { type: 'string' }, at: { type: 'string' }, after_seconds: { type: 'integer' }, reason: { type: 'string' },
  }, required: ['workspace_id', 'reason'] }
  const client = new ResponsesApiClient({ providerName: 'openai', apiKey: 'test-key', baseUrl: 'https://example.invalid/v1',
    fetchImplementation: async (_input, init) => {
      payload = JSON.parse(String(init?.body)) as Record<string, unknown>
      return sseResponse([{ type: 'response.completed', response: { status: 'completed', usage: { input_tokens: 1, output_tokens: 1 } } }])
    } })
  for await (const _delta of client.stream({ model: 'gpt-4o', messages: [{ role: 'user', content: 'Schedule after one second.' }], tools: [
    { type: 'function', function: { name: 'schedule_wakeup', description: 'Exactly one deadline.', parameters } },
  ] })) { /* Consume the native outbound request. */ }
  expect(payload).toMatchObject({ tools: [{ name: 'schedule_wakeup', strict: false, parameters }] })
  expect(parameters.required).toEqual(['workspace_id', 'reason'])
})

test('Responses API replays encrypted reasoning items with store disabled', async () => {
  let payload: Record<string, unknown> | undefined
  const reasoningItem = {
    type: 'reasoning',
    id: 'rs_1',
    encrypted_content: 'opaque-provider-state',
    summary: [{ type: 'summary_text', text: 'Inspect source.' }],
  }
  const client = new ResponsesApiClient({
    providerName: 'openai',
    apiKey: 'test-key',
    baseUrl: 'https://example.invalid/v1',
    fetchImplementation: async (_input, init) => {
      payload = JSON.parse(String(init?.body)) as Record<string, unknown>
      return Response.json({ status: 'completed', output: [{ type: 'message', content: [{ type: 'output_text', text: 'done' }] }] })
    },
  })

  await client.complete({
    model: 'gpt-5',
    messages: [
      { role: 'system', content: 'Use tools carefully.' },
      { role: 'assistant', content: '', thinking: 'Inspect source.', thinking_signature: JSON.stringify(reasoningItem) },
      { role: 'user', content: 'Continue.' },
    ],
    maxTokens: 1,
    thinking: { effort: 'high' },
  })

  expect(payload).toMatchObject({
    store: true,
    instructions: 'Use tools carefully.',
    input: [reasoningItem, { role: 'user', content: 'Continue.' }],
    include: ['reasoning.encrypted_content'],
    max_output_tokens: 16,
    reasoning: { effort: 'high' },
  })
})

test('createLlmClient selects the Responses API through explicit configuration', () => {
  const forced = createLlmClient('openai/gpt-4o', { responses_api: true }, {
    apiKey: 'test-key',
    baseUrl: 'https://example.invalid/v1',
  })
  expect(forced).toBeInstanceOf(ResponsesApiClient)
})

test('Responses API client supports a native non-streaming completion response', async () => {
  let payload: Record<string, unknown> | undefined
  const client = new ResponsesApiClient({
    providerName: 'openai',
    apiKey: 'test-key',
    baseUrl: 'https://example.invalid/v1',
    fetchImplementation: async (_input, init) => {
      payload = JSON.parse(String(init?.body)) as Record<string, unknown>
      return Response.json({
        status: 'completed',
        output: [
          { type: 'reasoning', summary: [{ text: 'Inspect source.' }] },
          { type: 'message', content: [{ type: 'output_text', text: 'I will read it.' }] },
          { type: 'function_call', call_id: 'call-1', name: 'ReadFile', arguments: '{"path":"README.md"}' },
        ],
        usage: {
          input_tokens: 14,
          output_tokens: 6,
          input_tokens_details: { cached_tokens: 3 },
        },
      })
    },
  })

  // This is a response-shape fixture, not a catalog-capacity test. Keep its
  // model unreported so another file's gpt-4o discovery cannot change the cap.
  const completion = await client.complete({
    model: 'response-shape-fixture',
    messages: [{ role: 'user', content: 'Read the README.' }],
  })

  expect(payload).toEqual({
    model: 'response-shape-fixture',
    input: [{ role: 'user', content: 'Read the README.' }],
    stream: false,
    store: true,
    max_output_tokens: 32_768,
  })
  expect(completion).toEqual({
    content: 'I will read it.',
    thinking: 'Inspect source.',
    thinkingSignature: JSON.stringify({ type: 'reasoning', summary: [{ text: 'Inspect source.' }] }),
    finishReason: 'tool_calls',
    usage: { inputTokens: 11, outputTokens: 6, cacheReadTokens: 3 },
    toolCalls: [{ id: 'call-1', type: 'function', function: { name: 'ReadFile', arguments: { path: 'README.md' } } }],
  })
})

test('Responses API client normalizes non-streaming max-output truncation to length', async () => {
  const client = new ResponsesApiClient({
    providerName: 'openai',
    apiKey: 'test-key',
    baseUrl: 'https://example.invalid/v1',
    fetchImplementation: async () => Response.json({
      status: 'incomplete',
      incomplete_details: { reason: 'max_output_tokens' },
      output: [{ type: 'message', content: [{ type: 'output_text', text: 'cut off' }] }],
      usage: { input_tokens: 5, output_tokens: 9 },
    }),
  })

  await expect(client.complete({
    model: 'gpt-4o',
    messages: [{ role: 'user', content: 'hi' }],
  })).resolves.toEqual({
    content: 'cut off',
    finishReason: 'length',
    usage: { inputTokens: 5, outputTokens: 9 },
    toolCalls: [],
  })
})

test('Responses API client preserves other non-streaming incomplete reasons', async () => {
  const client = new ResponsesApiClient({
    providerName: 'openai',
    apiKey: 'test-key',
    baseUrl: 'https://example.invalid/v1',
    fetchImplementation: async () => Response.json({
      status: 'incomplete',
      incomplete_details: { reason: 'content_filter' },
      output: [],
    }),
  })

  const completion = await client.complete({
    model: 'gpt-4o',
    messages: [{ role: 'user', content: 'hi' }],
  })
  expect(completion.finishReason).toBe('content_filter')
})

test('Responses API client rejects HTTP-200 failed and error completion responses', async () => {
  for (const status of ['failed', 'error']) {
    const client = new ResponsesApiClient({
      providerName: 'openai',
      apiKey: 'test-key',
      baseUrl: 'https://example.invalid/v1',
      fetchImplementation: async () => Response.json({
        status,
        error: { code: 'server_error', message: 'Model exploded' },
        output: [],
      }),
    })

    await expect(client.complete({
      model: 'gpt-4o',
      messages: [{ role: 'user', content: 'hi' }],
    })).rejects.toThrow('stream returned API error (server_error): Model exploded')
  }
})

test('Responses API propagates Retry-After metadata for completion and stream failures', async () => {
  for (const operation of ['complete', 'stream'] as const) {
    const client = new ResponsesApiClient({
      providerName: 'openai',
      apiKey: 'test-key',
      baseUrl: 'https://example.invalid/v1',
      fetchImplementation: async () => new Response('busy', {
        status: 429,
        headers: { 'Retry-After': '4' },
      }),
    })
    const request: CompletionRequest = {
      model: 'gpt-4o',
      messages: [{ role: 'user', content: 'hi' }],
    }
    const failure = await (operation === 'complete'
      ? client.complete(request)
      : collect(client.stream(request))).then(
      () => { throw new Error('expected request to fail') },
      error => error as ProviderError,
    )

    expect(failure).toBeInstanceOf(ProviderError)
    expect(failure.details).toMatchObject({ status: 429, retryAfterSeconds: 4 })
    expect(classifyError(failure).suggestedBackoffSeconds).toBe(4)
  }
})

test('Responses API client translates tool history into native input items', async () => {
  let payload: Record<string, unknown> | undefined
  const client = new ResponsesApiClient({
    providerName: 'openai',
    apiKey: 'test-key',
    baseUrl: 'https://example.invalid/v1',
    fetchImplementation: async (_input, init) => {
      payload = JSON.parse(String(init?.body)) as Record<string, unknown>
      return sseResponse([
        { type: 'response.completed', response: { status: 'completed' } },
      ])
    },
  })
  const events: LlmDelta[] = []
  for await (const event of client.stream({
    model: 'gpt-4o',
    messages: [
      { role: 'system', content: 'Be concise.' },
      {
        role: 'user',
        content: [
          { type: 'text', text: 'Inspect this ' },
          { type: 'image_url', image_url: { url: 'https://example.invalid/a.png', detail: 'high' } },
        ],
      },
      {
        role: 'assistant',
        content: 'Reading it.',
        tool_calls: [{
          id: 'call-1',
          type: 'function',
          function: { name: 'ReadFile', arguments: { path: 'README.md' } },
        }],
      },
      { role: 'tool', tool_call_id: 'call-1', content: '# Xerxes' },
    ],
  })) events.push(event)

  expect(payload?.instructions).toBe('Be concise.')
  expect(payload?.input).toEqual([
    {
      role: 'user',
      content: [
        { type: 'input_text', text: 'Inspect this ' },
        { type: 'input_image', image_url: 'https://example.invalid/a.png', detail: 'high' },
      ],
    },
    { role: 'assistant', content: 'Reading it.' },
    { type: 'function_call', call_id: 'call-1', name: 'ReadFile', arguments: '{"path":"README.md"}' },
    { type: 'function_call_output', call_id: 'call-1', output: '# Xerxes' },
  ])
})

test('Responses API client surfaces mid-stream provider failures as errors', async () => {
  const client = new ResponsesApiClient({
    providerName: 'openai',
    apiKey: 'test-key',
    baseUrl: 'https://example.invalid/v1',
    fetchImplementation: async () => sseResponse([
      { type: 'response.output_text.delta', delta: 'partial' },
      {
        type: 'response.failed',
        response: { status: 'failed', error: { code: 'server_error', message: 'Model exploded' } },
      },
    ]),
  })

  await expect(collect(client.stream({
    model: 'gpt-4o',
    messages: [{ role: 'user', content: 'hi' }],
  }))).rejects.toThrow('stream returned API error (server_error): Model exploded')
})

test('Responses API client rejects EOF without a terminal response event and never emits pending calls', async () => {
  const encoder = new TextEncoder()
  const client = new ResponsesApiClient({
    providerName: 'openai',
    apiKey: 'test-key',
    baseUrl: 'https://example.invalid/v1',
    fetchImplementation: async () => new Response(new ReadableStream({
      start(controller) {
        controller.enqueue(encoder.encode('data: {"type":"response.output_item.added","item":{"type":"function_call","id":"call-1","name":"ReadFile"}}\n\n'))
        controller.enqueue(encoder.encode('data: {"type":"response.function_call_arguments.delta","item_id":"call-1","delta":"{\\"path\\":\\"README.md\\"}"}\n\n'))
        controller.close()
      },
    })),
  })

  await expect(collect(client.stream({
    model: 'gpt-4o',
    messages: [{ role: 'user', content: 'hi' }],
  }))).rejects.toThrow('Responses API stream ended before a terminal response event')
})

test('Responses API client sends service_tier and reports the served tier on usage', async () => {
  let payload: Record<string, unknown> | undefined
  const client = new ResponsesApiClient({
    providerName: 'openai',
    apiKey: 'test-key',
    baseUrl: 'https://example.invalid/v1',
    fetchImplementation: async (_input, init) => {
      payload = JSON.parse(String(init?.body)) as Record<string, unknown>
      return sseResponse([
        { type: 'response.output_text.delta', delta: 'ok' },
        {
          type: 'response.completed',
          response: {
            status: 'completed',
            service_tier: 'flex',
            usage: { input_tokens: 4, output_tokens: 2 },
          },
        },
      ])
    },
  })

  const events = await collect(client.stream({
    model: 'gpt-4o',
    messages: [{ role: 'user', content: 'hi' }],
    serviceTier: 'flex',
  }))

  expect(payload?.service_tier).toBe('flex')
  expect(events.at(-1)?.usage).toMatchObject({ inputTokens: 4, outputTokens: 2, serviceTier: 'flex' })
})

async function collect(stream: AsyncIterable<LlmDelta>): Promise<LlmDelta[]> {
  const events: LlmDelta[] = []
  for await (const event of stream) {
    events.push(event)
  }
  return events
}

function sseResponse(events: readonly Record<string, unknown>[]): Response {
  const encoder = new TextEncoder()
  return new Response(new ReadableStream({
    start(controller) {
      for (const event of events) {
        controller.enqueue(encoder.encode('data: ' + JSON.stringify(event) + '\n\n'))
      }
      controller.enqueue(encoder.encode('data: [DONE]\n\n'))
      controller.close()
    },
  }), { headers: { 'Content-Type': 'text/event-stream' } })
}

test('Responses tool aliases are valid, distinct, and restored for execution and replay', async () => {
  const names = ['mcp.tools/search', 'mcp_tools_search', 'tool with spaces', '工具']
  const request: CompletionRequest = { model: 'gpt-4o', tools: names.map(name => ({ type: 'function', function: { name, description: 'tool', parameters: { type: 'object', properties: {} } } })), messages: [{ role: 'assistant', content: '', tool_calls: [{ id: 'previous', type: 'function', function: { name: names[0]!, arguments: {} } }] }, { role: 'tool', tool_call_id: 'previous', content: 'done' }] }
  const before = JSON.stringify(request)
  const client = new ResponsesApiClient({ providerName: 'openai', apiKey: 'test', baseUrl: 'https://example.invalid/v1', fetchImplementation: async (_url, init) => {
    const payload = JSON.parse(String(init?.body))
    const wireNames = payload.tools.map((tool: { name: string }) => tool.name)
    expect(new Set(wireNames).size).toBe(names.length)
    for (const name of wireNames) expect(name).toMatch(/^[a-zA-Z0-9_-]{1,64}$/)
    expect(wireNames[1]).toBe('mcp_tools_search')
    expect(payload.input[0].name).toBe(wireNames[0])
    return sseResponse([{ type: 'response.output_item.added', item: { type: 'function_call', id: 'call-new', name: wireNames[0] } }, { type: 'response.function_call_arguments.delta', item_id: 'call-new', delta: '{}' }, { type: 'response.output_item.done', item: { type: 'function_call', id: 'call-new', name: wireNames[0] } }, { type: 'response.completed', response: { status: 'completed' } }])
  } })
  const deltas: LlmDelta[] = []
  for await (const delta of client.stream(request)) deltas.push(delta)
  expect(deltas.flatMap(delta => delta.toolCalls ?? []).at(-1)?.function.name).toBe(names[0])
  expect(JSON.stringify(request)).toBe(before)
})

test('per-profile responses_api overrides global defaults and avoids double-appending endpoint suffixes', async () => {
  const fromProfile = createLlmClient('custom-model', { provider: 'openai', base_url: 'https://example.invalid/v1' }, profileSessionOptions({ responses_api: true }))
  expect(fromProfile).toBeInstanceOf(ResponsesApiClient)

  const disabledOnProfile = createLlmClient(
    'custom-model',
    { provider: 'openai', base_url: 'https://example.invalid/v1', responses_api: true },
    profileSessionOptions({ responses_api: false }),
  )
  expect(disabledOnProfile).toBeInstanceOf(OpenAiCompatibleClient)

  let responsesUrl = ''
  const responsesClient = new ResponsesApiClient({
    providerName: 'custom',
    apiKey: 'test',
    baseUrl: 'https://example.invalid/v1/responses/',
    fetchImplementation: async (input) => {
      responsesUrl = String(input)
      return sseResponse([{ type: 'response.completed', response: { status: 'completed' } }])
    },
  })
  await collect(responsesClient.stream({ model: 'm', messages: [{ role: 'user', content: 'hi' }] }))
  expect(responsesUrl).toBe('https://example.invalid/v1/responses')

  let chatUrl = ''
  const chatClient = new OpenAiCompatibleClient({
    providerName: 'custom',
    apiKey: 'test',
    baseUrl: 'https://example.invalid/v1/chat/completions/',
    fetchImplementation: async (input) => {
      chatUrl = String(input)
      return new Response('data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n', {
        headers: { 'Content-Type': 'text/event-stream' },
      })
    },
  })
  await collect(chatClient.stream({ model: 'm', messages: [{ role: 'user', content: 'hi' }] }))
  expect(chatUrl).toBe('https://example.invalid/v1/chat/completions')
})

test('ResponsesApiClient falls back to /chat/completions when a custom endpoint returns 404 page not found on /responses (stream and complete) and caches the fallback', async () => {
  clearResponsesApiFallback()
  const urls: string[] = []
  const client = new ResponsesApiClient({
    providerName: 'custom',
    apiKey: 'test-key',
    baseUrl: 'https://custom-proxy.invalid/v1',
    fetchImplementation: async (input) => {
      const url = String(input)
      urls.push(url)
      if (url.endsWith('/responses')) {
        return new Response('404 page not found', { status: 404 })
      }
      if (url.endsWith('/chat/completions')) {
        return new Response(
          'data: {"choices":[{"delta":{"content":"Fallback works."},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n',
          { headers: { 'Content-Type': 'text/event-stream' } },
        )
      }
      return new Response('unexpected', { status: 500 })
    },
  })

  try {
    const first = await collect(client.stream({
      model: 'custom-model',
      messages: [{ role: 'user', content: 'what are the changes?' }],
    }))
    expect(first.map(d => d.content ?? '').join('')).toBe('Fallback works.')
    expect(urls).toEqual([
      'https://custom-proxy.invalid/v1/responses',
      'https://custom-proxy.invalid/v1/chat/completions',
    ])

    // Sticky fallback: second call goes straight to /chat/completions without another 404.
    const second = await collect(client.stream({
      model: 'custom-model',
      messages: [{ role: 'user', content: 'second question' }],
    }))
    expect(second.map(d => d.content ?? '').join('')).toBe('Fallback works.')
    expect(urls).toEqual([
      'https://custom-proxy.invalid/v1/responses',
      'https://custom-proxy.invalid/v1/chat/completions',
      'https://custom-proxy.invalid/v1/chat/completions',
    ])

    // Non-streaming complete() also falls back cleanly on a fresh endpoint.
    clearResponsesApiFallback()
    const completeUrls: string[] = []
    const completeClient = new ResponsesApiClient({
      providerName: 'custom',
      apiKey: 'test-key',
      baseUrl: 'https://custom-complete.invalid/v1',
      fetchImplementation: async (input) => {
        const url = String(input)
        completeUrls.push(url)
        if (url.endsWith('/responses')) {
          return new Response('Method Not Allowed', { status: 405 })
        }
        return Response.json({
          choices: [{ message: { role: 'assistant', content: 'Complete fallback.' }, finish_reason: 'stop' }],
        })
      },
    })
    const completed = await completeClient.complete({
      model: 'custom-model',
      messages: [{ role: 'user', content: 'hi' }],
    })
    expect(completed.content).toBe('Complete fallback.')
    expect(completeUrls).toEqual([
      'https://custom-complete.invalid/v1/responses',
      'https://custom-complete.invalid/v1/chat/completions',
    ])
  } finally {
    clearResponsesApiFallback()
  }
})

test('ResponsesApiClient does NOT fall back to /chat/completions on genuine model_not_found 404 errors', async () => {
  clearResponsesApiFallback()
  const urls: string[] = []
  const client = new ResponsesApiClient({
    providerName: 'custom',
    apiKey: 'test-key',
    baseUrl: 'https://model-check.invalid/v1',
    fetchImplementation: async (input) => {
      urls.push(String(input))
      return Response.json(
        { error: { code: 'model_not_found', message: 'The model `missing-model` does not exist' } },
        { status: 404 },
      )
    },
  })

  try {
    await expect(
      collect(client.stream({ model: 'missing-model', messages: [{ role: 'user', content: 'hi' }] })),
    ).rejects.toThrow('Responses API stream request failed (404)')
    expect(urls).toEqual(['https://model-check.invalid/v1/responses'])
  } finally {
    clearResponsesApiFallback()
  }
})
