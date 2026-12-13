// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { AcpSpawnedProcess } from '../../src/acp/client.js'
import type { AcpExternalAgentInfo } from '../../src/acp/externalAgents.js'

const encoder = new TextEncoder()

/** Minimal valid 1x1 transparent PNG (68 bytes) for deterministic multimodal tests. */
export const SAMPLE_PNG_BASE64 =
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=='

export interface InMemoryAcpHarness {
  readonly killed: () => boolean
  readonly stdinClosed: () => boolean
  readonly pushAgentFrame: (frame: unknown) => void
  readonly pushStderr: (text: string) => void
  readonly receivedFrames: Array<Record<string, unknown>>
  readonly terminate: (code?: number | null) => void
  readonly transport: AcpSpawnedProcess
}

export interface InMemoryAcpTransportOptions {
  /**
   * Close stdout/stderr and resolve `exited` immediately when `closeStdin()` is called.
   * Defaults to `true` so tests do not wait `DISPOSE_EOF_WAIT_MS` (600ms) on every teardown.
   * Pass `false` explicitly only when testing slow/hung EOF escalation.
   */
  readonly exitOnStdinClose?: boolean
}

/** In-memory bidirectional ACP stdio transport for fast, zero-subprocess ACP tests. */
export function createInMemoryAcpTransport(
  onClientFrame?: (frame: Record<string, unknown>, harness: InMemoryAcpHarness) => void | Promise<void>,
  options: InMemoryAcpTransportOptions = {},
): InMemoryAcpHarness {
  const exitOnStdinClose = options.exitOnStdinClose ?? true
  const receivedFrames: Array<Record<string, unknown>> = []
  let stdoutController: ReadableStreamDefaultController<Uint8Array> | undefined
  let stderrController: ReadableStreamDefaultController<Uint8Array> | undefined
  let resolveExit: ((code: number | null) => void) | undefined
  let exited = false
  let killed = false
  let stdinClosed = false

  const stdout = new ReadableStream<Uint8Array>({
    start(controller) {
      stdoutController = controller
    },
  })
  const stderr = new ReadableStream<Uint8Array>({
    start(controller) {
      stderrController = controller
    },
  })
  const exitedPromise = new Promise<number | null>(resolve => {
    resolveExit = resolve
  })

  const terminate = (code: number | null = 0): void => {
    if (exited) return
    exited = true
    try { stdoutController?.close() } catch { /* already closed */ }
    try { stderrController?.close() } catch { /* already closed */ }
    resolveExit?.(code)
  }

  const pushAgentFrame = (frame: unknown): void => {
    if (exited) return
    stdoutController?.enqueue(encoder.encode(`${JSON.stringify(frame)}\n`))
  }

  const pushStderr = (text: string): void => {
    if (exited) return
    stderrController?.enqueue(encoder.encode(text))
  }

  const harness: InMemoryAcpHarness = {
    receivedFrames,
    killed: () => killed,
    stdinClosed: () => stdinClosed,
    pushAgentFrame,
    pushStderr,
    terminate,
    transport: {
      stdout,
      stderr,
      exited: exitedPromise,
      writeLine: (line: string) => {
        const parsed = JSON.parse(line.trim()) as Record<string, unknown>
        receivedFrames.push(parsed)
        if (onClientFrame) void onClientFrame(parsed, harness)
      },
      closeStdin: () => {
        stdinClosed = true
        if (exitOnStdinClose) terminate(0)
      },
      kill: () => {
        killed = true
        terminate(0)
      },
    },
  }

  return harness
}

/** Extract concatenated plain text from ACP `session/prompt` params. */
export function extractAcpPromptText(params: Readonly<Record<string, unknown>> | undefined): string {
  if (!params) return ''
  if (typeof params.text === 'string') return params.text
  if (!Array.isArray(params.prompt)) return ''
  return params.prompt
    .map(block => {
      if (!block || typeof block !== 'object') return ''
      const rec = block as Record<string, unknown>
      return rec.type === 'text' && typeof rec.text === 'string' ? rec.text : ''
    })
    .filter(Boolean)
    .join('\n')
}

export const AGY_TEST_AGENTS: readonly AcpExternalAgentInfo[] = [
  {
    id: 'xerxes',
    name: 'Xerxes',
    provider: 'xerxes',
    transport: 'native',
    available: true,
    description: 'Native runtime',
  },
  {
    id: 'antigravity',
    name: 'Antigravity',
    provider: 'antigravity',
    transport: 'acp',
    available: true,
    command: '/usr/local/bin/agy',
    args: ['acp'],
    binaryPath: '/usr/local/bin/agy',
    description: 'Antigravity ACP',
  },
]

export function makeAcpAgentInfo(overrides: Partial<AcpExternalAgentInfo> = {}): AcpExternalAgentInfo {
  return {
    id: 'custom-acp',
    name: 'Custom ACP',
    provider: 'acp',
    transport: 'acp',
    available: true,
    command: 'custom-acp',
    args: [],
    description: 'Mock ACP agent',
    ...overrides,
  }
}

export function makeAgyConfigOptions(model = 'gemini-4-carbon', thoughtLevel = 'medium', mode = 'default') {
  const levelsByModel: Record<string, Array<{ value: string; name: string }>> = {
    'gemini-4-carbon': [
      { value: 'low', name: 'Low' },
      { value: 'medium', name: 'Medium' },
      { value: 'high', name: 'High' },
    ],
    'gemini-4-neon': [
      { value: 'low', name: 'Low' },
      { value: 'medium', name: 'Medium' },
      { value: 'high', name: 'High' },
      { value: 'xhigh', name: 'Extra' },
    ],
    'gemini-3.1-pro': [
      { value: 'low', name: 'Low' },
      { value: 'high', name: 'High' },
    ],
  }
  const thoughtChoices = levelsByModel[model] ?? levelsByModel['gemini-4-carbon']!
  const effectiveThought = thoughtChoices.some(c => c.value === thoughtLevel)
    ? thoughtLevel
    : thoughtChoices[0]!.value

  return [
    {
      id: 'model',
      name: 'Model',
      category: 'model',
      type: 'select',
      currentValue: model,
      options: [
        { value: 'gemini-4-carbon', name: 'Gemini 4 Carbon' },
        { value: 'gemini-4-neon', name: 'Gemini 4 Neon' },
        { value: 'gemini-3.1-pro', name: 'Gemini 3.1 Pro' },
      ],
    },
    {
      id: 'thought_level',
      name: 'Thinking Level',
      category: 'thought_level',
      type: 'select',
      currentValue: effectiveThought,
      options: thoughtChoices,
    },
    {
      id: 'mode',
      name: 'Mode',
      category: 'mode',
      type: 'select',
      currentValue: mode,
      options: [
        { value: 'default', name: 'Default' },
        { value: 'accept-edits', name: 'Accept Edits' },
        { value: 'auto', name: 'Auto' },
        { value: 'plan', name: 'Plan' },
      ],
    },
  ]
}
