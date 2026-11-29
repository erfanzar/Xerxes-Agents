// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { ToolRegistry } from '../src/executors/toolRegistry.js'
import type { CompletionRequest, LlmClient, LlmDelta } from '../src/llms/client.js'
import { DEFAULT_MAX_SAME_TOOL_POLICY_DENIALS } from '../src/runtime/denialBudget.js'
import { boundaryPermissionPort, DataBoundary, parseDataBoundaryConfig } from '../src/security/dataBoundary.js'
import { createAgentState, type StreamEvent } from '../src/streaming/events.js'
import { runTurn } from '../src/streaming/loop.js'
import type { ToolDefinition } from '../src/types/toolCalls.js'

const readFile: ToolDefinition = {
  type: 'function',
  function: { name: 'ReadFile', description: 'Read a file.', parameters: {} },
}

/**
 * A cloud lead that opens every input at once. Told why it may not, it either
 * hands the work on (`learns`) or asks for the same files again every round.
 */
class LeadClient implements LlmClient {
  readonly requests: CompletionRequest[] = []

  constructor(private readonly files: readonly string[], private readonly learns: boolean) {}

  async *stream(request: CompletionRequest): AsyncGenerator<LlmDelta> {
    this.requests.push(request)
    if (this.requests.length > 1 && this.learns) {
      yield { content: 'Those files stay on this machine; a local agent will do the file work.' }
      return
    }
    yield {
      toolCalls: this.files.map((file, index) => ({
        id: `read-${this.requests.length}-${index}`,
        type: 'function',
        function: { name: 'ReadFile', arguments: { file_path: file } },
      })),
    }
  }
}

async function leadTurn(fileCount: number, learns: boolean): Promise<{ client: LeadClient; events: StreamEvent[]; ran: number }> {
  const root = await mkdtemp(join(tmpdir(), 'xerxes-hybrid-refusals-'))
  try {
    const files = Array.from({ length: fileCount }, (_, index) => `q${index + 1}.csv`)
    for (const file of files) await writeFile(join(root, file), 'region,revenue\nNorth,1\n')
    // Hybrid as the run mode sets it: every path private, the lead on a cloud model.
    const boundary = new DataBoundary(parseDataBoundaryConfig({ data_boundary: 'hybrid', boundary: { private_paths: ['**'] } }, {}), root)
    let ran = 0
    const registry = new ToolRegistry()
    registry.register(readFile, () => { ran += 1; return 'contents' })
    const client = new LeadClient(files, learns)
    const events: StreamEvent[] = []
    for await (const event of runTurn({
      model: 'claude-code/default',
      state: createAgentState(),
      tools: [readFile],
      userMessage: 'Reconcile the quarterly files.',
    }, {
      llm: client,
      toolExecutor: registry,
      dataBoundary: boundaryPermissionPort(boundary, () => 'cloud'),
    })) events.push(event)
    return { client, events, ran }
  } finally {
    await rm(root, { recursive: true, force: true })
  }
}

function boundaryRefusals(events: readonly StreamEvent[]): number {
  return events.filter(event => event.type === 'tool_end' && JSON.stringify(event).includes('Data boundary: ReadFile')).length
}

test('a Hybrid lead refused one private read per input in a single round keeps its turn', async () => {
  for (const fileCount of [4, 5, 8, 20]) {
    const { client, events, ran } = await leadTurn(fileCount, true)
    // No private file was opened, and every refusal reached the model with its reason.
    expect(ran).toBe(0)
    expect(boundaryRefusals(events)).toBe(fileCount)
    // The lead got a second round to change course instead of losing the task.
    expect({ fileCount, requests: client.requests.length }).toEqual({ fileCount, requests: 2 })
    expect(events.at(-1)).toMatchObject({ type: 'turn_done', reason: 'completed' })
  }
})

test('a lead that asks again after every refusal is still stopped, after the same number of rounds', async () => {
  const { client, events, ran } = await leadTurn(5, false)
  expect(ran).toBe(0)
  expect(client.requests).toHaveLength(DEFAULT_MAX_SAME_TOOL_POLICY_DENIALS)
  expect(events.at(-1)).toMatchObject({ type: 'turn_done', reason: 'tool_budget_exhausted' })
})
