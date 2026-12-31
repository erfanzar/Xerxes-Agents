// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { InMemoryDaemonRuntime } from '../src/daemon/runtime.js'
import { runtimeConnection } from '../src/daemon/runtimeConnection.js'
import { AgentTurnRunner } from '../src/daemon/turnRunner.js'
import type { CompletionRequest, LlmClient } from '../src/llms/client.js'
import { isLocalSamplingEndpoint, nativeSamplingDefaults, routeSampling, type RequestSampling } from '../src/llms/samplingDefaults.js'

const cfg = (runtime: Record<string, unknown>) => ({ runtime }) as unknown as Parameters<typeof runtimeConnection>[0]
const sampling = (runtime: Record<string, unknown>) => {
  const c = runtimeConnection(cfg(runtime), undefined)
  return { temperature: c?.temperature, topP: c?.topP, topK: c?.topK, minP: c?.minP }
}

test('hosted frontier providers get no default temperature or top_k', () => {
  for (const runtime of [
    { model: 'claude-sonnet-4-5', provider: 'anthropic' },
    { model: 'gpt-4.1', provider: 'openai', base_url: 'https://api.openai.com/v1' },
    { model: 'gpt-4o-mini' },
    { model: 'gemini-2.5-pro', provider: 'gemini' },
    { model: 'mistral-large-latest', provider: 'mistral' },
  ]) expect(sampling(runtime)).toEqual({ temperature: undefined, topP: undefined, topK: undefined, minP: undefined })
})

test('local open-weight engines get temperature 0.2, top_p 0.9, top_k 20 and min_p off', () => {
  for (const runtime of [
    { model: 'llama3.1', provider: 'ollama' },
    { model: 'qwen3-27b', provider: 'custom', base_url: 'http://127.0.0.1:8080/v1' },
    { model: 'qwen3-27b', provider: 'openai', base_url: 'http://localhost:1234/v1' },
    { model: 'qwen3-27b', provider: 'custom', base_url: 'http://192.168.1.20:8000/v1' },
  ]) expect(sampling(runtime)).toEqual({ temperature: 0.2, topP: 0.9, topK: 20, minP: 0 })
})

test('explicit values win everywhere, and a published profile still fills nothing here', () => {
  expect(sampling({ model: 'claude-sonnet-4-5', provider: 'anthropic', temperature: 0.3, top_k: 10 })).toEqual({ temperature: 0.3, topP: undefined, topK: 10, minP: undefined })
  expect(sampling({ model: 'llama3.1', provider: 'ollama', temperature: 0.9 })).toEqual({ temperature: 0.9, topP: 0.9, topK: 20, minP: 0 })
  expect(nativeSamplingDefaults('ternary-bonsai-2-27b-mlx', { baseUrl: 'http://127.0.0.1:1234/v1' })).toEqual({})
})

test('local endpoint detection covers loopback and private ranges only', () => {
  for (const u of ['http://127.0.0.1:1/v1', 'http://[::1]:1', 'http://10.0.0.2', 'http://172.20.1.1', 'http://192.168.0.5', 'http://[fd00::1]']) expect(isLocalSamplingEndpoint(u)).toBe(true)
  for (const u of ['https://api.openai.com/v1', 'http://172.32.0.1', 'https://8.8.8.8', '', 'not a url']) expect(isLocalSamplingEndpoint(u)).toBe(false)
})

test('CGNAT/Tailscale and .local hosts count as local; lookalikes stay hosted', () => {
  for (const u of ['http://100.100.1.2:11434/v1', 'http://100.64.0.1', 'http://100.127.255.254', 'http://gpu-box.local:8080/v1']) expect(isLocalSamplingEndpoint(u)).toBe(true)
  for (const u of ['http://100.128.0.1', 'http://100.63.255.255', 'https://local.example.com/v1', 'https://api.local.example.com']) expect(isLocalSamplingEndpoint(u)).toBe(false)
  expect(sampling({ model: 'qwen3-27b', provider: 'custom', base_url: 'http://100.100.1.2:11434/v1' })).toEqual({ temperature: 0.2, topP: 0.9, topK: 20, minP: 0 })
  expect(sampling({ model: 'qwen3-27b', provider: 'custom', base_url: 'https://local.example.com/v1' })).toEqual({ temperature: undefined, topP: undefined, topK: undefined, minP: undefined })
})

test('reset and profile paths pass the route: local restores the defaults, hosted restores nothing', async () => {
  const { samplingConfig, profileOverrides } = await import('../src/daemon/serverHelpers.js')
  const local = samplingConfig({ model: 'qwen3-27b', provider: 'custom', base_url: 'http://127.0.0.1:8080/v1' })
  expect(local).toMatchObject({ temperature: 0.2, top_p: 0.9, top_k: 20, min_p: 0 })
  const hosted = samplingConfig({ model: 'gpt-4.1', provider: 'openai', base_url: 'https://api.openai.com/v1' })
  expect(hosted.temperature).toBeUndefined(); expect(hosted.top_k).toBeUndefined()
  const profile = (base_url: string, provider: string) => ({ name: 'p', provider, base_url, model: 'qwen3-27b', api_key: 'k', sampling: {} }) as unknown as Parameters<typeof profileOverrides>[0]
  expect(profileOverrides(profile('http://localhost:11434/v1', 'ollama'))).toMatchObject({ temperature: 0.2, top_p: 0.9, top_k: 20, min_p: 0 })
  expect(profileOverrides(profile('https://api.deepseek.com/v1', 'deepseek')).temperature).toBeNull()
})

test('the model-card report names the provider default for hosted routes and the Xerxes defaults for local ones', async () => {
  const { modelCardReport } = await import('../src/runtime/modelCardReport.js')
  const sampling = (runtime: Record<string, unknown>, samplingSet: Record<string, unknown> = {}) =>
    modelCardReport({ model: 'qwen3-27b', runtime, env: {}, samplingSet }).settings.find(s => s.name === 'Sampling')
  expect(sampling({ provider: 'openai', base_url: 'https://api.openai.com/v1' })).toMatchObject({ effective: 'provider default', from: 'provider' })
  expect(sampling({ provider: 'custom', base_url: 'http://127.0.0.1:1234/v1' })).toMatchObject({ effective: 'temperature 0.2, top_p 0.9, top_k 20, min_p 0', from: 'Xerxes default' })
  expect(sampling({ provider: 'custom', base_url: 'http://127.0.0.1:1234/v1' }, { temperature: 0.2, top_k: 20 })).toMatchObject({ from: 'Xerxes default' })
  expect(sampling({ provider: 'openai', base_url: 'https://api.openai.com/v1' }, { temperature: 0.3 })).toMatchObject({ effective: 'temperature 0.3', from: 'settings' })
})

test('each provider samples with its own values: saved ones win, and a hosted one gets nothing from a local one', async () => {
  const local = { provider: 'openai', baseUrl: 'http://192.168.1.20:8000/v1' }
  expect(routeSampling('qwen3-27b', local, {}, { temperature: 0.4, min_p: 0.05 })).toEqual({ temperature: 0.4, top_p: 0.9, top_k: 20, min_p: 0.05 })
  expect(routeSampling('qwen3-27b', local, { temperature: 0.2 }, { temperature: 0.4 }).temperature).toBe(0.2)
  expect(routeSampling('claude-sonnet-4-5', { provider: 'anthropic' }, {}, {})).toEqual({})
  const { agentProviderResolver } = await import('../src/daemon/agentProvider.js')
  const profile = (name: string, provider: string, base_url: string, sampling = {}) => ({ name, provider, base_url, model: 'm', api_key: 'k', sampling }) as never
  const resolve = agentProviderResolver({ get: name => name === 'local' ? profile(name, 'openai', local.baseUrl, { top_k: 30 }) : profile(name, 'anthropic', 'https://api.anthropic.com') })
  expect(resolve('local', 'qwen3-27b')).toMatchObject({ temperature: 0.2, topP: 0.9, topK: 30, minP: 0 })
  expect(resolve('cloud', 'claude-sonnet-4-5')).not.toHaveProperty('temperature')
})

test('a chat on another provider uses that provider\'s sampling, not the active one\'s', async () => {
  const requests: CompletionRequest[] = []
  const llm: LlmClient = { async *stream(req) { requests.push(req); yield { content: 'ok', finishReason: 'stop' } } }
  const turn = async (sampling?: RequestSampling) => {
    const runner = new AgentTurnRunner({ model: 'm', llm, temperature: 0.2, topP: 0.9, topK: 20, minP: 0, resolveSessionProvider: () => ({ llm, ...(sampling ? { sampling } : {}) }) })
    const runtime = new InMemoryDaemonRuntime(runner), session = await runtime.openSession('sampling-' + requests.length)
    for await (const _ of runner.run(session, 'hello', new AbortController().signal)) { /* Drain the turn. */ }
    const { temperature, topP, topK, minP } = requests.at(-1)!
    return { temperature, topP, topK, minP }
  }
  expect(await turn()).toEqual({ temperature: 0.2, topP: 0.9, topK: 20, minP: 0 })
  expect(await turn({})).toEqual({ temperature: undefined, topP: undefined, topK: undefined, minP: undefined })
  expect(await turn({ temperature: 0.3 })).toMatchObject({ temperature: 0.3, topP: undefined })
})
