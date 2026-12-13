// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import {
  BASIC_GRPO_MODEL, BASIC_GRPO_REWARD_PROGRAMS, GRPO_SYSTEM_PROMPT, GrpoTrainingRunError,
  completionContent, correctnessReward, createBasicGrpoTrainingRequestFromGsm8k, defaultBasicGrpoTrainingConfig,
  evaluateBasicGrpoRewards, extractAnswer, extractGsm8kAnswer, extractXmlTag, formatReward,
  incrementalFormatReward, loadGsm8kTrainingDataset, mapGsm8kExample, parseGrpoMetric,
  parseGsm8kJsonl, runBasicGrpoTraining, runGrpoTemplateCli, type GrpoTrainingDependencies,
} from '../src/skills/grpoTraining/index.js'

const clockOf = (...instants: string[]) => () => new Date(instants.shift()!)

test('GRPO training skill maps GSM8K through an explicit dataset boundary and preserves final-answer parsing', async () => {
  const source = parseGsm8kJsonl('{"question":"What is 2 + 2?","answer":"We add. #### 4"}\n{"question":"No separator?","answer":"unknown"}\n')
  expect(source).toEqual([{ question: 'What is 2 + 2?', answer: 'We add. #### 4' }, { question: 'No separator?', answer: 'unknown' }])
  expect(extractGsm8kAnswer(source[0]!.answer)).toBe('4')
  expect(extractGsm8kAnswer(source[1]!.answer)).toBeNull()
  expect(extractGsm8kAnswer('first #### second #### third')).toBe('second')
  expect(mapGsm8kExample(source[0]!)).toEqual({ answer: '4', prompt: [{ role: 'system', content: GRPO_SYSTEM_PROMPT }, { role: 'user', content: 'What is 2 + 2?' }] })

  const calls: unknown[] = []
  const loaded = await loadGsm8kTrainingDataset({ loadGsm8k: i => { calls.push(i); return source } }, 'validation')
  expect(calls).toEqual([{ config: 'main', split: 'validation' }])
  expect(loaded.map(e => e.answer)).toEqual(['4', null])
  expect(() => parseGsm8kJsonl('{"question":1}\n')).toThrow('question and answer')
})

test('GRPO XML reward programs preserve reference score semantics for structured completions', () => {
  const wellFormed = '<reasoning>2 + 2 is 4</reasoning>\n<answer>4</answer>', trailing = '<reasoning>work</reasoning><answer>4</answer>oops!'
  expect(extractXmlTag(wellFormed, 'reasoning')).toBe('2 + 2 is 4')
  expect(extractAnswer(wellFormed)).toBe('4')
  expect(completionContent([{ content: wellFormed }])).toBe(wellFormed)
  expect(correctnessReward([[{ content: wellFormed }], trailing, { content: '<answer>5</answer>' }], ['4', '4', '4'])).toEqual([2, 2, 0])
  expect(correctnessReward([wellFormed], [])).toEqual([])
  expect(formatReward([wellFormed, '<answer>4</answer>'])).toEqual([0.5, 0])
  expect(incrementalFormatReward([wellFormed, trailing])).toEqual([0.5, 0.495])
  expect(evaluateBasicGrpoRewards({ completions: [wellFormed], answers: ['4'] })).toEqual({ 'incremental-format': [0.5], format: [0.5], correctness: [2] })
  expect(BASIC_GRPO_REWARD_PROGRAMS.map(p => p.id)).toEqual(['incremental-format', 'format', 'correctness'])
  expect(() => extractXmlTag(wellFormed, '</answer>')).toThrow('XML-style')
})

test('GRPO request retains all meaningful template settings and rejects unsafe host-boundary overrides', () => {
  const req = createBasicGrpoTrainingRequestFromGsm8k([{ question: '1 + 1?', answer: '#### 2' }])
  expect(req.config).toMatchObject({
    modelName: BASIC_GRPO_MODEL, outputDirectory: 'outputs/grpo-model', learningRate: 5e-6, gradientAccumulationSteps: 4,
    numGenerations: 8, maxPromptLength: 256, maxCompletionLength: 512, reportTo: 'wandb',
    accelerator: { precision: 'bf16', attentionImplementation: 'flash_attention_2', devicePlacement: 'host-owned', modelLoading: 'host-owned', optimizerExecution: 'host-owned' },
  })
  expect(req.lora).toEqual({ rank: 16, alpha: 32, targetModules: ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'], taskType: 'CAUSAL_LM', dropout: 0.05 })
  expect(defaultBasicGrpoTrainingConfig()).not.toBe(defaultBasicGrpoTrainingConfig())
  expect(() => createBasicGrpoTrainingRequestFromGsm8k([], { config: { numGenerations: 0 } })).toThrow('numGenerations')
  expect(() => createBasicGrpoTrainingRequestFromGsm8k([], { config: { accelerator: { devicePlacement: 'host-local' as never } } })).toThrow('must remain host-owned')
})

test('GRPO lifecycle persists host callbacks, metric normalization, checkpoints, final models, and reporter events', async () => {
  const records: unknown[] = [], metrics: unknown[] = [], checkpoints: unknown[] = [], models: unknown[] = [], reports: unknown[] = []
  const req = createBasicGrpoTrainingRequestFromGsm8k([{ question: '3 + 4?', answer: 'work #### 7' }])
  const deps: GrpoTrainingDependencies = {
    accelerator: {
      start: received => {
        expect(received).toBe(req)
        return {
          id: 'host-grpo-7',
          wait: async events => {
            await events.onMetric({ global_step: 7, loss: 0.2, reward: 0.75, learning_rate: 5e-6, rollout_tokens: 128, metrics: { kl: 0.03 } })
            await events.onCheckpoint({ id: 'checkpoint-7', step: 7, location: 'host://checkpoint/7' })
            return { finalModel: { id: 'final', location: 'host://model/final' }, summary: { meanReward: 0.75 } }
          },
        }
      },
    },
    storage: { writeRun: r => void records.push(r), writeMetric: (_id, m) => void metrics.push(m), writeCheckpoint: (_id, c) => void checkpoints.push(c), writeFinalModel: (_id, m) => void models.push(m) },
    reporter: { report: e => void reports.push(e) },
  }
  expect(await runBasicGrpoTraining(req, deps, { clock: clockOf('2026-07-13T00:00:00.000Z', '2026-07-13T00:00:01.000Z') })).toEqual({
    runId: 'host-grpo-7', startedAt: '2026-07-13T00:00:00.000Z', completedAt: '2026-07-13T00:00:01.000Z',
    finalModel: { id: 'final', location: 'host://model/final' }, summary: { meanReward: 0.75 },
  })
  expect(records).toMatchObject([{ status: 'running', runId: 'host-grpo-7' }, { status: 'succeeded', runId: 'host-grpo-7' }])
  expect(metrics).toEqual([{ step: 7, loss: 0.2, reward: 0.75, learningRate: 5e-6, values: { rollout_tokens: 128, kl: 0.03 } }])
  expect(checkpoints).toEqual([{ id: 'checkpoint-7', step: 7, location: 'host://checkpoint/7' }])
  expect(models).toEqual([{ id: 'final', location: 'host://model/final' }])
  expect(reports.map(e => (e as { kind: string }).kind)).toEqual(['started', 'metric', 'checkpoint', 'succeeded'])
  expect(parseGrpoMetric({ step: 3, duration: 1.5 })).toEqual({ step: 3, values: { duration: 1.5 } })
})

test('GRPO lifecycle records a host failure and safe CLI can dry-run but never invents a local accelerator', async () => {
  const records: unknown[] = [], reports: unknown[] = []
  const failing: GrpoTrainingDependencies = {
    accelerator: { start: () => ({ id: 'unavailable-run', wait: async () => { throw new Error('accelerator quota unavailable') } }) },
    storage: { writeRun: r => void records.push(r), writeMetric: () => undefined, writeCheckpoint: () => undefined, writeFinalModel: () => undefined },
    reporter: { report: e => void reports.push(e) },
  }
  await expect(runBasicGrpoTraining(createBasicGrpoTrainingRequestFromGsm8k([]), failing, { clock: clockOf('2026-07-13T00:00:00.000Z', '2026-07-13T00:00:01.000Z') })).rejects.toBeInstanceOf(GrpoTrainingRunError)
  expect(records).toMatchObject([{ status: 'running' }, { status: 'failed', error: 'accelerator quota unavailable' }])
  expect(reports.map(e => (e as { kind: string }).kind)).toEqual(['started', 'failed'])

  const out: string[] = [], io = { readTextFile: () => '{"question":"5 + 5?","answer":"#### 10"}\n', writeLine: (l: string) => void out.push(l) }
  expect(await runGrpoTemplateCli(['--dry-run', '--dataset', 'gsm8k.jsonl'], io)).toBe(0)
  expect(JSON.parse(out[0] ?? '{}')).toMatchObject({ kind: 'xerxes.grpo-training-request.v1', datasetExamples: 1, hostBoundary: expect.objectContaining({ accelerator: expect.stringContaining('caller-owned') }) })
  expect(await runGrpoTemplateCli(['--run', '--dataset', 'gsm8k.jsonl'], io)).toBe(2)
  expect(out.at(-1)).toContain('inject explicit host accelerator and storage ports')
})
