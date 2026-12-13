// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { BUNDLED_SKILL_CLI_USAGE, runBundledSkillCli } from '../src/skills/cli.js'

const capture = async (args: readonly string[], deps: Omit<NonNullable<Parameters<typeof runBundledSkillCli>[1]>, 'writeLine'> = {}) => {
  const output: string[] = []
  const code = await runBundledSkillCli(args, { ...deps, writeLine: l => void output.push(l) })
  return { code, output }
}

test('bundled skill CLI exposes help and rejects unknown skills without a Python fallback', async () => {
  expect(await capture([])).toEqual({ code: 0, output: [BUNDLED_SKILL_CLI_USAGE] })
  expect(await capture(['unknown-skill'])).toEqual({ code: 2, output: ['Unknown native bundled skill: unknown-skill'] })
})

test('bundled skill CLI routes Google Workspace setup guidance without an ambient credential fallback', async () => {
  const { code, output } = await capture(['google-workspace', 'setup', 'guidance'])
  expect(code).toBe(0)
  expect(JSON.parse(output[0] ?? '{}')).toMatchObject({ security: expect.stringContaining('does not discover') })
})

test('bundled skill CLI exposes Bun-native OCR document help without an engine fallback', async () => {
  const { code, output } = await capture(['ocr-and-documents', '--help'])
  expect(code).toBe(0)
  expect(output[0]).toContain('pymupdf')
  expect(output[0]).toContain('never\nuses PyMuPDF')
})

test('bundled skill CLI routes GRPO planning through the native workflow without inventing an accelerator', async () => {
  const grpoTraining = { readTextFile: () => '{"question":"What is 6 + 6?","answer":"Working. #### 12"}\n' }
  const dry = await capture(['grpo-rl-training', '--dry-run', '--dataset', 'gsm8k.jsonl'], { grpoTraining })
  expect(dry.code).toBe(0)
  expect(JSON.parse(dry.output[0] ?? '{}')).toMatchObject({ kind: 'xerxes.grpo-training-request.v1', datasetExamples: 1, hostBoundary: expect.objectContaining({ accelerator: expect.stringContaining('caller-owned') }) })

  const run = await capture(['grpo-rl-training', '--run', '--dataset', 'gsm8k.jsonl'], { grpoTraining })
  expect(run.code).toBe(2)
  expect(run.output).toEqual([expect.stringContaining('inject explicit host accelerator and storage ports')])
})

test('bundled skill CLI runs the native Excalidraw uploader through injected Bun ports', async () => {
  let requestUrl = ''
  const { code, output } = await capture(['excalidraw', 'upload', 'diagram.excalidraw'], {
    fetchImplementation: async i => { requestUrl = String(i); return Response.json({ id: 'native-file' }) },
    readTextFile: () => '{"elements":[]}',
  })
  expect(code).toBe(0)
  expect(requestUrl).toContain('excalidraw.com')
  expect(output).toEqual([expect.stringContaining('#json=native-file,')])
})

test('bundled skill CLI dispatches nearby, YouTube, and arXiv queries through native clients', async () => {
  const nearby = await capture(['find-nearby', '--near', 'Null Island', '--type', 'cafe', '--json'], {
    fetchImplementation: async i => String(i).includes('nominatim.openstreetmap.org')
      ? Response.json([{ lat: '0', lon: '0' }])
      : Response.json({ elements: [{ lat: 0, lon: 0, tags: { amenity: 'cafe', name: 'Zero Cafe' } }] }),
  })
  expect(nearby.code).toBe(0)
  expect(JSON.parse(nearby.output[0] ?? '{}')).toMatchObject({ count: 1, origin: { lat: 0, lon: 0 }, results: [{ distance_m: 0, name: 'Zero Cafe' }] })

  const player = JSON.stringify({ captions: { playerCaptionsTracklistRenderer: { captionTracks: [{ baseUrl: 'https://captions.test/api?lang=en', languageCode: 'en' }] } } })
  const yt = await capture(['youtube-transcript', 'abcdefghijk', '--timestamps', '--text-only'], {
    fetchImplementation: async i => String(i).includes('youtube.com/watch')
      ? new Response(`<script>var ytInitialPlayerResponse = ${player};</script>`)
      : Response.json({ events: [{ dDurationMs: 1_000, segs: [{ utf8: 'Hello' }], tStartMs: 0 }] }),
  })
  expect(yt).toEqual({ code: 0, output: ['0:00 Hello'] })

  const arxiv = await capture(['arxiv', 'native bun', '--author', 'Ada'], {
    fetchImplementation: async () => new Response('<?xml version="1.0"?><feed><entry><id>http://arxiv.org/abs/2501.12345v1</id><title>Native Bun</title><summary>Native paper.</summary><published>2026-01-01T00:00:00Z</published><updated>2026-01-02T00:00:00Z</updated><author><name>Ada</name></author><category term="cs.AI" /></entry></feed>'),
  })
  expect(arxiv.code).toBe(0)
  expect(arxiv.output[0]).toContain('Native Bun')
  expect(arxiv.output[0]).toContain('2501.12345v1')
})
