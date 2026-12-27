// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, beforeEach, expect, test } from 'bun:test'
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { DaemonInteractionBoard, type DaemonQuestion } from '../src/daemon/interactions.js'
import { KEEP_WAITING, letCloudRead, PrivateWait, type PrivateWaitPorts, type PrivateWork, STOP_STEP, waitQuestion } from '../src/daemon/privateWait.js'
import type { DaemonEvent } from '../src/daemon/runtime.js'
import { boundaryPermissionPort, DataBoundary, parseDataBoundaryConfig, subagentBoundaryPort } from '../src/security/dataBoundary.js'

const work = (extra: Partial<PrivateWork> = {}): PrivateWork => ({ id: 'a1', title: 'Pay check', startedAt: 0, files: ['Private/Pay 2026.csv'], ...extra })

function rig(answer: (question: DaemonQuestion, signal: AbortSignal) => Promise<string>, jobs = [work({ startedAt: Date.now() })]) {
  const running = new Map(jobs.map(j => [j.id, j])), asked: DaemonQuestion[] = [], lent: string[] = [], stopped: string[] = [], errors: unknown[] = []
  let finish: () => void = () => undefined
  const finished = new Promise<void>(resolve => { finish = () => { running.clear(); resolve() } })
  const ports: PrivateWaitPorts = {
    running: () => [...running.values()], finished: () => finished, askAfterMs: 20, askAgainMs: 40,
    ask: (_chat, question, signal) => { asked.push(question); return answer(question, signal) },
    lend: (_chat, files) => { lent.push(...files) }, stop: id => { stopped.push(id); running.delete(id) }, reportError: e => { errors.push(e) },
  }
  return { wait: new PrivateWait(ports), asked, lent, stopped, errors, finish: () => finish() }
}
const never = (_q: DaemonQuestion, signal: AbortSignal): Promise<string> => new Promise(resolve => signal.addEventListener('abort', () => resolve(''), { once: true }))

test('the question names the file and offers to wait, to let the cloud read it once, or to stop', () => {
  expect(waitQuestion([work()], 62_000)).toEqual({
    question: 'The model on this computer is still working on “Pay 2026.csv” (about a minute so far). What would you like to do?',
    options: ['Keep waiting', 'Let the cloud model read it this once', 'Stop this step'], allowFreeform: false,
  })
  expect(waitQuestion([work({ files: ['a.md', 'b.md'] })], 240_000)).toMatchObject({ question: expect.stringContaining('“a.md” and “b.md” (about 4 minutes so far)'), options: [KEEP_WAITING, letCloudRead(2), STOP_STEP] })
  // With no file to hand over there is nothing for the cloud to read.
  expect(waitQuestion([work({ files: [] })], 62_000)).toMatchObject({ question: expect.stringContaining('“Pay check”'), options: [KEEP_WAITING, STOP_STEP] })
})

test('several quick pieces in a row are one long wait, and a new message starts the count again', async () => {
  let now = 0, turn = 'm1', job: PrivateWork | undefined
  const asked: string[] = [], wait = new PrivateWait({
    running: () => job ? [job] : [], finished: () => new Promise(() => undefined), stop: () => undefined, lend: () => undefined, reportError: e => { throw e },
    ask: async (_chat, q) => { asked.push(q.question); return KEEP_WAITING }, now: () => now, turnOf: () => turn, askAfterMs: 10, askAgainMs: 1_000,
  })
  /** One piece of work the model waits for, `ms` long by the clock of the test. */
  const piece = async (id: string, ms: number): Promise<void> => { job = work({ id, startedAt: now, files: [`Private/${id}.md`] }); const end = wait.begin('chat'); now += ms; await Bun.sleep(25); job = undefined; end() }
  await piece('one', 6); now += 500; expect(asked).toEqual([])
  await piece('two', 6); expect(asked).toHaveLength(1); expect(asked[0]).toContain('“two.md”')
  await piece('three', 6); expect(asked).toHaveLength(1)
  now += 2_000; turn = 'm2'; await piece('four', 6); expect(asked).toHaveLength(1)
})

test('nobody is asked about quick work, or while no model waits', async () => {
  const quick = rig(never); const end = quick.wait.begin('chat'); quick.finish(); await Bun.sleep(50); end()
  const unattended = rig(never); unattended.wait.begin('chat')(); await Bun.sleep(50)
  expect([quick.asked.length, unattended.asked.length]).toEqual([0, 0])
})

test('"keep waiting" holds the wait open and asks again only later', async () => {
  const r = rig(async () => KEEP_WAITING), end = r.wait.begin('chat')
  await Bun.sleep(55); expect(r.asked).toHaveLength(1); expect(r.wait.holds('chat')).toBe(true)
  await Bun.sleep(60); expect(r.asked.length).toBeGreaterThan(1)
  r.finish(); end(); expect(r.wait.holds('chat')).toBe(false); expect(r.stopped).toEqual([])
})

test('letting the cloud read ends the slow work and hands over that file only', async () => {
  const r = rig(async () => letCloudRead(1)), end = r.wait.begin('chat'); await Bun.sleep(60); end()
  expect(r.lent).toEqual(['Private/Pay 2026.csv']); expect(r.stopped).toEqual(['a1'])
  expect(r.wait.decision('a1')).toContain('lets you read "Private/Pay 2026.csv" yourself, for this message only')
})

test('"stop" ends the work and hands nothing over', async () => {
  const r = rig(async () => STOP_STEP), end = r.wait.begin('chat'); await Bun.sleep(60); end()
  expect(r.lent).toEqual([]); expect(r.stopped).toEqual(['a1']); expect(r.wait.decision('a1')).toContain('The person stopped this step')
})

test('without anyone to ask the wait goes on as before', async () => {
  const r = rig(async () => { throw new Error('no turn') }), end = r.wait.begin('chat'); await Bun.sleep(80); end()
  expect(r.asked).toHaveLength(1); expect(r.errors).toHaveLength(1); expect(r.wait.holds('chat')).toBe(false); expect(r.stopped).toEqual([])
})

test('the card goes away by itself when the work is done', async () => {
  const board = new DaemonInteractionBoard(), events: DaemonEvent[] = [], release = board.bind('chat', e => events.push(e))
  const r = rig((q, signal) => board.ask('chat', { ...q, withdrawable: true }, signal)), end = r.wait.begin('chat')
  await Bun.sleep(50); expect(board.pendingQuestionIds()).toHaveLength(1); expect(r.wait.holds('chat')).toBe(true)
  r.finish(); await Bun.sleep(5); end(); release()
  expect(board.pendingQuestionIds()).toHaveLength(0)
  expect(events.map(e => e.type)).toEqual(['question_request', 'question_response'])
  expect(events[1]?.payload).toMatchObject({ id: (events[0]?.payload as { id: string }).id, answers: {}, withdrawn: true })
})

let root = ''
beforeEach(async () => { root = await mkdtemp(join(tmpdir(), 'xerxes-private-wait-')); await mkdir(join(root, 'Private')); await writeFile(join(root, 'Private', 'Pay 2026.csv'), 'a,b\n'); await writeFile(join(root, 'Private', 'other.md'), 'x') })
afterEach(async () => { await rm(root, { recursive: true, force: true }) })

test('a lent file can be read by that chat alone, by reading tools alone, and until the next message', () => {
  const boundary = new DataBoundary(parseDataBoundaryConfig({ mode: 'hybrid', private_folders: [join(root, 'Private')], boundary: { mode: 'hybrid' } }, {}, { root }), root)
  const port = boundaryPermissionPort(boundary, () => 'cloud', { chat: 'chat:1' }), other = boundaryPermissionPort(boundary, () => 'cloud', { chat: 'chat:2' })
  const read = (file: string) => ({ function: { name: 'ReadFile', arguments: { file_path: file } } }), pay = read('Private/Pay 2026.csv')
  expect(port.toolDisposition(pay)).toBe('deny')
  expect(boundary.keptFromCloud('Private/Pay 2026.csv', 'chat:1')).toBe(true)
  boundary.lend(['Private/Pay 2026.csv'], 'chat:1')
  // Its name also looks like pay records: that question was answered with the same yes.
  expect(port.toolDisposition(pay)).toBeUndefined()
  expect(boundary.keptFromCloud('Private/Pay 2026.csv', 'chat:1')).toBe(false)
  expect(port.toolDisposition(read('Private/other.md'))).toBe('deny')
  expect(port.toolDisposition(read('Private/../Private/other.md'))).toBe('deny')
  expect(port.toolDisposition({ function: { name: 'exec_command', arguments: { cmd: 'cat', args: ['Private/Pay 2026.csv'] } } })).toBe('deny')
  expect(port.toolDisposition({ function: { name: 'WriteFile', arguments: { file_path: 'Private/Pay 2026.csv', content: '' } } })).toBe('deny')
  expect(other.toolDisposition(pay)).toBe('deny')
  expect(subagentBoundaryPort(boundary, 'cloud', 'child', root, 'chat:1').toolDisposition(pay)).toBe('deny')
  expect(boundary.hiddenFolders('cloud', undefined, 'chat:1').length).toBe(1)
  port.newTurn?.()
  expect(port.toolDisposition(pay)).toBe('deny')
})
