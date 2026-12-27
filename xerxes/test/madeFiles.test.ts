// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { mkdir, realpath, symlink, utimes } from 'node:fs/promises'
import { dirname, join } from 'node:path'

import { isElsewhere, isMadeFileType, isPreviewable, madeFileName, madeFileType, readMadeFiles } from '../src/client/madeFiles.js'
import { sessionHistoryPage } from '../src/daemon/historyPage.js'
import { findMadeFiles, madeFilesByTurn, withMadeFiles, type MadeFilesRequest } from '../src/daemon/madeFiles.js'
import type { DaemonEvent, DaemonSession, TurnRunner } from '../src/daemon/runtime.js'
import { withInMemoryDaemon } from './support/daemonHarness.js'
import { withTempDir } from './support/tempWorkspace.js'

const put = async (file: string, body = 'x'): Promise<void> => { await mkdir(dirname(file), { recursive: true }); await Bun.write(file, body) }
const said = (content: string) => [{ role: 'user', content: 'Please make it, unlike the user.pdf I sent' }, { role: 'assistant', content }]
const inFolder = (body: (cwd: string, find: (over?: Partial<MadeFilesRequest>) => Promise<string[]>, home: string) => Promise<void>) => withTempDir(async home => {
  const cwd = join(home, 'Work')
  await mkdir(cwd)
  const since = Date.now() - 1_000
  await body(cwd, async over => (await findMadeFiles({ cwd, since, messages: said('Done.'), home, temporary: [], ...over })).map(f => f.path), home)
}, 'made-files-')

test('any document written during the turn counts, whatever wrote it; older, empty, hidden and locked files do not', () => inFolder(async (cwd, find) => {
  await put(join(cwd, 'Notes.pdf')); await put(join(cwd, 'Deep/er/Plan.pptx')); await put(join(cwd, 'Talk.key'), 'PK..')
  await put(join(cwd, 'Empty.docx'), ''); await put(join(cwd, '.work/draft.pdf')); await put(join(cwd, '~$Plan.pptx')); await put(join(cwd, 'node_modules/a/readme.pdf')); await put(join(cwd, 'build.ts')); await put(join(cwd, 'server.key'), '-----BEGIN PRIVATE KEY-----')
  expect((await find()).sort()).toEqual([join('Deep', 'er', 'Plan.pptx'), 'Notes.pdf', 'Talk.key'])
  expect(await find({ since: Date.now() + 60_000 })).toEqual([])
}))

test('the reply decides the order, and ingredients are only shown when it names them', () => inFolder(async (cwd, find) => {
  const made = new Date()
  for (const name of ['chart.png', 'numbers.csv', 'Report.docx', 'Slides.pptx', 'Other.pdf']) { await put(join(cwd, name)); await utimes(join(cwd, name), made, made) }
  expect(await find({ messages: said('Slides.pptx and Report.docx are ready.') })).toEqual(['Slides.pptx', 'Report.docx', 'Other.pdf'])
  expect(await find({ messages: said('See numbers.csv.') })).toEqual(['numbers.csv', 'Other.pdf', 'Report.docx', 'Slides.pptx'])
}))

test('a web page leads its pictures; pictures alone are shown', () => inFolder(async (cwd, find) => {
  await put(join(cwd, 'logo.png'))
  expect(await find()).toEqual(['logo.png'])
  await put(join(cwd, 'site/index.html'))
  expect(await find()).toEqual([join('site', 'index.html')])
}))

test('what the person sent stays out unless the reply names it, and their own words never count as the reply', () => inFolder(async (cwd, find) => {
  await put(join(cwd, 'Attachments/user.pdf')); await put(join(cwd, 'Attachments/Signed.pdf'))
  expect(await find()).toEqual([])
  expect(await find({ messages: said('I filled in Signed.pdf.') })).toEqual([join('Attachments', 'Signed.pdf')])
}))

test('a code project shows documents people share, not its own pages, notes and pictures', () => inFolder(async (cwd, find) => {
  await put(join(cwd, 'package.json'), '{}')
  for (const name of ['index.html', 'README.md', 'icon.svg', 'Summary.pdf']) await put(join(cwd, name))
  expect(await find({ messages: said('Changed index.html and README.md.') })).toEqual(['Summary.pdf'])
}))

test('a file saved elsewhere is found from its full path, in a command, its output or the reply', () => inFolder(async (cwd, find, home) => {
  const file = join(home, 'Desktop', 'Memo for Ana.docx')
  await put(file)
  const call = { role: 'assistant', content: '', tool_calls: [{ function: { name: 'exec_command', arguments: JSON.stringify({ cmd: `cp a.docx "${file}"` }) } }] }
  expect(await find({ messages: [call] })).toEqual([await realpath(file)])
  const real = (await find({ messages: [call] }))[0]!
  expect(await find({ messages: [{ role: 'tool', content: JSON.stringify({ stdout: `${file}\n`, exit_code: 0 }) }] })).toEqual([real])
  expect(await find({ messages: said('It is in `~/Desktop/Memo for Ana.docx`.') })).toEqual([real])
  // The person naming a path is not the agent making a file there, and leftovers in a temporary or hidden folder are not results.
  expect(await find({ messages: [{ role: 'user', content: `Look at "${file}"` }] })).toEqual([])
  expect(await find({ messages: [call], temporary: [home] })).toEqual([])
  await put(join(home, '.cache/tmp.pdf'))
  expect(await find({ messages: said(`Wrote "${join(home, '.cache/tmp.pdf')}"`) })).toEqual([])
}))

test('a home folder is never searched, and a link cannot pass an outside file off as local', () => inFolder(async (cwd, find, home) => {
  await put(join(home, 'Taxes.pdf'))
  await symlink(join(home, 'Taxes.pdf'), join(cwd, 'Taxes.pdf'))
  expect(await find()).toEqual([])
  expect(await find({ cwd: home })).toEqual([])
}))

test('with another chat busy in the folder only files this turn mentions are its own', () => inFolder(async (cwd, find) => {
  await put(join(cwd, 'Mine.pdf')); await put(join(cwd, 'Theirs.pdf'))
  expect(await find({ shared: true, messages: said('Mine.pdf is ready.') })).toEqual(['Mine.pdf'])
}))

test('a file an earlier turn made is updated, not new', () => inFolder(async cwd => {
  await put(join(cwd, 'Plan.pdf'))
  const request = { cwd, since: Date.now() - 1_000, messages: said('Plan.pdf'), home: dirname(cwd), temporary: [] }
  expect((await findMadeFiles(request))[0]).toMatchObject({ status: 'new', size: 1 })
  expect((await findMadeFiles({ ...request, known: new Set(['Plan.pdf']) }))[0]).toMatchObject({ status: 'updated' })
}))

test('kept files read back by turn, only the latest turns stay, and damaged entries are dropped', () => {
  const metadata: Record<string, unknown> = {}, file = { path: 'Plan.pdf', size: 3, modified_at: 5, status: 'new' as const }
  for (let i = 0; i < 90; i += 1) withMadeFiles(metadata, `t${i}`, [file])
  const kept = madeFilesByTurn(metadata)
  expect([kept.size, kept.has('t9'), kept.get('t89')]).toEqual([80, false, [file]])
  expect(madeFilesByTurn({ made_files: [null, { turn_id: 4, files: [file] }, { turn_id: 'a', files: [{ path: 'a\nb.pdf', size: 1, modified_at: 1 }, { path: 'b.pdf', size: -1, modified_at: 1 }] }] }).size).toBe(0)
  expect(readMadeFiles('no')).toEqual([])
  expect(readMadeFiles(Array.from({ length: 30 }, () => file))).toHaveLength(12)
})

test('file names are described in everyday words', () => {
  expect(['a.pptx', 'b.PDF', 'c.docx', 'd.xlsx', 'e.html', 'f.unknown'].map(madeFileType)).toEqual(['PowerPoint', 'PDF', 'Word document', 'Excel workbook', 'Web page', 'File'])
  expect([madeFileName('/a/b c.pdf'), madeFileName('C:\\x\\y.docx'), isElsewhere('/a.pdf'), isElsewhere('C:\\a.pdf'), isElsewhere('a/b.pdf')]).toEqual(['b c.pdf', 'y.docx', true, true, false])
  expect([isMadeFileType('run.sh'), isMadeFileType('talk.key'), isPreviewable('talk.key'), isPreviewable('talk.pptx')]).toEqual([false, true, false, true])
})

const maker = (write?: (session: DaemonSession) => Promise<void>): TurnRunner => ({
  async *run(session): AsyncIterable<DaemonEvent> {
    if (write) { yield { type: 'tool_call', payload: { id: 'c1', name: 'exec_command', arguments: '{}' } }; await write(session) }
    yield { type: 'text_part', payload: { text: 'Garden plan.pdf is ready.' } }
    yield { type: 'status_update', payload: { stop_reason: 'completed' } }
  },
})

test('turn_end names the finished file, the chat keeps it, and a reopened chat shows it again', () => withInMemoryDaemon(async ({ client, runtime }) => {
  await client.init('chat')
  expect((await client.call('turn.submit', { session_key: 'chat', text: 'Make a plan' })).ok).toBe(true)
  const end = await client.nextEvent('turn_end')
  expect(end.files).toEqual([{ path: 'Garden plan.pdf', size: 4, modified_at: expect.any(Number), status: 'new' }])
  const session = [...(runtime as unknown as { sessions: Map<string, DaemonSession> }).sessions.values()].find(s => s.messages.length > 0)!
  const page = sessionHistoryPage(session, 100), card = page.actions.at(-1)!
  expect(card.id).toEndWith(':files')
  expect(card.messages).toEqual([{ role: 'assistant', content: '', made_files: end.files }])
  // The model never sees the list: it lives beside the messages, not in them.
  expect(JSON.stringify(session.messages)).not.toContain('made_files')
}, { runner: maker(session => Bun.write(join(session.cwd, 'Garden plan.pdf'), '%PDF').then(() => undefined)) }))

test('a turn that used no tools never looks for files', () => withInMemoryDaemon(async ({ client, dir }) => {
  await client.init('chat')
  await Bun.write(join(dir, 'Garden plan.pdf'), '%PDF')
  await client.call('turn.submit', { session_key: 'chat', text: 'Hello' })
  expect('files' in await client.nextEvent('turn_end')).toBe(false)
}, { runner: maker() }))
