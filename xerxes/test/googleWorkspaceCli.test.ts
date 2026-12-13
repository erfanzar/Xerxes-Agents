// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { GOOGLE_WORKSPACE_CLI_USAGE, runGoogleWorkspaceCli, type GoogleWorkspaceCliDependencies } from '../src/skills/googleWorkspace/cli.js'
import {
  GoogleWorkspaceClient,
  type GooglePendingAuthorization,
  type GoogleWorkspaceAuthorizationStorage,
  type GoogleWorkspaceEndpoints,
  type GoogleWorkspaceToken,
} from '../src/skills/googleWorkspace/index.js'

const ENDPOINTS: GoogleWorkspaceEndpoints = {
  calendar: 'https://calendar.google.test/calendar/v3/', docs: 'https://docs.google.test/v1/', drive: 'https://drive.google.test/drive/v3/',
  gmail: 'https://gmail.google.test/gmail/v1/', people: 'https://people.google.test/v1/', sheets: 'https://sheets.google.test/v4/',
}
const json = (v: unknown, status = 200) => new Response(JSON.stringify(v), { headers: { 'Content-Type': 'application/json' }, status })

function nativeCliClient(requests: URL[]): GoogleWorkspaceClient {
  return new GoogleWorkspaceClient({
    endpoints: ENDPOINTS,
    tokenProvider: { accessToken: async () => 'fixture-bearer-token' },
    fetchImplementation: async (input, init) => {
      const url = new URL(String(input))
      requests.push(url)
      if (url.hostname === 'gmail.google.test') {
        if (url.pathname.endsWith('/users/me/messages')) return json({ messages: [] })
        if (url.pathname.endsWith('/users/me/labels')) return json({ labels: [{ id: 'INBOX', name: 'Inbox', type: 'system' }] })
        if (url.pathname.endsWith('/modify')) return json({ id: 'message-1', labelIds: ['STARRED'] })
        if (url.pathname.endsWith('/messages/send')) return json({ id: 'sent-1', threadId: 'thread-1' })
        const headers = url.searchParams.get('format') === 'metadata'
          ? [{ name: 'From', value: 'sender@example.test' }, { name: 'Subject', value: 'Status' }, { name: 'Message-ID', value: '<message-1@example.test>' }]
          : [{ name: 'Subject', value: 'Status' }]
        return json({ id: 'message-1', labelIds: ['INBOX'], payload: { headers }, snippet: 'summary', threadId: 'thread-1' })
      }
      if (url.hostname === 'calendar.google.test') {
        if (init?.method === 'DELETE') return new Response(null, { status: 204 })
        if (init?.method === 'POST') return json({ htmlLink: 'https://calendar.google.test/event-1', id: 'event-1', summary: 'Planning' })
        return json({ items: [] })
      }
      if (url.hostname === 'drive.google.test') return json({ files: [] })
      if (url.hostname === 'people.google.test') return json({ connections: [] })
      if (url.hostname === 'sheets.google.test') {
        if (url.pathname.endsWith(':append')) return json({ updates: { updatedCells: 2 } })
        if (init?.method === 'PUT') return json({ updatedCells: 2, updatedRange: 'Sheet1!A1:B1' })
        return json({ values: [['one', 2]] })
      }
      if (url.hostname === 'docs.google.test') return json({ body: { content: [{ paragraph: { elements: [{ textRun: { content: 'Native document' } }] } }] }, documentId: 'doc-1', title: 'Document' })
      throw new Error(`unexpected Google Workspace request ${url}`)
    },
  })
}

test('Google Workspace CLI exposes native guidance and refuses ambient operational configuration', async () => {
  const output: string[] = []
  const writeLine = (line: string) => { output.push(line) }
  expect(await runGoogleWorkspaceCli(['setup', 'guidance'], { writeLine })).toBe(0)
  expect(JSON.parse(output[0] ?? '{}')).toMatchObject({ security: expect.stringContaining('does not discover') })
  output.length = 0
  expect(await runGoogleWorkspaceCli(['gmail', 'labels'], { writeLine })).toBe(2)
  expect(output[0]).toContain('caller-provided')
  output.length = 0
  expect(await runGoogleWorkspaceCli([], { writeLine })).toBe(0)
  expect(output).toEqual([GOOGLE_WORKSPACE_CLI_USAGE])
})

test('Google Workspace CLI maps every documented legacy service action through an explicit native adapter', async () => {
  const output: string[] = []; const requests: URL[] = []
  let adapterPath = ''
  const deps: GoogleWorkspaceCliDependencies = { loadAdapter: p => { adapterPath = p; return { client: nativeCliClient(requests) } }, writeLine: l => { output.push(l) } }
  const adapter = ['--adapter', './fixture.google-workspace.ts']
  const commands = [
    ['gmail', 'search', 'is:unread', '--max', '2'],
    ['gmail', 'get', 'message-1'],
    ['gmail', 'send', '--to', 'recipient@example.test', '--subject', 'Status', '--body', 'Ready', '--cc', 'copy@example.test', '--html', '--thread-id', 'thread-1'],
    ['gmail', 'reply', 'message-1', '--body', 'Thanks', '--from', 'Agent <agent@example.test>'],
    ['gmail', 'labels'],
    ['gmail', 'modify', 'message-1', '--add-labels', 'STARRED', '--remove-labels', 'UNREAD'],
    ['calendar', 'list', '--start', '2026-01-01T00:00:00Z', '--end', '2026-01-02T00:00:00Z', '--max', '2', '--calendar', 'primary'],
    ['calendar', 'create', '--summary', 'Planning', '--start', '2026-01-01T10:00:00Z', '--end', '2026-01-01T11:00:00Z', '--location', 'Office', '--description', 'Review', '--attendees', 'one@example.test,two@example.test', '--calendar', 'primary'],
    ['calendar', 'delete', 'event-1', '--calendar', 'primary'],
    ['drive', 'search', 'quarterly', 'report', '--raw-query', '--max', '2'],
    ['contacts', 'list', '--max', '2'],
    ['sheets', 'get', 'sheet-1', 'Sheet1!A1:B1'],
    ['sheets', 'update', 'sheet-1', 'Sheet1!A1:B1', '--values', '[["one",2]]'],
    ['sheets', 'append', 'sheet-1', 'Sheet1!A:C', '--values', '[["two",3]]'],
    ['docs', 'get', 'doc-1'],
  ]
  for (const cmd of commands) expect(await runGoogleWorkspaceCli([...adapter, ...cmd], deps)).toBe(0)
  expect(adapterPath).toBe('./fixture.google-workspace.ts')
  expect(output).toHaveLength(commands.length)
  expect(JSON.parse(output[0] ?? '[]')).toEqual([])
  expect(JSON.parse(output.at(-1) ?? '{}')).toMatchObject({ body: 'Native document', documentId: 'doc-1' })
  for (const host of ['gmail', 'calendar', 'drive', 'people', 'sheets', 'docs']) {
    expect(requests.some(u => u.hostname === `${host}.google.test`)).toBeTrue()
  }
})

test('Google Workspace CLI setup does not emit OAuth secrets or create implicit storage', async () => {
  let pending: GooglePendingAuthorization | undefined
  let token: GoogleWorkspaceToken | undefined
  const storage: GoogleWorkspaceAuthorizationStorage = {
    loadPendingAuthorization: async () => pending, loadToken: async () => token,
    removePendingAuthorization: async () => { pending = undefined }, removeToken: async () => { token = undefined },
    savePendingAuthorization: async p => { pending = p }, saveToken: async t => { token = t },
  }
  const output: string[] = []; const opened: string[] = []
  const deps: GoogleWorkspaceCliDependencies = {
    browser: { open: async url => { opened.push(url) } },
    fetchImplementation: async input => new URL(String(input)).pathname.endsWith('/token')
      ? json({ access_token: 'fixture-access-token', expires_in: 3_600, refresh_token: 'fixture-refresh-token', scope: 'scope.one' })
      : new Response(null, { status: 200 }),
    oauthConfig: {
      authorizationEndpoint: 'https://accounts.google.test/authorize', clientId: 'fixture-client-id', clientSecret: 'fixture-client-secret',
      redirectUri: 'http://127.0.0.1:4567/callback', scopes: ['scope.one'], tokenEndpoint: 'https://accounts.google.test/token', revocationEndpoint: 'https://accounts.google.test/revoke',
    },
    storage, writeLine: l => { output.push(l) },
  }
  expect(await runGoogleWorkspaceCli(['setup', 'begin', '--open'], deps)).toBe(0)
  expect(opened).toHaveLength(1)
  expect(JSON.parse(output[0] ?? '{}')).toEqual({ authorization_url: opened[0] })
  expect(output[0]).not.toContain('codeVerifier')
  expect(output[0]).not.toContain('state"')
  expect(pending?.state).toBeTruthy()
  expect(await runGoogleWorkspaceCli(['setup', 'complete', `http://127.0.0.1:4567/callback?code=fixture-code&state=${encodeURIComponent(pending?.state ?? '')}`], deps)).toBe(0)
  const completed = output.at(-1) ?? ''
  expect(JSON.parse(completed)).toMatchObject({ status: { state: 'authorized' } })
  expect(completed).not.toContain('fixture-access-token')
  expect(completed).not.toContain('fixture-refresh-token')
  expect(await runGoogleWorkspaceCli(['setup', 'revoke'], deps)).toBe(0)
  expect(JSON.parse(output.at(-1) ?? '{}')).toEqual({ revoked: true })
  expect(token).toBeUndefined()
})
