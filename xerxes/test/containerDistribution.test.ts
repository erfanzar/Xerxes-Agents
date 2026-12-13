// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { join, resolve } from 'node:path'

import { expect, test } from 'bun:test'

const ROOT = resolve(import.meta.dir, '../..')
const readText = (rel: string) => Bun.file(join(ROOT, rel)).text()

test('Compose keeps the daemon authenticated and loopback-only', async () => {
  const compose = await readText('docker-compose.yml')
  expect(compose).toContain('XERXES_DAEMON_TOKEN: "${XERXES_DAEMON_TOKEN:?')
  expect(compose).toContain('"127.0.0.1:11996:11996"')
  expect(compose).not.toContain('- "11996:11996"')
})

test('the container account can match a Linux bind-mount owner without root', async () => {
  const [dockerfile, compose] = await Promise.all([readText('Dockerfile'), readText('docker-compose.yml')])
  for (const s of ['ARG XERXES_UID=1000', 'usermod --login xerxes --uid "$XERXES_UID"', 'USER xerxes', '/workspace']) expect(dockerfile).toContain(s)
  expect(compose).toContain('XERXES_UID: "${XERXES_UID:-1000}"')
})

test('the production image keeps the built-in agent profiles beside the bundled CLI', async () => {
  const dockerfile = await readText('Dockerfile')
  expect(dockerfile).toContain('/app/xerxes/dist/default ./xerxes/dist/default')
  expect(dockerfile).toContain('/app/xerxes/dist/skills ./xerxes/dist/skills')
})

test('the production image installs only the locked OpenTUI runtime graph', async () => {
  const [dockerfile, rt, src] = await Promise.all([
    readText('Dockerfile'), Bun.file(join(ROOT, 'packaging/runtime/package.json')).json(), Bun.file(join(ROOT, 'xerxes/package.json')).json(),
  ])
  const rtDeps = rt.dependencies as Record<string, string>, srcDeps = src.dependencies as Record<string, string>
  expect(dockerfile).toContain('COPY packaging/runtime/package.json packaging/runtime/bun.lock ./')
  expect(dockerfile).not.toContain('COPY --from=build /app/xerxes/package.json')
  expect(dockerfile).toContain('COPY xerxes/package.json xerxes/package.json')
  expect(Object.keys(rtDeps)).toEqual(['@opentui/core', '@opentui/react', 'react'])
  for (const k of ['@opentui/core', '@opentui/react', 'react'] as const) expect(rtDeps[k]).toBe(srcDeps[k])
  expect(rt.version).toBe(src.version)
  expect(rt.devDependencies).toBeUndefined()
})

test('CI validates container workspace writes with authenticated Compose config', async () => {
  const wf = await readText('.github/workflows/bun-ci.yml')
  for (const s of ['XERXES_DAEMON_TOKEN=ci-compose-config-only docker compose config', '--build-arg XERXES_UID="$(id -u)"', 'test -w /workspace', '.xerxes-write-probe']) {
    expect(wf).toContain(s)
  }
})
