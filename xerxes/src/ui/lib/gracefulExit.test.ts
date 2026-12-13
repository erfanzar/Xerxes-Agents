// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { pathToFileURL } from 'node:url'
import { expect, it } from 'vitest'

const moduleUrl = pathToFileURL(new URL('./gracefulExit.ts', import.meta.url).pathname).href

it.concurrent.each([
  ['uncaughtException', `queueMicrotask(() => { throw new Error('fatal exception') })`],
  ['unhandledRejection', `void Promise.reject(new Error('fatal rejection'))`],
])('cleans up and exits after an %s', async (scope, trigger) => {
  const script = `import { setupGracefulExit } from ${JSON.stringify(moduleUrl)}; setupGracefulExit({ failsafeMs: 250, cleanups: [() => process.stderr.write('cleanup\\n')], onError: s => process.stderr.write(s + '\\n') }); ${trigger}; setTimeout(() => {}, 150);`
  const child = Bun.spawn([process.execPath, '--eval', script], { stderr: 'pipe', stdout: 'pipe' })
  const [exitCode, stderr, stdout] = await Promise.all([child.exited, new Response(child.stderr).text(), new Response(child.stdout).text()])
  expect(exitCode).toBe(1); expect(stderr).toContain(scope); expect(stderr).toContain('cleanup'); expect(stdout).toBe('')
})
