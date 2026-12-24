// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

// Exercise only the two shell functions. No installer entry point, launcher or driver runs.
const source = await Bun.file(new URL('../../scripts/install.sh', import.meta.url)).text()
function shellFunction(name: string): string {
  const body = source.match(new RegExp(`^${name}\\(\\) \\{[^]*?^\\}`, 'm'))?.[0]
  if (!body) throw new Error(`Missing shell function ${name}`)
  return body
}
function simulate(env: Record<string, string>) {
  const script = `set -eu
    uname() { echo Darwin; }
    note() { echo "$*"; }
    ok() { echo "$*"; }
    warn() { echo "$*" >&2; }
    warn_note() { echo "$*" >&2; }
    fake_launcher() {
      echo "called $*"
      echo 'warning: permission pending' >&2
      echo 'last diagnostic'
      return "$RESULT"
    }
    ${shellFunction('is_off')}
    ${shellFunction('ensure_cua_driver').replace('"$BIN_DIRECTORY/xerxes"', 'fake_launcher')}
    ensure_cua_driver
    echo continued`
  const result = Bun.spawnSync(['/bin/sh', '-c', script], { env: { PATH: '/usr/bin:/bin', RESULT: '0', ...env } })
  expect(result.exitCode).toBe(0)
  expect(result.stdout.toString()).toContain('continued')
  return { out: result.stdout.toString(), err: result.stderr.toString() }
}

test.skipIf(process.platform === 'win32')('CuaDriver shell honors opt-outs and explicitly configured paths', () => {
  for (const env of [
    { XERXES_COMPUTER_USE: ' oFf ' }, { XERXES_COMPUTER_USE: '0' },
    { XERXES_CUA_DRIVER: '/custom/driver' }, { XERXES_CUA_DRIVER: '' },
    { XERXES_SKIP_COMPANION_INSTALL: '1' }, { XERXES_AUTO_INSTALL_COMPANIONS: 'No' },
    { XERXES_AUTO_INSTALL_CUA_DRIVER: 'false' },
  ]) {
    const { out, err } = simulate(env)
    expect(out).toContain('skipping CuaDriver')
    expect(out + err).not.toContain('called')
  }
})

test.skipIf(process.platform === 'win32')('CuaDriver shell keeps all diagnostics and never infers readiness from exit status', () => {
  for (const RESULT of ['0', '1']) {
    const { out, err } = simulate({ RESULT })
    expect(out).toContain('called install --cua-driver')
    expect(out).toContain('last diagnostic')
    expect(err).toContain('warning: permission pending')
    expect(out + err).not.toContain('CuaDriver ready')
    if (RESULT === '1') expect(err).toContain('did not install')
  }
})
