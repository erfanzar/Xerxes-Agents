// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { access, stat } from 'node:fs/promises'
import { dirname } from 'node:path'
import { openRemote, runCaptured, sshOptions, type RemoteRunner } from '../src/desktop/main/remote.js'
import { verifyRemoteHost } from '../src/desktop/main/remoteHostTrust.js'

const dest = 'worker-host', fp = 'SHA256:' + 'A'.repeat(43)
const prompt = `The authenticity of host '${dest}' can't be established.\nED25519 key fingerprint is ${fp}.\nAre you sure you want to continue connecting (yes/no/[fingerprint])?`
const sig = () => new AbortController().signal
const skipWin = test.skipIf(process.platform === 'win32')

const askpassRun = (text: string, observe: (answer: string, path: string, args: string[]) => void): RemoteRunner => async (binary, args, reqSig, timeout, env) => {
  expect(binary).toBe('ssh')
  if (!env?.SSH_ASKPASS) throw new Error('missing askpass bridge')
  expect(env.SSH_ASKPASS_REQUIRE).toBe('force'); expect(env.LC_ALL).toBe('C')
  expect((await stat(dirname(env.SSH_ASKPASS))).mode & 0o777).toBe(0o700)
  const answer = await runCaptured(env.SSH_ASKPASS, [text], reqSig, timeout, env)
  observe(answer.trim(), env.SSH_ASKPASS, args)
  if (answer.trim() !== 'yes') throw new Error('Host key verification failed.')
  return ''
}

skipWin('trust confirmation is explicit, fail-closed and cleans up its private askpass bridge', async () => {
  let helper = '', dialogs = 0
  const run = askpassRun(prompt, (answer, path, args) => {
    helper = path; expect(answer).toBe('no')
    for (const a of ['StrictHostKeyChecking=ask', 'UpdateHostKeys=no', 'PasswordAuthentication=no', 'ControlMaster=no']) expect(args).toContain(a)
    for (const a of ['StrictHostKeyChecking=no', 'StrictHostKeyChecking=accept-new']) expect(args).not.toContain(a)
  })
  await expect(openRemote({ alias: dest, target: dest, workspacePath: '/srv/project' }, sig(), () => {}, undefined, {
    confirmHostKey: async (target, text) => { dialogs++; expect(target).toBe(dest); expect(text).toBe(prompt); return false },
    run, spawnTunnel: () => { throw new Error('must not open a tunnel without trust') },
  })).rejects.toThrow('Host key verification failed')
  expect(dialogs).toBe(1)
  await expect(access(helper)).rejects.toThrow()
})

skipWin('password prompts and malformed or control-character prompts are never offered as host trust', async () => {
  for (const text of ['Password:', 'Enter passphrase for key:', 'Are you sure you want to continue connecting?', prompt + '\u001b[0m']) {
    let dialogs = 0
    await expect(verifyRemoteHost(dest, sig(), async () => { dialogs++; return true }, askpassRun(text, a => expect(a).toBe('no')), sshOptions)).rejects.toThrow('Host key verification failed')
    expect(dialogs).toBe(0)
  }
}, 30_000) // macOS spends about a second checking each newly written askpass helper before it runs

skipWin('a known host needs no dialog and a changed key is never replaced', async () => {
  let dialogs = 0; const confirm = async () => { dialogs++; return true }
  await verifyRemoteHost(dest, sig(), confirm, async () => '', sshOptions)
  await expect(verifyRemoteHost(dest, sig(), confirm, async () => { throw new Error('REMOTE HOST IDENTIFICATION HAS CHANGED!') }, sshOptions)).rejects.toThrow('HOST IDENTIFICATION HAS CHANGED')
  expect(dialogs).toBe(0)
})

skipWin('cancelling while the host dialog is open aborts the dialog and removes helper files', async () => {
  const ac = new AbortController(); let helper = '', dialogSig: AbortSignal | undefined
  const pending = verifyRemoteHost(dest, ac.signal, async (_t, _x, s) => { dialogSig = s; ac.abort(); return true },
    async (_b, _a, s, timeout, env) => { helper = env!.SSH_ASKPASS!; return runCaptured(helper, [prompt], s, timeout, env) }, sshOptions)
  await expect(pending).rejects.toThrow(/cancel|abort/i)
  expect(dialogSig?.aborted).toBe(true)
  await expect(access(helper)).rejects.toThrow()
})

skipWin('a failed handshake closes a pending trust dialog', async () => {
  let dialogSig: AbortSignal | undefined
  await expect(verifyRemoteHost(dest, sig(), async (_t, _x, s) => { dialogSig = s; return true }, askpassRun(prompt, () => { throw new Error('connection closed') }), sshOptions)).rejects.toThrow('connection closed')
  expect(dialogSig?.aborted).toBe(true)
})
