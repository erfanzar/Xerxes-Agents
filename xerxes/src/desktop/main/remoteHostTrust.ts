// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { rm, writeFile } from 'node:fs/promises'
import { createServer, type Socket } from 'node:net'
import { join } from 'node:path'
import type { RemoteRunner } from './remote.js'
import { mkdtempSafe } from './safeTmp.js'

export type ConfirmRemoteHostKey = (target: string, prompt: string, signal: AbortSignal) => Promise<boolean>
export const freshSshOptions = ['-S', 'none', '-o', 'ControlMaster=no', '-o', 'ForkAfterAuthentication=no']

/** OpenSSH owns key lookup, changed-key rejection and persistence; we only answer first-trust prompts. */
export async function verifyRemoteHost(
  destination: string, signal: AbortSignal, confirm: ConfirmRemoteHostKey, run: RemoteRunner, strictOptions: readonly string[],
): Promise<void> {
  signal.throwIfAborted()
  if (process.platform === 'win32') { await run('ssh', [...strictOptions, '-T', '--', destination, 'true'], signal, 20000); return }
  const promptController = new AbortController(), promptSignal = AbortSignal.any([signal, promptController.signal])
  const directory = await mkdtempSafe('xt-'), socketPath = join(directory, 'trust.sock')
  const helper = join(directory, 'askpass.cjs'), executable = join(directory, 'askpass')
  const sockets = new Set<Socket>()
  let asked = false, promptFailure: unknown
  const server = createServer(socket => {
    sockets.add(socket); socket.on('close', () => sockets.delete(socket)); socket.on('error', () => {})
    let input = ''
    socket.on('data', chunk => {
      input += chunk.toString()
      if (input.length > 8192) { socket.destroy(); return }
      const nl = input.indexOf('\n')
      if (nl < 0) return
      socket.removeAllListeners('data')
      let prompt: unknown
      try { prompt = JSON.parse(input.slice(0, nl)) } catch { socket.end('no\n'); return }
      if (asked || signal.aborted || typeof prompt !== 'string' || prompt.length > 8192 || /[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]/.test(prompt)
        || !prompt.includes('Are you sure you want to continue connecting') || !/SHA256:[A-Za-z0-9+/=]+/.test(prompt)) {
        socket.end('no\n'); return
      }
      asked = true
      void Promise.resolve().then(() => confirm(destination, prompt, promptSignal)).then(
        ok => { if (!socket.destroyed) socket.end(ok && !signal.aborted ? 'yes\n' : 'no\n') },
        err => { promptFailure = err; if (!socket.destroyed) socket.end('no\n') },
      )
    })
  })
  const abort = () => { for (const s of sockets) s.destroy() }
  const quote = (v: string) => "'" + v.replaceAll("'", "'\\''") + "'"
  try {
    await writeFile(helper,
      `const {connect}=require('node:net');const s=connect(${JSON.stringify(socketPath)});let a='';`
      + `s.setTimeout(120000,()=>s.destroy());s.on('connect',()=>s.write(JSON.stringify(process.argv[2]||'')+'\\n'));`
      + `s.on('data',c=>{a+=c;if(a.length>16)s.destroy();});s.on('end',()=>process.stdout.write(a==='yes\\n'?'yes\\n':'no\\n'));s.on('error',()=>{process.exitCode=1;});\n`,
      { mode: 0o600 })
    await writeFile(executable, `#!/bin/sh\nELECTRON_RUN_AS_NODE=1 exec ${quote(process.execPath)} ${quote(helper)} "$@"\n`, { mode: 0o700 })
    await new Promise<void>((res, rej) => { server.once('error', rej); server.listen(socketPath, () => { server.removeListener('error', rej); res() }) })
    signal.addEventListener('abort', abort, { once: true }); signal.throwIfAborted()
    try {
      await run('ssh', [
        '-o', 'BatchMode=no', '-o', 'StrictHostKeyChecking=ask', '-o', 'UpdateHostKeys=no',
        '-o', 'PasswordAuthentication=no', '-o', 'KbdInteractiveAuthentication=no', ...strictOptions, '-T', '--', destination, 'true',
      ], signal, 120000, { ...process.env, LC_ALL: 'C', SSH_ASKPASS: executable, SSH_ASKPASS_REQUIRE: 'force', DISPLAY: 'xerxes:0' })
    } catch (error) { if (promptFailure) throw promptFailure; throw error }
  } finally {
    promptController.abort(); signal.removeEventListener('abort', abort)
    for (const s of sockets) s.destroy()
    if (server.listening) await new Promise<void>(res => server.close(() => res()))
    await rm(directory, { recursive: true, force: true })
  }
}
