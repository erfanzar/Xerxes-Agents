// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { join } from 'node:path'

import { errorMessage } from '../core/parse.js'
import { PluginSecretStore } from './pluginSecrets.js'

export interface SecretCliIo { readonly readSecret: (prompt: string) => Promise<string>; readonly print: (line: string) => void; readonly error: (line: string) => void }

const USAGE = 'Usage:\n  xerxes plugins secret set <plugin> <NAME>    read the value without echo (or from piped stdin)\n  xerxes plugins secret unset <plugin> <NAME>\n  xerxes plugins secret list <plugin>          names only, never values'

/** Read a line from the terminal with echo off; from stdin when not a TTY. */
export async function readHiddenLine(prompt: string): Promise<string> {
  const { stdin } = process
  if (!stdin.isTTY) return (await new Response(Bun.stdin.stream()).text()).replace(/\r?\n$/, '')
  process.stderr.write(prompt)
  return new Promise<string>((resolve, reject) => {
    let value = ''
    stdin.setRawMode(true); stdin.resume(); stdin.setEncoding('utf8')
    const done = (error?: Error) => { stdin.setRawMode(false); stdin.pause(); stdin.off('data', onData); process.stderr.write('\n'); error ? reject(error) : resolve(value) }
    const onData = (chunk: string) => {
      for (const ch of chunk) {
        if (ch === '\r' || ch === '\n') { done(); return }
        if (ch === '\u0003') { done(new Error('Cancelled')); return }
        value = ch === '\u007f' || ch === '\b' ? value.slice(0, -1) : value + ch
      }
    }
    stdin.on('data', onData)
  })
}

export async function runPluginSecretCli(args: readonly string[], home: string, io: SecretCliIo, store = new PluginSecretStore(join(home, 'plugin-secrets.json'))): Promise<number> {
  const [group, action, plugin, name, ...rest] = args
  if (group !== 'secret' || !action || !plugin || rest.length) { io.error(USAGE); return 2 }
  try {
    if (action === 'list' && name === undefined) {
      const names = await store.names(plugin)
      io.print(names.length ? `Stored secrets of ${plugin} (values are never shown): ${names.join(', ')}` : `${plugin} has no stored secrets.`)
      return 0
    }
    if (!name || (action !== 'unset' && action !== 'set')) { io.error(USAGE); return 2 }
    if (action === 'unset') {
      io.print(await store.unset(plugin, name) ? `Removed secret ${name} of ${plugin}.` : `${plugin} had no stored secret ${name}.`)
      return 0
    }
    const value = await io.readSecret(`Value for ${plugin} ${name} (input hidden): `)
    if (!value) { io.error('No value entered; nothing was stored.'); return 1 }
    await store.set(plugin, name, value)
    io.print(`Stored secret ${name} for ${plugin}. The plugin receives it as context.secrets.${name} if it declares it in permissions.secrets.`)
    return 0
  } catch (error) { io.error(errorMessage(error)); return 1 }
}
