// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { constants } from 'node:fs'
import { lstat, mkdir, open, unlink } from 'node:fs/promises'
import { join, resolve } from 'node:path'
import { isMissing, isOwned, isPrivateFile, writePrivateJson } from './appStore.js'
import { SlackTransportError, type SlackIdentity } from './types.js'
import { identity, record, userToken } from './wire.js'

const MAX_RECORD_BYTES = 2048

export class SlackCredentialStore {
  readonly #stateDir: string; readonly #directory: string
  constructor(stateDir: string) {
    if (!stateDir || stateDir.includes('\0')) throw new SlackTransportError('invalid_request')
    this.#stateDir = resolve(stateDir); this.#directory = join(this.#stateDir, 'slack-credentials')
  }
  async #path(account: SlackIdentity, create: boolean): Promise<string | undefined> {
    if (create) await mkdir(this.#stateDir, { recursive: true, mode: 0o700 })
    try {
      const state = await lstat(this.#stateDir)
      if (!state.isDirectory() || !isOwned(state) || (state.mode & 0o022) !== 0) throw new SlackTransportError('storage_error')
      if (create) await mkdir(this.#directory, { recursive: true, mode: 0o700 })
      const dir = await lstat(this.#directory)
      if (!dir.isDirectory() || !isOwned(dir) || (dir.mode & 0o777) !== 0o700) throw new SlackTransportError('storage_error')
      return join(this.#directory, `${account.teamId}-${account.userId}.json`)
    } catch (error) { if (!create && isMissing(error)) return undefined; throw error }
  }
  async load(input: SlackIdentity): Promise<string | undefined> {
    const account = identity(input)
    try {
      const path = await this.#path(account, false); if (!path) return undefined
      let file
      try { file = await open(path, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK) }
      catch (error) { if (isMissing(error)) return undefined; throw error }
      try {
        const info = await file.stat()
        if (!isPrivateFile(info) || info.size < 1 || info.size > MAX_RECORD_BYTES) throw new SlackTransportError('storage_error')
        const bytes = Buffer.alloc(info.size + 1), { bytesRead } = await file.read(bytes, 0, bytes.length, 0)
        if (bytesRead !== info.size) throw new SlackTransportError('storage_error')
        const data = record(JSON.parse(bytes.toString('utf8', 0, bytesRead)))
        if (data?.version !== 1 || data.teamId !== account.teamId || data.userId !== account.userId || !userToken(data.token)) throw new SlackTransportError('storage_error')
        return data.token
      } finally { await file.close() }
    } catch { throw new SlackTransportError('storage_error') }
  }
  async save(input: SlackIdentity, token: string, signal?: AbortSignal): Promise<void> {
    const account = identity(input); if (!userToken(token)) throw new SlackTransportError('invalid_request')
    let committed = false
    try {
      const path = await this.#path(account, true); if (!path) throw new SlackTransportError('storage_error')
      try { if (!isPrivateFile(await lstat(path))) throw new SlackTransportError('storage_error') } catch (error) { if (!isMissing(error)) throw error }
      committed = await writePrivateJson(this.#directory, path, { version: 1, ...account, token }, '', signal)
    } catch { throw new SlackTransportError('storage_error') }
    if (!committed) throw new SlackTransportError('aborted')
  }
  async remove(input: SlackIdentity): Promise<void> {
    const account = identity(input)
    try { const path = await this.#path(account, false); if (path) await unlink(path) }
    catch (error) { if (!isMissing(error)) throw new SlackTransportError('storage_error') }
  }
}
