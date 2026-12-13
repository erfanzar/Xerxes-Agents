// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { mkdir, readdir, rm } from 'node:fs/promises'
import { join } from 'node:path'
import { errorMessage } from '../core/parse.js'
import { DeliveryOutbox } from './outbox.js'

export interface DeliveryTarget { readonly platform: string; readonly recipient?: string }
export type DeliverySender = (platform: string, recipient: string, content: string) => void | Promise<void>
export interface ArchiveOptions { readonly retention?: number }

export class DeliveryError extends Error {
  constructor(readonly archivePath: string, cause: unknown, readonly deliveryId?: string) {
    super(`Output archived but delivery failed: ${errorMessage(cause)}`, { cause })
    this.name = 'DeliveryError'
  }
}
export async function archiveOutput(baseDirectory: string, jobId: string, content: string, now = new Date(), options: ArchiveOptions = {}): Promise<string> {
  const dir = join(baseDirectory, jobId)
  await mkdir(dir, { recursive: true })
  const path = join(dir, `${now.toISOString().replace(/[-:.]/g, '').replace('Z', '')}-${crypto.randomUUID()}.md`)
  await Bun.write(path, content)
  const keep = Math.max(1, Math.floor(options.retention ?? 50))
  const archives = (await readdir(dir)).filter(n => n.endsWith('.md')).sort()
  for (let i = 0; i < archives.length - keep; i += 1) await rm(join(dir, archives[i]!), { force: true })
  return path
}
/** Archive every result and forward it only for a real channel target. */
export async function routeOutput(target: DeliveryTarget, content: string, options: { readonly archiveDirectory: string; readonly jobId: string; readonly retention?: number; readonly sender?: DeliverySender }): Promise<string> {
  const path = await archiveOutput(options.archiveDirectory, options.jobId, content, new Date(), options.retention === undefined ? {} : { retention: options.retention })
  if (target.platform !== 'none' && target.platform !== 'workspace') {
    let deliveryId: string | undefined
    try {
      const outbox = new DeliveryOutbox(join(options.archiveDirectory, 'deliveries.sqlite'))
      deliveryId = outbox.enqueue(options.jobId, target, content, path)
      if (!options.sender) throw new Error('No delivery sender configured')
      await outbox.send(options.jobId, deliveryId, options.sender)
    } catch (error) { throw new DeliveryError(path, error, deliveryId) }
  }
  return path
}
