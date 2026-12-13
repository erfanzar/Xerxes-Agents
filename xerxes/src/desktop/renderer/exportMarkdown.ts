// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Pure offline session transcript → Markdown exporter. */

import { isPlainObject, str } from '../../client/wireSchema.js'
import { transcriptContent } from './transcriptContent.js'

export interface ExportSession {
  readonly id?: unknown; readonly title?: unknown; readonly model?: unknown; readonly cwd?: unknown
  readonly messages?: unknown; readonly transcript?: unknown; readonly tool_executions?: unknown; readonly thinking_content?: unknown
}

const asText = (v: unknown): string => str(v) ?? ''
const codeBlock = (t: string): string => { const f = t.includes('```') ? '````' : '```'; return `${f}\n${t}\n${f}` }
const thinkBlock = (t: string): string => `**Thinking**\n\n> ${t.trim().replace(/\n/g, '\n> ')}`

function argSummary(inputs: unknown): string {
  if (isPlainObject(inputs)) {
    const cmd = inputs.cmd ?? inputs.command
    if (Array.isArray(cmd)) return cmd.map(String).join(' ')
    for (const k of ['cmd', 'command', 'file_path', 'path', 'pattern', 'query', 'url', 'skill']) {
      if (typeof inputs[k] === 'string' && (inputs[k] as string).trim()) return inputs[k] as string
    }
  }
  const json = JSON.stringify(inputs ?? {})
  return json.length > 160 ? `${json.slice(0, 157)}…` : json
}

function toolLine(exec: Record<string, unknown>): string {
  const pieces = [`**\`${asText(exec.name) || 'tool'}\`** \`${argSummary(exec.inputs ?? exec.arguments)}\``]
  if (typeof exec.durationMs === 'number') pieces.push(`_( ${(exec.durationMs / 1000).toFixed(1)}s )_`)
  const err = asText(exec.error)
  if (err) pieces.push(`⚠️ ${err}`)
  return `- ${pieces.join(' — ')}`
}

export function sessionToMarkdown(session: ExportSession, exportedAt = new Date()): string {
  const id = asText(session.id)
  const title = asText(session.title) || (id ? `Session ${id}` : 'Session')
  const meta = [
    `Exported from Xerxes · ${exportedAt.toISOString().slice(0, 16).replace('T', ' ')}`,
    id && `session \`${id}\``, asText(session.model) && `model \`${asText(session.model)}\``, asText(session.cwd) && `cwd \`${asText(session.cwd)}\``,
  ].filter(Boolean).join(' · ')
  const out: string[] = [`# ${title}`, `> ${meta}`]
  const stored = session.transcript ?? session.messages
  const messages = Array.isArray(stored) ? stored : []
  const executions = Array.isArray(session.tool_executions) ? session.tool_executions : []
  const thinking = Array.isArray(session.thinking_content) ? session.thinking_content : []
  let execIdx = 0, asstIdx = 0

  for (const msg of messages) {
    if (!isPlainObject(msg)) continue
    const role = asText(msg.role)
    if (role === 'tool') {
      const exec = executions[execIdx++]
      if (!isPlainObject(exec)) continue
      out.push(toolLine(exec))
      const res = asText(msg.content)
      if (res.trim()) out.push(codeBlock(res))
      continue
    }
    if (role === 'system') continue
    const turnThink = role === 'assistant' ? asText(thinking[asstIdx++]) : ''
    if (turnThink.trim()) out.push(thinkBlock(turnThink))
    const content = transcriptContent(msg)
    if (typeof content === 'string') { if (content.trim()) out.push(`${role === 'user' ? '## You' : '## Agent'}\n\n${content}`); continue }
    if (!Array.isArray(content)) continue
    const userParts: string[] = []
    for (const part of content) {
      if (!isPlainObject(part)) continue
      if (part.type === 'tool_use') { out.push(toolLine({ name: part.name, inputs: part.input ?? part.arguments })); continue }
      if (part.type === 'tool_result') { const res = asText(part.content); if (res.trim()) out.push(codeBlock(res)); continue }
      const th = asText(part.think) || asText(part.thinking), tx = asText(part.text)
      if (th.trim()) out.push(thinkBlock(th))
      if (tx.trim()) { if (role === 'user') userParts.push(tx); else out.push(`## Agent\n\n${tx}`) }
    }
    if (userParts.length) out.push(`## You\n\n${userParts.join('\n')}`)
  }
  return `${out.join('\n\n')}\n`
}
