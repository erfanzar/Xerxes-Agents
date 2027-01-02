// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ReactElement } from 'react'

import { plural } from '../../client/format.js'
import type { Block } from '../../client/sessionFold.js'
import { toolBaseName, toolFamily } from '../../client/taskTypes.js'
import { Markdown } from './Markdown.js'
import { Icon, useCopyText } from './Sheet.js'
import { ToolRow } from './ToolRow.js'
import type { ToolView } from './toolView.js'

type ToolBlock = Extract<Block, { kind: 'tool' }>
export const TOOL_GROUP_MIN = 2
export const toolViewOf = ({ name, summary, state, args, output, diff, durationMs }: ToolBlock): ToolView => ({ name, summary, state, args, output, diff, durationMs })
export const blockKey = (block: Block): string => (block.kind === 'tool' ? `tool:${block.callId}` : block.id)

function AssistantBlock({ text, streaming }: { readonly text: string; readonly streaming: boolean }): ReactElement {
  const [copied, copy] = useCopyText(text)
  return (
    <>
      <p className={streaming ? 'block-who' : 'block-who is-self'}><span className="msg-avatar" aria-hidden="true" /><span>Xerxes</span>{streaming ? <span className="block-meta"> · writing…</span> : null}</p>
      <Markdown text={text} className="block-md" />
      {streaming ? <span className="stream-caret" aria-hidden="true" /> : null}
      {!streaming && text.trim() !== '' ? (
        <div className="block-foot">
          <button type="button" className="btn btn-quiet block-copy" aria-label={copied ? 'Copied reply' : 'Copy reply'} onClick={copy}>
            {copied ? <Icon d="M3.2 8.4l3.1 3.1 6.5-6.8" size={14} strokeWidth={1.8} roundJoin /> : <Icon d="M10.5 5.5V4a1.5 1.5 0 0 0-1.5-1.5H4A1.5 1.5 0 0 0 2.5 4v5A1.5 1.5 0 0 0 4 10.5h1.5" size={14} strokeWidth={1.5} roundJoin><rect x="5.5" y="5.5" width="7.5" height="7.5" rx="1.5" /></Icon>}
            <span className="visually-hidden">{copied ? 'Copied' : 'Copy'}</span>
          </button>
        </div>
      ) : null}
    </>
  )
}

function BlockView({ block }: { block: Block }): ReactElement {
  switch (block.kind) {
    case 'user': {
      const urls = block.imageUrls ?? [], unshown = Math.max(0, block.images - urls.length)
      return (
        <>
          <p className={block.steer || block.author !== undefined ? 'block-who' : 'block-who is-self'}>{block.steer ? 'Steer' : 'You'}{block.author === undefined ? '' : ` · ${block.author}`}</p>
          {urls.length > 0 ? <div className="block-images" aria-label="Attached images">{urls.map((url, i) => <a key={i} href={url} target="_blank" rel="noreferrer" className="block-image-link" title="Open image"><img src={url} alt={`Attached image ${i + 1}`} loading="lazy" /></a>)}</div> : null}
          {block.text ? <p className="block-text">{block.text}</p> : null}
          {unshown > 0 ? <p className="block-meta">{plural(unshown, 'image')} attached</p> : null}
        </>
      )
    }
    case 'assistant': return <AssistantBlock text={block.text} streaming={block.streaming} />
    case 'thinking': return <details className="fold"><summary>{block.streaming ? 'Thinking…' : 'Thought it through'}</summary><p className="block-text block-dim">{block.text}</p></details>
    case 'tool': return <ToolRow tool={toolViewOf(block)} />
    case 'notice': return <p className={`block-notice${block.error ? ' is-error' : ''}`}>{block.text}</p>
  }
}

type GroupKind = 'run' | 'check' | 'read' | 'edit' | 'search' | 'web' | 'agents' | 'plan' | 'other'
const GROUP_ORDER: readonly GroupKind[] = ['run', 'check', 'edit', 'read', 'search', 'web', 'agents', 'plan', 'other']
const COMMAND_HELPERS = new Set(['check_command', 'kill_command', 'pty_open', 'pty_write', 'pty_close', 'pty_list'])
const GROUP_FMT: Readonly<Record<GroupKind, (n: number) => string>> = {
  run: n => `ran ${plural(n, 'command')}`, check: n => plural(n, 'command check'), edit: n => `edited ${plural(n, 'file')}`,
  read: n => `read ${plural(n, 'file')}`, search: n => plural(n, 'search', 'searches'), web: n => plural(n, 'web fetch', 'web fetches'),
  agents: n => plural(n, 'agent step'), plan: n => plural(n, 'plan update'), other: n => `used ${plural(n, 'tool')}`,
}

export function groupLabel(tools: readonly ToolBlock[]): string {
  const counts = new Map<GroupKind, number>()
  for (const tool of tools) {
    const fam = toolFamily(tool.name)
    const kind: GroupKind = fam === 'command' ? (COMMAND_HELPERS.has(toolBaseName(tool.name)) ? 'check' : 'run') : fam === 'wait' ? 'agents' : fam
    counts.set(kind, (counts.get(kind) ?? 0) + 1)
  }
  const text = GROUP_ORDER.filter(k => counts.has(k)).map(k => GROUP_FMT[k](counts.get(k)!)).join(', ')
  return text.charAt(0).toUpperCase() + text.slice(1)
}

export function BlockList({ blocks, prefix }: { blocks: readonly Block[]; prefix: string }): ReactElement | null {
  if (blocks.length === 0) return null
  const rows: (Block | ToolBlock[])[] = []
  let run: ToolBlock[] = []
  const flush = (): void => { if (run.length >= TOOL_GROUP_MIN) rows.push(run); else rows.push(...run); run = [] }
  for (const b of blocks) { if (b.kind === 'tool') run.push(b); else { flush(); rows.push(b) } }
  flush()
  return (
    <ol className="blocks" aria-label="Conversation">
      {rows.map(row => {
        if ('kind' in row) return <li key={`${prefix}:${blockKey(row)}`} data-block-id={blockKey(row)} className={`block block-${row.kind}`}><BlockView block={row} /></li>
        const failed = row.filter(t => t.state === 'error').length, running = row.some(t => t.state === 'working')
        return (
          <li key={`${prefix}:group:${row[0]!.callId}`} data-block-id={`group:${row[0]!.callId}`} className="block block-tools">
            <details className="fold tool-group">
              <summary><span>{groupLabel(row)}{running ? <span className="tool-state tool-working"> · running</span> : null}{failed > 0 ? <span className="tool-state tool-error"> · {failed} failed</span> : null}</span></summary>
              <ol className="tool-rows" aria-label="Tool steps">{row.map(t => <li key={t.callId} data-block-id={blockKey(t)}><ToolRow tool={toolViewOf(t)} /></li>)}</ol>
            </details>
          </li>
        )
      })}
    </ol>
  )
}
