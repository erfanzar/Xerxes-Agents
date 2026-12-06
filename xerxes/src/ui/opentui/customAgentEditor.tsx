// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { useKeyboard, useTerminalDimensions } from '@opentui/react'
import type { ScrollBoxRenderable, TextareaRenderable } from '@opentui/core'
import { useEffect, useRef, useState } from 'react'
import { useOptionalGateway } from '../app/gatewayContext.js'
import type { Theme } from '../theme.js'
import { isAcceptKey } from '../lib/keyHints.js'
import { isPageDownKey, isPageUpKey, PAGE_KEY_HINT } from '../lib/pageKeys.js'
import { useDiscardGuard } from './settingsFormLayout.js'
import { Box, Text } from './primitives.js'
import { DialogEmpty, FullScreenCanvasShell, KeyboardFooter, type KeyboardHint } from './dialogChrome.js'
import { overlayPanelSize } from './overlayLayout.js'

type Row = { id: string; description: string; error?: string }
type Draft = { id: string; content: string; revision: string | null }
export function CustomAgentEditor({ t, onClose }: { t: Theme; onClose: () => void }) {
  const gateway = useOptionalGateway()
  const terminal = useTerminalDimensions()
  const size = overlayPanelSize(terminal, { maxWidth: 120, minWidth: 32, maxHeight: 34 })
  const [rows, setRows] = useState<Row[]>([])
  const [selected, setSelected] = useState(0)
  const [draft, setDraft] = useState<Draft | null>(null)
  const [generating, setGenerating] = useState(false)
  const [description, setDescription] = useState('')
  const [loading, setLoading] = useState(true)
  const [refresh, setRefresh] = useState(0)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const input = useRef<TextareaRenderable | null>(null)
  const details = useRef<ScrollBoxRenderable | null>(null)
  const alive = useRef(true)
  const discard = useDiscardGuard()
  useEffect(() => { alive.current = true; return () => { alive.current = false } }, [])
  useEffect(() => {
    let current = true
    if (!gateway) { setError('Connect to a daemon to edit agents.'); setLoading(false); return }
    setLoading(true)
    void gateway.rpc('agentPreset.projectList', {}).then(result => {
      if (!current) return
      if (!result?.ok || !Array.isArray(result.agents)) throw new Error(String(result?.error || 'Could not load agents'))
      const agents = result.agents.map((value: unknown): Row => {
        if (!value || typeof value !== 'object' || !('id' in value) || typeof value.id !== 'string' || !('description' in value) || typeof value.description !== 'string') throw new Error('Invalid custom agent record')
        return { id: value.id, description: value.description, ...('error' in value && typeof value.error === 'string' ? { error: value.error } : {}) }
      })
      setRows(agents); setSelected(value => Math.min(value, Math.max(0, agents.length - 1)))
    }).catch(failure => { if (current) setError(String(failure)) }).finally(() => { if (current) setLoading(false) })
    return () => { current = false }
  }, [gateway, refresh])
  useEffect(() => { if (draft) input.current?.setText(draft.content) }, [draft?.id])
  useEffect(() => { details.current?.scrollTo(0) }, [selected])
  const edit = async () => {
    if (!gateway || !rows[selected]) return
    setBusy(true); setError('')
    try {
      const result = await gateway.rpc('agentPreset.projectRead', { id: rows[selected]!.id })
      if (!result?.ok || typeof result.content !== 'string' || typeof result.revision !== 'string') throw new Error(String(result?.error || 'Could not read agent'))
      if (alive.current) setDraft({ id: rows[selected]!.id, content: result.content, revision: result.revision })
    } catch (failure) { if (alive.current) setError(String(failure)) }
    finally { if (alive.current) setBusy(false) }
  }
  const save = async () => {
    if (!gateway || !draft) return
    setBusy(true); setError('')
    const content = input.current?.plainText ?? draft.content
    const id = draft.revision === null ? '' : draft.id
    try {
      const result = await gateway.rpc('agentPreset.projectWrite', { id, content, revision: draft.revision })
      if (!result?.ok) throw new Error(String(result?.error || 'Could not save agent'))
      if (alive.current) { setDraft(null); setRefresh(value => value + 1) }
    } catch (failure) { if (alive.current) setError(String(failure)) }
    finally { if (alive.current) setBusy(false) }
  }
  const beginNew = () => { if (busy) return;  setError(''); setDraft({ id: 'new-agent', revision: null, content: '---\nname: new-agent\ndescription: Describe when to delegate to this specialist.\n---\nYou are a specialist. Describe your instructions here.\n' })  }
  const beginGenerate = () => { if (!busy) { setError(''); setGenerating(true) } }
  const generate = async () => {
    if (!gateway || busy) return
    const text = input.current?.plainText ?? description
    setDescription(text)
    if (!text.trim()) { setError('Describe the specialist you want to create.'); return }
    setBusy(true); setError('')
    try {
      const result = await gateway.rpc('agentPreset.projectGenerate', { description: text })
      if (!result?.ok || typeof result.id !== 'string' || typeof result.content !== 'string') throw new Error(String(result?.error || 'Could not generate agent'))
      if (alive.current) { setGenerating(false); setDraft({ id: result.id, content: result.content, revision: null }) }
    } catch (failure) { if (alive.current) setError(String(failure)) }
    finally { if (alive.current) setBusy(false) }
  }
  useKeyboard(key => {
    if (key.eventType === 'release' || discard.handles(key)) return
    if (key.name === 'escape') { key.preventDefault(); key.stopPropagation(); if (!busy) {
      const text = input.current?.plainText
      discard.request(generating ? Boolean(text || description) : !!draft && (draft.revision === null || (text ?? draft.content) !== draft.content), () => { setError(''); if (generating) { setDescription(''); setGenerating(false) } else if (draft) setDraft(null); else onClose() })
    }; return }
    if (generating) {
      if (key.ctrl && key.name === 'g') { key.preventDefault(); key.stopPropagation(); void generate() }
      return
    }
    if (draft) {
      if (key.ctrl && key.name === 's') { key.preventDefault(); key.stopPropagation(); if (!busy) void save() }
      return
    }
    const paging = isPageUpKey(key) || isPageDownKey(key)
    if (!paging && !isAcceptKey(key) && !['g', 'n', 'up', 'down'].includes(key.name)) return
    key.preventDefault(); key.stopPropagation()
    if (busy) return
    if (paging) { details.current?.scrollBy(isPageUpKey(key) ? -5 : 5); return }
    if (key.name === 'up') setSelected(value => Math.max(0, value - 1))
    else if (key.name === 'down') setSelected(value => Math.min(Math.max(0, rows.length - 1), value + 1))
    else if (isAcceptKey(key)) void edit()
    else if (key.name === 'g') beginGenerate()
    else beginNew()
  })
  const wide = size.width >= 80
  const count = Math.max(1, size.height - (wide ? 12 : 18))
  const start = Math.max(0, selected - count + 1)
  const active = rows[selected]
  const footerWidth = Math.max(12, terminal.width - (terminal.width >= 60 ? 4 : 2))
  const browseHints: KeyboardHint[] = [
    { key: '↑/↓', label: 'select' },
    { key: 'Enter', label: 'edit' },
    { key: PAGE_KEY_HINT.replace(' page', ''), label: 'page' },
    { key: 'Esc', label: 'close' }
  ]
  const draftHints: KeyboardHint[] = [
    { key: 'Ctrl+S', label: 'save' },
    { key: 'Esc', label: 'back' }
  ]
  return (
    <FullScreenCanvasShell
      footer={
        discard.prompt ? (
          <Text color={t.color.warn} wrap="wrap">{discard.prompt}</Text>
        ) : busy ? (
          <Text color={t.color.accent}>{generating ? 'Generating draft with your current model…' : 'Saving / loading…'}</Text>
        ) : generating ? (
          <KeyboardFooter
            hints={[
              { key: 'Ctrl+G', label: 'generate' },
              { key: 'Esc', label: 'back' }
            ]}
            padX={0}
            t={t}
            width={footerWidth}
          />
        ) : draft ? undefined : (
          <Box flexDirection="column" width="100%">
            <Box flexDirection="row" gap={2}>
              <Box onMouseDown={beginGenerate}><Text bold color={t.color.accent}>G Generate</Text></Box>
              <Box onMouseDown={beginNew}><Text color={t.color.text}>N New blank</Text></Box>
            </Box>
            <KeyboardFooter hints={browseHints} padX={0} t={t} width={footerWidth} />
          </Box>
        )
      }
      keyboardHints={!discard.prompt && !busy && !generating && draft ? draftHints : undefined}
      subtitle={generating ? 'Describe the job. Your current model writes the first draft.' : draft ? 'Review the instructions before saving.' : `${rows.length} specialists · this project`}
      t={t}
      title={generating ? 'Generate a specialist' : draft ? `Edit agent · ${draft.id}` : 'Custom agents'}
    >
      {error ? <Text color={t.color.warn} wrap="wrap">{error}</Text> : null}
      {generating ? <Box flexGrow={1} minHeight={0} flexDirection="column">
        <Text color={t.color.accent}>WHAT SHOULD THIS AGENT DO?</Text>
        <Text color={t.ds.secondary} wrap="wrap">Example: A JAX reviewer who finds sharding mistakes, checks shapes, and proposes focused regression tests.</Text>
        <textarea key="description" ref={input} flexGrow={1} minHeight={1} focused={!busy} initialValue={description} focusedBackgroundColor={t.color.overlayBg} focusedTextColor={t.color.text} />
        <Text color={t.ds.secondary} wrap="wrap">Generated instructions open for review. Files are saved only with Ctrl+S.</Text>
      </Box> : draft ? <textarea key={draft.id} ref={input} flexGrow={1} minHeight={1} focused={!busy} initialValue={draft.content} focusedBackgroundColor={t.color.overlayBg} focusedTextColor={t.color.text} /> : loading ? <Box flexGrow={1}><Text color={t.ds.secondary}>Loading specialists…</Text></Box> : rows.length ? <Box flexDirection={wide ? 'row' : 'column'} flexGrow={1} minHeight={0}>
        <Box width={wide ? 34 : '100%'} flexDirection="column" paddingRight={wide ? 2 : 0} minHeight={0}>
          <Text color={t.ds.secondary}>SPECIALISTS · {selected + 1}/{rows.length}</Text>
          {rows.slice(start, start + count).map((row, index) => <Box key={row.id} onMouseDown={() => setSelected(start + index)}>
            <Text bold={start + index === selected} color={start + index === selected ? t.ds.strong : t.color.text} wrap="truncate-end">{start + index === selected ? '> ' : '  '}{row.id}{row.error ? ' !' : ''}</Text>
          </Box>)}
        </Box>
        <Box
          {...(wide ? { borderColor: t.ds.divider, borderSides: ['left' as const], paddingLeft: 2 } : { borderColor: t.ds.divider, borderSides: ['top' as const], marginTop: 1, paddingTop: 1 })}
          flexDirection="column"
          flexGrow={1}
          minWidth={0}
          minHeight={0}
        >
          <Text color={t.color.accent} bold>{active?.id}</Text>
          <scrollbox ref={details} flexGrow={1} minHeight={1}>
            <Text color={t.ds.secondary}>WHEN TO DELEGATE</Text>
            <Text color={active?.error ? t.color.warn : t.color.text} wrap="wrap">{active?.error || active?.description || 'No description yet. Press Enter to add one.'}</Text>
            <Text color={t.ds.secondary} wrap="wrap">{`
.xerxes/agents/${active?.id}.md`}</Text>
          </scrollbox>
        </Box>
      </Box> : <DialogEmpty t={t} title={error ? 'Could not load agents.' : 'No custom agents.'} description="Give a specialist a role, instructions and tools." action="Press N to create one." onAction={beginNew} symbol="○" />}
    </FullScreenCanvasShell>
  )
}
