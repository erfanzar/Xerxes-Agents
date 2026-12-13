// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import type { ScrollBoxRenderable } from '@opentui/core'
import { useKeyboard, useTerminalDimensions } from '@opentui/react'
import { useRef, useState } from 'react'
import { ESC_BACK_HINT, ESC_CLOSE_HINT, fitHints, isAcceptKey } from '../lib/keyHints.js'
import { PAGE_KEY_HINT, isPageDownKey, isPageUpKey } from '../lib/pageKeys.js'
import type { RemoteTaskDecision, RemoteTaskReview } from '../lib/remoteTaskSetup.js'
import type { Theme } from '../theme.js'
import { consumeKey, isPlainKey, stepIndex } from './overlayKit.js'
import { ModalShell } from './pickerChrome.js'
const LIMITS = [[15, 60, 240], [50, 200, 1000], [4096, 16384, 65536], [1, 4, 8]] as const
export function RemoteProviderReview({ value, t, onChoose, onCancel }: { value: RemoteTaskReview; t: Theme; onChoose: (decision: RemoteTaskDecision) => void; onCancel: () => void }) {
  const { width, height } = useTerminalDimensions(), scroll = useRef<ScrollBoxRenderable | null>(null)
  const [profileIndex, setProfileIndex] = useState(-1), [field, setField] = useState(0), [limits, setLimits] = useState([1, 1, 1, 1])
  const [confirm, setConfirm] = useState(false), [providerControlled, setProviderControlled] = useState(false), [error, setError] = useState('')
  const profile = value.profiles[profileIndex], supported = value.profiles.filter(p => p.supported), bundle = value.localBundleSupported === true && supported.length > 1
  const chosen = bundle ? supported : profile ? [profile] : [], needsOutputConsent = chosen.some(p => p.providerControlledOutput), onlyProviderControlled = chosen.length > 0 && chosen.every(p => p.providerControlledOutput)
  const [dur, req, out, conc] = LIMITS.map((a, i) => a[limits[i]!]!) as [number, number, number, number]
  const allowed = value.localBindingSupported && !value.running && profile?.supported && chosen.length <= 32
  const currentRoute = value.localRequirement || `Remote provider: ${value.remoteProfile || 'not configured'}`
  const keepSetup = value.localRequirement ? 'Keep this task’s local-provider requirement. No local access is granted. Choose a local profile to authorize again, or open the task and use /provider to select remote credentials explicitly.' : 'Use the selected task’s existing remote credentials, model and integrations. No local provider access is granted. After connecting, use /provider to configure remote credentials if needed.'
  useKeyboard(k => {
    const paging = isPageUpKey(k) || isPageDownKey(k)
    if (k.eventType === 'release' || (!paging && !isAcceptKey(k) && !['escape', 'tab', 'left', 'right', 'up', 'down', 'home', 'end', 'a', 'c'].includes(k.name))) return
    consumeKey(k)
    if (k.name === 'escape') { if (confirm) { setConfirm(false); setError('') } else onCancel(); return }
    if (paging || k.name === 'home' || k.name === 'end') { if (k.name === 'home' || k.name === 'end') scroll.current?.scrollTo(k.name === 'home' ? 0 : 1_000_000); else scroll.current?.scrollBy((isPageUpKey(k) ? -1 : 1) * Math.max(1, height - 8)); return }
    if (confirm) {
      if (k.name === 'up' || k.name === 'down') { scroll.current?.scrollBy(k.name === 'up' ? -1 : 1); return }
      if (isPlainKey(k, 'c') && needsOutputConsent) { setProviderControlled(v => !v); setError(''); return }
      if (!isPlainKey(k, 'a') || !profile || !allowed) return
      if (needsOutputConsent && !providerControlled) { setError('Press C to explicitly accept provider-controlled output length first.'); return }
      onChoose({ kind: 'local', profile: profile.name, ...(bundle ? { profiles: chosen.map(p => p.name) } : {}), durationMinutes: dur, maxRequests: req, maxOutputTokens: onlyProviderControlled ? null : out, maxConcurrent: conc, consentProviderControlledOutput: providerControlled }); return
    }
    if (k.name === 'tab') { const next = stepIndex(field, k.shift ? -1 : 1, 5, true); setField(next); scroll.current?.scrollChildIntoView(`provider-field-${next}`); return }
    if (isAcceptKey(k)) {
      if (!profile) { onChoose({ kind: 'remote' }); return }
      if (!allowed) { setError(value.running ? 'This task is running. Use its current setup or return after it stops.' : chosen.length > 32 ? 'Share up to 32 configured providers. Reduce the local profile list before retrying.' : profile.setup || 'Local provider binding is unavailable. Update the remote runtime or use remote setup.'); return }
      setConfirm(true); setProviderControlled(false); setError(''); scroll.current?.scrollTo(0); return
    }
    const delta = k.name === 'left' || k.name === 'up' ? -1 : k.name === 'right' || k.name === 'down' ? 1 : 0; if (!delta) return
    scroll.current?.scrollChildIntoView(`provider-field-${field}`); setError('')
    if (field === 0) setProfileIndex(v => Math.max(-1, Math.min(value.profiles.length - 1, v + delta))); else setLimits(v => v.map((n, i) => i === field - 1 ? stepIndex(n, delta, LIMITS[i]!.length, true) : n))
  })
  const fields = [`Provider: ${profile ? `${bundle ? `all ${chosen.length} local providers · start / ` : 'local / '}${profile.name} · ${profileIndex + 1}/${value.profiles.length}` : 'keep current task setup'}`, `Expires: ${dur} minutes after approval`, `Requests: ${req} per provider (includes delegated work)`, `Output: ${out} tokens/request${needsOutputConsent ? '; subscription providers control their own output' : ''}`, `Concurrent requests: ${conc} per provider`]
  const body = profile ? `\nModel: ${profile.model}\nCredential source: ${profile.credentialSource}\nProvider requests and token refresh run on this local workstation. Code and tools run on the remote host. Only this task and its delegated provider work use this setup. Requests send this task's context to the selected provider.\n\nCredentials are not copied. Access stays in memory; closing this SSH window, expiry, revocation or connection loss ends access. Remote history keeps the provider requirement. Reconnect requires a new review; it never switches to remote credentials. Other remote tasks keep their own setup.\n\n${bundle ? `Shared configured models:\n${chosen.map(p => `${p.name} / ${p.model}`).join('\n')}\nOne approval covers these providers for this task and its agents. Switch approved models with /model <model> --provider <profile>. Unlisted models require a new setup review.` : profile.setup}\n${value.profiles.filter(p => !p.supported).map(p => `Unavailable: ${p.name}. ${p.setup}`).join('\n')}` : `\n${keepSetup}`
  return <ModalShell escapeHint={confirm ? 'Esc back' : 'Esc close'} {...(width < 56 ? { headerRight: <></> } : {})} height={height} panelHeight={Math.min(30, height)} panelWidth={Math.min(88, width)} t={t} title={confirm ? (bundle ? 'Authorize SSH setup' : 'Authorize local provider') : 'Choose provider location'} width={width}><box flexDirection="column" flexGrow={1} minHeight={0} paddingX={2}><scrollbox ref={scroll} style={{ flexGrow: 1, minHeight: 0 }}><text fg={t.color.text} wrapMode="word">{`SSH host: ${value.destination}\nRemote workspace: ${value.workspace}\nTask: ${value.sessionId}${value.running ? ' · running' : ''}\n${currentRoute}\nModel: ${value.remoteModel || 'not selected'}\n`}</text>{fields.map((text, i) => <text fg={!confirm && field === i ? t.color.accent : t.color.text} id={`provider-field-${i}`} key={i} wrapMode="word">{`${!confirm && field === i ? '> ' : '  '}${text}`}</text>)}<text fg={t.color.text} wrapMode="word">{body}</text>{value.localRequirement ? <text fg={t.color.warn} wrapMode="word">{`${value.localRequirement}. Choose a local profile to authorize again, or open the task and use /provider to choose remote credentials explicitly.`}</text> : null}{value.inventoryError ? <text fg={t.color.warn} wrapMode="word">{value.inventoryError}</text> : null}{!value.localBindingSupported ? <text fg={t.color.warn} wrapMode="word">Remote runtime does not report local provider binding support.</text> : null}{error ? <text fg={t.color.error} wrapMode="word">{error}</text> : null}</scrollbox><text fg={t.color.muted} flexShrink={0} truncate wrapMode="none">{fitHints([confirm ? ESC_BACK_HINT : ESC_CLOSE_HINT], [PAGE_KEY_HINT], Math.max(10, Math.min(88, width) - 6))}</text>{confirm && needsOutputConsent ? <text fg={t.color.warn} flexShrink={0} wrapMode="word">{`C ${providerControlled ? '[accepted]' : '[not accepted]'} · Allow provider-controlled output without a per-request cap`}</text> : null}<text fg={t.color.accent} flexShrink={0} wrapMode="word">{confirm ? (bundle ? 'A authorize all listed providers for this SSH task' : 'A authorize this local provider scope') : `Tab field · ←→ change · Enter ${profile ? 'review consent' : 'keep current setup'}`}</text></box></ModalShell>
}
