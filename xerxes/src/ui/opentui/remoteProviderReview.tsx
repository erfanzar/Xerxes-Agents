// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import type { ScrollBoxRenderable } from '@opentui/core'
import { useKeyboard, useTerminalDimensions } from '@opentui/react'
import { useRef, useState } from 'react'
import { ESC_BACK_HINT, ESC_CLOSE_HINT, fitHints, isAcceptKey } from '../lib/keyHints.js'
import { isPageDownKey, isPageUpKey, PAGE_KEY_HINT } from '../lib/pageKeys.js'
import { isPlainLetter } from './settingsFormLayout.js'
import type { RemoteTaskDecision, RemoteTaskReview } from '../lib/remoteTaskSetup.js'
import type { Theme } from '../theme.js'
import { ModalShell } from './pickerChrome.js'

const durations = [15, 60, 240] as const
const requests = [50, 200, 1000] as const
const outputs = [4096, 16384, 65536] as const
const concurrent = [1, 4, 8] as const

export function RemoteProviderReview({value, t, onChoose, onCancel}: {
  value: RemoteTaskReview; t: Theme; onChoose: (decision: RemoteTaskDecision) => void; onCancel: () => void
}) {
  const {width, height} = useTerminalDimensions()
  const [profileIndex, setProfileIndex] = useState(-1)
  const [field, setField] = useState(0)
  const [duration, setDuration] = useState(1)
  const [request, setRequest] = useState(1)
  const [output, setOutput] = useState(1)
  const [concurrency, setConcurrency] = useState(1)
  const [confirm, setConfirm] = useState(false)
  const [providerControlled, setProviderControlled] = useState(false)
  const [error, setError] = useState('')
  const scroll = useRef<ScrollBoxRenderable | null>(null)
  const profile = value.profiles[profileIndex]
  const supported = value.profiles.filter(p => p.supported)
  const bundle = value.localBundleSupported === true && supported.length > 1
  const chosen = bundle ? supported : profile ? [profile] : []
  const needsOutputConsent = chosen.some(p => p.providerControlledOutput)
  const onlyProviderControlled = chosen.length > 0 && chosen.every(p => p.providerControlledOutput)
  const currentRoute = value.localRequirement || `Remote provider: ${value.remoteProfile || 'not configured'}`
  const keepSetup = value.localRequirement
    ? 'Keep this task’s local-provider requirement. No local access is granted. Choose a local profile to authorize again, or open the task and use /provider to select remote credentials explicitly.'
    : 'Use the selected task’s existing remote credentials, model and integrations. No local provider access is granted. After connecting, use /provider to configure remote credentials if needed.'
  const allowed = value.localBindingSupported && !value.running && profile?.supported && chosen.length <= 32
  useKeyboard(key => {
    const paging = isPageUpKey(key) || isPageDownKey(key)
    if (key.eventType === 'release' || (!paging && !isAcceptKey(key) && !['escape', 'tab', 'left', 'right', 'up', 'down', 'home', 'end', 'a', 'c'].includes(key.name))) return
    key.preventDefault(); key.stopPropagation()
    if (key.name === 'escape') { if (confirm) {setConfirm(false);setError('')} else onCancel(); return }
    if (paging || key.name === 'home' || key.name === 'end') {
      if (key.name === 'home') scroll.current?.scrollTo(0)
      else if (key.name === 'end') scroll.current?.scrollTo(1_000_000)
      else scroll.current?.scrollBy((isPageUpKey(key) ? -1 : 1) * Math.max(1, height - 8))
      return
    }
    if (confirm) {
      if (key.name === 'up' || key.name === 'down') {scroll.current?.scrollBy(key.name === 'up' ? -1 : 1);return}
      if (isPlainLetter(key, 'c') && needsOutputConsent) {setProviderControlled(v => !v);setError('');return}
      if (!isPlainLetter(key, 'a') || !profile || !allowed) return
      if (needsOutputConsent && !providerControlled) {setError('Press C to explicitly accept provider-controlled output length first.');return}
      onChoose({kind:'local',profile:profile.name,...(bundle ? {profiles:chosen.map(p => p.name)} : {}),durationMinutes:durations[duration]!,maxRequests:requests[request]!,
        maxOutputTokens:onlyProviderControlled ? null : outputs[output]!,maxConcurrent:concurrent[concurrency]!,consentProviderControlledOutput:providerControlled})
      return
    }
    if (key.name === 'tab') {const next = (field + (key.shift ? 4 : 1)) % 5; setField(next); scroll.current?.scrollChildIntoView(`provider-field-${next}`); return}
    if (isAcceptKey(key)) {
      if (!profile) {onChoose({kind:'remote'});return}
      if (!allowed) {setError(value.running ? 'This task is running. Use its current setup or return after it stops.' : chosen.length > 32 ? 'Share up to 32 configured providers. Reduce the local profile list before retrying.' : profile.setup || 'Local provider binding is unavailable. Update the remote runtime or use remote setup.');return}
      setConfirm(true);setProviderControlled(false);setError('');scroll.current?.scrollTo(0);return
    }
    const delta = key.name === 'left' || key.name === 'up' ? -1 : key.name === 'right' || key.name === 'down' ? 1 : 0
    if (!delta) return
    scroll.current?.scrollChildIntoView(`provider-field-${field}`)
    setError('')
    if (field === 0) setProfileIndex(v => Math.max(-1, Math.min(value.profiles.length - 1, v + delta)))
    else if (field === 1) setDuration(v => (v + delta + durations.length) % durations.length)
    else if (field === 2) setRequest(v => (v + delta + requests.length) % requests.length)
    else if (field === 3) setOutput(v => (v + delta + outputs.length) % outputs.length)
    else setConcurrency(v => (v + delta + concurrent.length) % concurrent.length)
  })
  const fields = [
    `Provider: ${profile ? (bundle ? 'all ' + chosen.length + ' local providers · start / ' : 'local / ') + profile.name + ' · ' + (profileIndex + 1) + '/' + value.profiles.length : 'keep current task setup'}`,
    `Expires: ${durations[duration]} minutes after approval`,
    `Requests: ${requests[request]} per provider (includes delegated work)`,
    `Output: ${outputs[output]} tokens/request${needsOutputConsent ? '; subscription providers control their own output' : ''}`,
    `Concurrent requests: ${concurrent[concurrency]} per provider`,
  ]
  return <ModalShell t={t} headerRight={width < 56 ? <></> : undefined} escapeHint={confirm ? 'Esc back' : 'Esc close'} title={confirm ? (bundle ? 'Authorize SSH setup' : 'Authorize local provider') : 'Choose provider location'} width={width} height={height} panelWidth={Math.min(88,width)} panelHeight={Math.min(30,height)}>
    <box flexDirection="column" flexGrow={1} minHeight={0} paddingX={2}>
      <scrollbox ref={scroll} style={{flexGrow:1,minHeight:0}}>
        <text fg={t.color.text} wrapMode="word">{`SSH host: ${value.destination}\nRemote workspace: ${value.workspace}\nTask: ${value.sessionId}${value.running ? ' · running' : ''}\n${currentRoute}\nModel: ${value.remoteModel || 'not selected'}\n`}</text>
        {fields.map((text,i) => <text key={i} id={`provider-field-${i}`} fg={!confirm && field === i ? t.color.accent : t.color.text} wrapMode="word">{`${!confirm && field === i ? '> ' : '  '}${text}`}</text>)}
        <text fg={t.color.text} wrapMode="word">{profile ? `\nModel: ${profile.model}\nCredential source: ${profile.credentialSource}\nProvider requests and token refresh run on this local workstation. Code and tools run on the remote host. Only this task and its delegated provider work use this setup. Requests send this task's context to the selected provider.\n\nCredentials are not copied. Access stays in memory; closing this SSH window, expiry, revocation or connection loss ends access. Remote history keeps the provider requirement. Reconnect requires a new review; it never switches to remote credentials. Other remote tasks keep their own setup.\n\n${bundle ? 'Shared configured models:\n' + chosen.map(p => p.name + ' / ' + p.model).join('\n') + '\nOne approval covers these providers for this task and its agents. Switch approved models with /model <model> --provider <profile>. Unlisted models require a new setup review.' : profile.setup}\n${value.profiles.filter(p => !p.supported).map(p => 'Unavailable: ' + p.name + '. ' + p.setup).join('\n')}` : '\n' + keepSetup}</text>
        {value.localRequirement ? <text fg={t.color.warn} wrapMode="word">{value.localRequirement + '. Choose a local profile to authorize again, or open the task and use /provider to choose remote credentials explicitly.'}</text> : null}
        {value.inventoryError ? <text fg={t.color.warn} wrapMode="word">{value.inventoryError}</text> : null}
        {!value.localBindingSupported ? <text fg={t.color.warn} wrapMode="word">Remote runtime does not report local provider binding support.</text> : null}
        {error ? <text fg={t.color.error} wrapMode="word">{error}</text> : null}
      </scrollbox>
      <text flexShrink={0} fg={t.color.muted} truncate wrapMode="none">{fitHints([confirm ? ESC_BACK_HINT : ESC_CLOSE_HINT], [PAGE_KEY_HINT], Math.max(10, Math.min(88, width) - 6))}</text>
      {confirm && needsOutputConsent ? <text flexShrink={0} fg={t.color.warn} wrapMode="word">{`C ${providerControlled ? '[accepted]' : '[not accepted]'} · Allow provider-controlled output without a per-request cap`}</text> : null}
      <text flexShrink={0} fg={t.color.accent} wrapMode="word">{confirm ? bundle ? 'A authorize all listed providers for this SSH task' : 'A authorize this local provider scope' : 'Tab field · ←→ change · Enter ' + (profile ? 'review consent' : 'keep current setup')}</text>
    </box>
  </ModalShell>
}
