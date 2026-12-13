// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { patchOverlayState } from '../../overlayStore.js'
import {
  loadSuperagentConfig, loadSuperagentDots, loadSuperagentInbox, loadSuperagentJobs,
  loadSuperagentMemoryAndSchedules, openSuperagent, runSuperagentSlashCommand, selectSuperagentDot,
  sendToSuperagent, setSuperagentNotice, setSuperagentPane, setSuperagentPicker, switchSuperagentMode
} from '../../../superagent/superagentSession.js'
import type { SlashCommand } from '../types.js'

type Pane = Parameters<typeof setSuperagentPane>[0]
const PANE_ROUTES: Record<string, [Pane, (() => unknown)?]> = {
  agents: ['agents', loadSuperagentDots], dots: ['agents', loadSuperagentDots], jobs: ['jobs', loadSuperagentJobs],
  memory: ['memory', loadSuperagentMemoryAndSchedules], schedules: ['memory', loadSuperagentMemoryAndSchedules],
  watches: ['memory', loadSuperagentMemoryAndSchedules], inbox: ['inbox', loadSuperagentInbox],
  briefing: ['chat', () => runSuperagentSlashCommand('/briefing')], fleet: ['fleet']
}

function openPane(pane: Pane, after?: () => unknown): void {
  setSuperagentPicker(null); setSuperagentPane(pane); patchOverlayState({ superagent: true })
  void openSuperagent().then(() => { if (after) void after() })
}

export const superagentCommands: SlashCommand[] = [
  {
    name: 'superagent', aliases: ['sa', 'god'], group: 'session',
    help: 'open XERXES superagent cockpit [agents|dots|inbox|watches|briefing|jobs|memory|fleet|model|effort|local|hub|message]',
    usage: '/superagent [agents|dots|agent <name|main>|inbox|watches|briefing|jobs|memory|fleet|model|effort|local|hub|message]',
    run: arg => {
      const trimmed = arg.trim(), space = trimmed.search(/\s/)
      const head = (space === -1 ? trimmed : trimmed.slice(0, space)).toLowerCase()
      const rest = space === -1 ? '' : trimmed.slice(space + 1).trim()
      if (head === 'local' || head === 'hub') {
        setSuperagentPane('chat'); setSuperagentPicker(null); setSuperagentNotice(undefined)
        patchOverlayState({ superagent: true }); void switchSuperagentMode(head); return
      }
      if (head === 'model' || head === 'effort' || head === 'reasoning') {
        setSuperagentPane('chat'); setSuperagentNotice(undefined)
        head === 'model' ? setSuperagentPicker('model', rest) : setSuperagentPicker(rest ? null : 'effort')
        patchOverlayState({ superagent: true })
        void openSuperagent().then(async () => {
          await loadSuperagentConfig()
          if (head !== 'model' && rest) await runSuperagentSlashCommand(`/${head} ${rest}`)
        })
        return
      }
      if (head === 'autopilot' || head === 'safety' || head === 'help') return openPane('chat', () => runSuperagentSlashCommand(`/${trimmed}`))
      if (head === 'agent') return openPane(rest ? 'chat' : 'agents', rest ? () => selectSuperagentDot(rest) : loadSuperagentDots)
      const route = PANE_ROUTES[head]
      if (route) return openPane(route[0], route[1])
      const message = head === 'chat' && !rest ? '' : trimmed
      openPane('chat', message ? () => sendToSuperagent(message) : undefined)
    }
  }
]
