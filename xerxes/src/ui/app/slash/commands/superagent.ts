// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { patchOverlayState } from '../../overlayStore.js'
import {
  loadSuperagentConfig,
  loadSuperagentDots,
  loadSuperagentInbox,
  loadSuperagentJobs,
  loadSuperagentMemoryAndSchedules,
  openSuperagent,
  runSuperagentSlashCommand,
  selectSuperagentDot,
  sendToSuperagent,
  setSuperagentNotice,
  setSuperagentPane,
  setSuperagentPicker,
  switchSuperagentMode
} from '../../../superagent/superagentSession.js'
import type { SlashCommand } from '../types.js'

export const superagentCommands: SlashCommand[] = [
  {
    name: 'superagent',
    aliases: ['sa', 'god'],
    group: 'session',
    help: 'open XERXES superagent cockpit [agents|dots|inbox|watches|briefing|jobs|memory|fleet|model|effort|local|hub|message]',
    usage: '/superagent [agents|dots|agent <name|main>|inbox|watches|briefing|jobs|memory|fleet|model|effort|local|hub|message]',
    run: arg => {
      const trimmed = arg.trim()
      const space = trimmed.search(/\s/)
      const head = (space === -1 ? trimmed : trimmed.slice(0, space)).toLowerCase()
      const rest = space === -1 ? '' : trimmed.slice(space + 1).trim()

      if (head === 'local' || head === 'hub') {
        setSuperagentPane('chat')
        setSuperagentPicker(null)
        setSuperagentNotice(undefined)
        patchOverlayState({ superagent: true })
        void switchSuperagentMode(head)
        return
      }

      if (head === 'model') {
        setSuperagentPane('chat')
        setSuperagentNotice(undefined)
        setSuperagentPicker('model', rest)
        patchOverlayState({ superagent: true })
        void openSuperagent().then(() => void loadSuperagentConfig())
        return
      }
      if (head === 'effort' || head === 'reasoning') {
        setSuperagentPane('chat')
        setSuperagentNotice(undefined)
        if (!rest) setSuperagentPicker('effort')
        else setSuperagentPicker(null)
        patchOverlayState({ superagent: true })
        void openSuperagent().then(async () => {
          await loadSuperagentConfig()
          if (rest) {
            await runSuperagentSlashCommand(`/${head} ${rest}`)
          }
        })
        return
      }
      if (head === 'autopilot' || head === 'safety' || head === 'help') {
        setSuperagentPane('chat')
        setSuperagentPicker(null)
        patchOverlayState({ superagent: true })
        void openSuperagent().then(() => void runSuperagentSlashCommand(`/${trimmed}`))
        return
      }
      if (head === 'agents' || head === 'dots') {
        setSuperagentPicker(null)
        setSuperagentPane('agents')
        patchOverlayState({ superagent: true })
        void openSuperagent().then(() => void loadSuperagentDots())
        return
      }
      if (head === 'agent') {
        setSuperagentPicker(null)
        if (!rest) {
          setSuperagentPane('agents')
          patchOverlayState({ superagent: true })
          void openSuperagent().then(() => void loadSuperagentDots())
        } else {
          setSuperagentPane('chat')
          patchOverlayState({ superagent: true })
          void openSuperagent().then(() => void selectSuperagentDot(rest))
        }
        return
      }
      if (head === 'jobs') {
        setSuperagentPicker(null)
        setSuperagentPane('jobs')
        patchOverlayState({ superagent: true })
        void openSuperagent().then(() => void loadSuperagentJobs())
        return
      }
      if (head === 'memory' || head === 'schedules' || head === 'watches') {
        setSuperagentPicker(null)
        setSuperagentPane('memory')
        patchOverlayState({ superagent: true })
        void openSuperagent().then(() => void loadSuperagentMemoryAndSchedules())
        return
      }
      if (head === 'inbox') {
        setSuperagentPicker(null)
        setSuperagentPane('inbox')
        patchOverlayState({ superagent: true })
        void openSuperagent().then(() => void loadSuperagentInbox())
        return
      }
      if (head === 'briefing') {
        setSuperagentPicker(null)
        setSuperagentPane('chat')
        patchOverlayState({ superagent: true })
        void openSuperagent().then(() => void runSuperagentSlashCommand('/briefing'))
        return
      }
      if (head === 'fleet') {
        setSuperagentPicker(null)
        setSuperagentPane('fleet')
        patchOverlayState({ superagent: true })
        void openSuperagent()
        return
      }

      setSuperagentPicker(null)
      setSuperagentPane('chat')
      patchOverlayState({ superagent: true })
      const message = head === 'chat' && !rest ? '' : trimmed
      void openSuperagent().then(() => {
        if (message) void sendToSuperagent(message)
      })
    }
  }
]
