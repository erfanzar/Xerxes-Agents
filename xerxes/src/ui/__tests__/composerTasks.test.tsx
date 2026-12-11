/** @jsxImportSource @opentui/react */
// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { testRender } from '@opentui/react/test-utils'
import { act } from 'react'
import { afterEach, expect, test } from 'vitest'
import { ComposerTaskSummary } from '../opentui/appLayout.js'
import { BRAILLE_SPINNER_FRAMES } from '../lib/liveness.js'
import { $uiState } from '../app/uiStore.js'
import { patchTurnState, resetTurnState } from '../app/turnStore.js'
afterEach(()=>{resetTurnState();$uiState.set({...$uiState.get(),busy:false,info:null})})
for(const width of [42,100,160])test(`task context is absent when empty and stays above input at ${width} columns`,async()=>{
 resetTurnState();$uiState.set({...$uiState.get(),busy:false,info:null})
 const screen=await testRender(<box flexDirection="column" height="100%"><box flexGrow={1}><text>Transcript</text></box><ComposerTaskSummary/><text>Prompt input</text></box>,{width,height:22})
 try{
  await screen.flush();expect(screen.captureCharFrame()).not.toContain('Tasks');expect(screen.captureCharFrame()).not.toContain('Goal')
  act(()=>{$uiState.set({...$uiState.get(),info:{goal:'Review the project',goal_phase:'active'} as never})})
  await screen.flush();let frame=screen.captureCharFrame();expect(frame).toContain('Goal');expect(frame).not.toContain('0/0');expect(frame.indexOf('Review the project')).toBeLessThan(frame.indexOf('Prompt input'))
  act(()=>patchTurnState({todos:[{id:'one',content:'Read instructions',status:'completed'},{id:'two',content:'Inspect dependencies',status:'in_progress'},{id:'three',content:'Run verification',status:'pending'}]}))
  await screen.flush();frame=screen.captureCharFrame();expect(frame).toContain('Tasks 1/3');expect(frame).toContain('✓ Read instructions');expect(frame).toContain('Inspect dependencies');expect(frame).toContain('○ Run verification')
  // While idle, an unfinished in_progress todo renders a calm static ○ (never a stuck spinning Braille glyph).
  expect(frame).toContain('○ Inspect dependencies')
  expect(BRAILLE_SPINNER_FRAMES.some(glyph => frame.includes(glyph))).toBe(false)
  // While live, the active in_progress todo uses the animated Braille spinner.
  act(()=>{$uiState.set({...$uiState.get(),busy:true})})
  await screen.flush();frame=screen.captureCharFrame()
  expect(BRAILLE_SPINNER_FRAMES.some(glyph => frame.includes(glyph))).toBe(true)
  act(()=>{patchTurnState({todos:[]});$uiState.set({...$uiState.get(),busy:false,info:null})})
  await screen.flush();frame=screen.captureCharFrame();expect(frame).not.toContain('Tasks');expect(frame).not.toContain('Goal');expect(frame).toContain('Prompt input')
 }finally{act(()=>screen.renderer.destroy())}
})
