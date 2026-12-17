// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { handsFreeCommand, voiceControl } from '../src/desktop/wake.js'

test('standalone end phrases close the voice overlay, including common recognizer slips', () => {
  for (const phrase of [
    'Close the overlay', 'close the overlay.', 'Close overlay', 'Close the voice overlay', 'Clothes the overlay',
    'Bye', 'bye!', 'Buy.', 'By', 'Goodbye', 'Good bye', 'Bye-bye', 'Okay, bye.', 'Thanks, goodbye Xerxes', 'Bye, thank you',
    'End conversation', 'End the conversation please', 'And the conversation', 'and the call', 'End live voice',
    'Hang up', 'Exit voice', 'Stop the call', 'Leave the call',
  ]) expect([phrase, voiceControl(phrase)]).toEqual([phrase, 'end'])
})

test('standalone mute and unmute phrases', () => {
  for (const phrase of [
    'Mute', 'Mute.', 'Mute yourself', 'Mute your self', 'Moot', 'Can you mute yourself?', 'Mute the microphone',
    'Stop listening', 'Stop listening to me, please', 'Turn off the mic', 'Turn the mic off', 'Go on mute',
  ]) expect([phrase, voiceControl(phrase)]).toEqual([phrase, 'mute'])
  for (const phrase of ['Unmute', 'Un-mute yourself', 'Unmute the mic', 'Start listening', 'Turn the microphone back on'])
    expect([phrase, voiceControl(phrase)]).toEqual([phrase, 'unmute'])
})

test('commands inside longer requests, bare stop words and lookalikes still reach the model', () => {
  for (const phrase of [
    'Mute the notifications', 'Can you mute the TV in the other room?', 'I said mute earlier', 'muted',
    'Please mute the alerts channel and then close the overlay', "Don't close the overlay", 'Why did you say goodbye?',
    'Say goodbye to the team', 'Bye the way, check the logs', 'Buy milk', 'Buy more storage', 'and call Sam',
    'Close the PR', 'Close the file', 'End', 'Close', 'Stop', 'Cancel', 'Stop the timer', 'Stop now',
    'Good morning', 'Thank you', 'Xerxes', 'Hey Artemis', '', '   ',
  ]) expect([phrase, voiceControl(phrase)]).toEqual([phrase, undefined])
})

test('hands-free wake calls share the matcher and keep their background-only words', () => {
  for (const phrase of ['Bye.', 'Close the overlay', 'Hang up', 'Stop', 'Cancel']) expect(handsFreeCommand(phrase)).toBe('end')
  for (const phrase of ['Mute yourself', 'Stop listening', 'Turn off wake word']) expect(handsFreeCommand(phrase)).toBe('mute')
  // A muted hands-free call ends, so a spoken unmute is swallowed, never sent.
  for (const phrase of ['Unmute', 'Xerxes', '']) expect(handsFreeCommand(phrase)).toBe('ignore')
  for (const phrase of ['Mute the notifications', 'Buy milk', 'Stop the timer']) expect(handsFreeCommand(phrase)).toBe('send')
})
