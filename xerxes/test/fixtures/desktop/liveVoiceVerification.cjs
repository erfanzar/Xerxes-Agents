// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

// bun xerxes/scripts/previewDesktop.ts --verify-live-voice
const { app, BrowserWindow } = require('electron')
const { writeFileSync } = require('node:fs')
const assert = require('node:assert/strict')
const root = process.env.XERXES_QA_ROOT
const wait = ms => new Promise(resolve => setTimeout(resolve, ms))
let wc
const run = code => wc.executeJavaScript(code, true)
async function until(code) {
  for (let i = 0; i < 80; i++) { if (await run(code)) return; await wait(60) }
  throw Error('Timed out waiting for ' + code)
}
async function capture(name) {
  wc.invalidate()
  await wait(400)
  writeFileSync(root + '/' + name + '.png', (await wc.capturePage(undefined, { stayHidden: true, stayAwake: true })).toPNG())
}
async function click(selector) {
  const pos = await run(`(() => {
    const el = document.querySelector(${JSON.stringify(selector)})
    const r = el.getBoundingClientRect()
    const x = Math.round(r.x + r.width / 2), y = Math.round(r.y + r.height / 2)
    if (!el.contains(document.elementFromPoint(x, y))) throw Error('Obstructed ' + el.outerHTML)
    return { x, y }
  })()`)
  for (const type of ['mouseMove', 'mouseDown', 'mouseUp']) wc.sendInputEvent({ type, ...pos, button: 'left', clickCount: 1 })
  await wait(140)
}
function key(keyCode) {
  wc.sendInputEvent({ type: 'keyDown', keyCode })
  if (keyCode === 'Enter') wc.sendInputEvent({ type: 'char', keyCode: '\r' })
  wc.sendInputEvent({ type: 'keyUp', keyCode })
}
async function checkComposer(selector, text) {
  await click(selector)
  await wc.insertText(text)
  await until(`document.activeElement?.value === ${JSON.stringify(text)}`)
  await wait(300)
  assert.ok(await run(`!!document.querySelector('.live-voice--corner') && !document.querySelector('.voice-surface') && window.hangups === 1`))
  const boxes = await run(`[document.querySelector('.live-voice'),document.activeElement.closest('.composer-wrap')].map(e=>e.getBoundingClientRect().toJSON())`)
  const [orb, prompt] = boxes
  console.log('Orb and composer', boxes)
  assert.ok(orb.width <= 100 && orb.height <= 100 && orb.top > 0)
  assert.ok(orb.bottom <= prompt.top || orb.left >= prompt.right)
  assert.ok(await run('innerWidth - ' + orb.right + ' < 30'))
}
async function verify() {
  require(root + '/main.cjs')
  await app.whenReady()
  const win = BrowserWindow.getAllWindows()[0]
  wc = win.webContents
  wc.setAudioMuted(true)
  wc.on('console-message', event => console.log(event.message))
  await until(`!!document.querySelector('button[title="XERXES Superagent"]')`)
  await run(`
    window.hangups = 0
    window.sentVoice = []
    window.listeners = new Set()
    window.xerxes.onSuperagentEvent = listener => { window.listeners.add(listener); return () => window.listeners.delete(listener) }
    window.card = state => window.listeners.forEach(f => f({type:'superagent_event',payload:{kind:'confirmation',confirmation:{id:'confirm',tool:'task.start',summary:'Check the desktop build',state}}}))
    window.addEventListener('fixture-hangup', () => window.hangups++)
    const call = window.xerxes.call
    window.xerxes.call = async (method, args) => {
      if (method === 'superagent.open') return {
        ok: true, live_voice: true, config: { profile: 'local', model: 'opus' }, confirmations: [],
        messages: [{ id: 'one', role: 'user', text: 'What are we working on?', at: new Date().toISOString() },
          { id: 'two', role: 'xerxes', text: 'I’m checking whether drafts survive a reconnect.', at: new Date().toISOString() }],
      }
      if (method === 'superagent.send') {
        window.sentVoice.push(args)
        return {ok:true, accepted:true, message_id:args.message_id}
      }
      return call(method, args)
    }
    window.xerxes.voice = async action => {
      if (action === 'call-view') return true
      if (action === 'call-prepare' && window.failSetup) throw Error('Offline')
      return {}
    }
    window.xerxes.superagentCall = window.xerxes.call
    true
  `)
  await click('button[title="XERXES Superagent"]')
  await until(`!!document.querySelector('button[title="Start live voice"]')`)
  await click('#supervisor-input')
  await wc.insertText('Which checks are still running?')
  await run(`window.draft = document.querySelector('#supervisor-input'); window.conversation = document.querySelector('.supervisor__stream'); true`)
  await click('button[title="Start live voice"]')
  await until(`!!document.querySelector('.voice-stage [data-voice-orb]')`)
  assert.ok(await run(`draft.isConnected && conversation.isConnected && !draft.checkVisibility({checkVisibilityCSS:true}) && !conversation.checkVisibility({checkVisibilityCSS:true})`))
  assert.ok(await run(`document.querySelector('.voice-stage canvas').clientWidth >= 224 && document.querySelector('.supervisor__bar').checkVisibility({checkVisibilityCSS:true})`))
  await click('.voice-stage__mute')
  await until(`!!document.querySelector('[aria-label="Unmute microphone"]')`)
  await click('.voice-stage__mute')
  await run(`window.card('pending')`)
  await until(`document.querySelector('.voice-surface__requests')?.innerText.includes('Confirm')`)
  await capture('voice-wide')
  await run(`window.card('cancelled')`)
  key('Escape')
  await until(`window.hangups === 1 && !document.querySelector('.voice-surface')`)
  assert.ok(await run(`draft.isConnected && draft.value === 'Which checks are still running?' && draft.checkVisibility({checkVisibilityCSS:true}) && conversation.checkVisibility({checkVisibilityCSS:true})`))
  await click('button[title="Start live voice"]')
  await until(`!!document.querySelector('.voice-stage')`)
  await click('[aria-label="Back to conversation"]')
  await until("!document.querySelector('#supervisor-input')")
  wc.send('fixture', 'Live voice chat')
  await until("document.body.innerText.includes('Check the reconnect behavior')")
  await wait(400)
  win.setSize(620, 680)
  await wait(600)
  const prompt = '.chat__composer-host textarea'
  await checkComposer(prompt, 'Keep my draft here while we talk.')
  await run("window.dispatchEvent(new Event('fixture-speech'))")
  await until('window.sentVoice.length === 1')
  const [msg] = await run('window.sentVoice')
  assert.equal(msg.source, 'voice')
  assert.equal(msg.text, 'Check the build.')
  assert.equal(msg.dot_id, undefined)
  await wait(400)
  await capture('voice-narrow')
  await run(`window.scroller = [...document.querySelectorAll('.chat *')].find(el => el.scrollHeight > el.clientHeight + 200 && ['auto','scroll'].includes(getComputedStyle(el).overflowY)); true`)
  const top = await run('window.scroller.scrollTop')
  wc.sendInputEvent({ type: 'mouseWheel', x: 310, y: 300, deltaY: top > 0 ? 240 : -240, deltaX: 0 })
  await until('window.scroller.scrollTop !== ' + top)
  await wc.insertText('\nAnother line'.repeat(16))
  await until(`document.querySelector('.live-voice').getBoundingClientRect().bottom <= document.querySelector('.chat__composer-host .composer-wrap').getBoundingClientRect().top`)
  win.setSize(1440, 900)
  await until("innerWidth === 1440 && document.querySelector('.live-voice').getBoundingClientRect().bottom === innerHeight - 12")
  await click('.live-voice--corner')
  await until(`!!document.querySelector('.voice-stage')`)
  await run("document.querySelector('.live-voice__end').focus()")
  assert.ok(await run("document.activeElement.matches('.live-voice__end')"))
  assert.equal(await run("getComputedStyle(document.activeElement).opacity"), '1')
  key('Enter')
  await until("!document.querySelector('[data-voice-orb]') && window.hangups === 2")
  await click('[aria-label="Back to conversation"]')
  await click('button[title="Start live voice in this chat"]')
  await until(`!!document.querySelector('.chat__body > .voice-surface .voice-stage')`)
  wc.send('fixture', 'Live voice permission')
  await until(`document.querySelector('.voice-surface [role="alertdialog"]')?.checkVisibility({checkVisibilityCSS:true})`)
  await click('.live-voice__end')
  await until(`window.hangups === 3 && !document.querySelector('.voice-surface')`)
  assert.ok(await run(`document.querySelector('.chat__composer-host textarea').value.startsWith('Keep my draft here')`))
  await click('button[title="XERXES Superagent"]')
  await run('window.failSetup = true')
  await click('button[title="Start live voice"]')
  await until("document.querySelector('.live-voice [role=alert]')?.innerText.includes('models')")
  assert.ok(await run(`(() => {
    const r = document.querySelector('.live-voice').getBoundingClientRect()
    return r.top >= 0 && r.bottom < document.querySelector('#supervisor-input').getBoundingClientRect().top
  })()`))
  await click('.live-voice--setup button')
  await until("!document.querySelector('.live-voice')")
  console.log('PASS', root)
}
verify().then(() => app.exit(0), async error => {
  console.error(error)
  if (wc) { await capture('failure'); console.error((await run('document.body.innerText')).slice(-1000)) }
  app.exit(1)
})
