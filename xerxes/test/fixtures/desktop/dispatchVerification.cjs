// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

const assert = require('node:assert/strict')
const { writeFile } = require('node:fs/promises')
const { join } = require('node:path')
const { app, BrowserWindow } = require('electron')

const out = process.env.XERXES_QA_ROOT
const style = process.env.XERXES_QA_STYLE || 'vibes'
const wait = ms => new Promise(resolve => setTimeout(resolve, ms))
const frames = []
let win
const run = source => win.webContents.executeJavaScript(source, true)
const shown = selector => `Array.from(document.querySelectorAll(${JSON.stringify(selector)})).find(el => el.checkVisibility())`
const button = label => `Array.from(document.querySelectorAll('button')).find(el => el.checkVisibility() && (el.getAttribute('aria-label') || el.textContent.trim()) === ${JSON.stringify(label)})`
const key = (keyCode, modifiers = []) => {
  win.webContents.sendInputEvent({ type: 'keyDown', keyCode, modifiers })
  win.webContents.sendInputEvent({ type: 'keyUp', keyCode, modifiers })
}
const escape = () => key('Escape')

async function until(expression) {
  for (let i = 0; i < 80; i++) {
    if (await run(`Boolean(${expression})`)) return
    await wait(50)
  }
  throw new Error(`Not found: ${expression}\n${(await run('document.body.innerText')).slice(0, 900)}`)
}

async function click(expression) {
  await until(expression)
  await run(`(${expression}).click()`)
}

async function frame(name, marker, { screenshot = true } = {}) {
  await until(shown(marker))
  const item = await run(`(() => {
    const node = ${shown(marker)}
    const rect = node.getBoundingClientRect()
    return { theme: document.documentElement.dataset.theme, style: document.documentElement.dataset.style, width: innerWidth, height: innerHeight,
      documentWidth: document.documentElement.scrollWidth, heading: node.querySelector('h1,h2')?.textContent ?? null,
      rect: { x: rect.x, y: rect.y, width: rect.width, height: rect.height, right: rect.right, bottom: rect.bottom } }
  })()`)
  frames.push({ name, ...item })
  assert.equal(item.style, style, `${name}: unexpected renderer style`)
  assert.ok(item.documentWidth <= item.width, `${name}: horizontal document overflow`)
  if (await run(`(${shown(marker)}).matches('[role="dialog"], [role="menu"], .action-dialog, .t3-mpop')`)) {
    assert.ok(item.rect.x >= -1 && item.rect.y >= -1 && item.rect.right <= item.width + 1 && item.rect.bottom <= item.height + 1, `${name}: overlay extends outside the viewport: ${JSON.stringify(item.rect)}`)
  }
  if (screenshot) await writeFile(join(out, `${name}.png`), (await win.webContents.capturePage()).toPNG())
}

// Opt-in geometry matrix, independent of the existing screenshot/interaction run.
async function verifyScale() {
  win.webContents.send('fixture', 'Welcome')
  await until(shown('.welcome__next'))
  for (const [width, height] of [[1200, 820], [720, 700]]) {
    win.setContentSize(width, height)
    for (const percent of [90, 100, 110, 125, 150, 175]) {
      const factor = percent / 100
      // The fixture omits the native preload bridge. Match webFrame.setZoomFactor
      // on its WebContents and mirror applyUiScale's native-chrome inset variable.
      win.webContents.setZoomFactor(factor)
      await run(`document.documentElement.style.setProperty('--ui-zoom', '${factor}')`)
      await until(`Math.abs(innerWidth * ${factor} - ${width}) <= 2 && Math.abs(innerHeight * ${factor} - ${height}) <= 2`)
      assert.ok(Math.abs(win.webContents.getZoomFactor() - factor) < 0.0001)
      for (const [name, selector, open, parts] of [
        ['settings', '[role="dialog"][aria-label="Settings"]', () => key(',', ['meta']), '.modal__side,.modal__main,.settings-topbar,input[type="search"]'],
        ['palette', '.command-palette', () => key('K', ['meta']), 'input,[role="listbox"]'],
        ['picker', '.t3-mpop', () => click(shown('.t3-model-trigger')), '.t3-mpop__rail,.t3-mpop__main,.t3-mpop__search-in,.t3-mpop__list'],
      ]) {
        const triggerMiss = name === 'picker' && await run(`(() => {
          const el = ${shown('.t3-model-trigger')}, r = el.getBoundingClientRect()
          return !el.contains(document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2))
        })()`)
        await open()
        await until(shown(selector))
        await wait(300) // Let placement and entrance animations settle before measuring.
        const data = await run(`(() => {
          const overlay = ${shown(selector)}, issues = []
          const rect = el => el.getBoundingClientRect()
          const root = rect(overlay)
          const check = (el, bounds, label) => {
            const r = rect(el), excess = ['left','top','right','bottom'].map((k,i) => Math.round((i < 2 ? -1 : 1) * (r[k] - bounds[k]) * 10) / 10)
            if (excess.some(n => n > 1)) issues.push({label, excess})
          }
          check(overlay, {left:0,top:0,right:innerWidth,bottom:innerHeight}, 'overlay')
          if (document.documentElement.scrollWidth > innerWidth + 1) issues.push({label:'document width', width:document.documentElement.scrollWidth})
          for (const el of overlay.querySelectorAll(${JSON.stringify(parts)})) {
            if (el.checkVisibility()) check(el, root, el.className || el.tagName)
            if (el.matches('input') && el.checkVisibility()) {
              const r = rect(el)
              if (!el.contains(document.elementFromPoint(r.x+r.width/2,r.y+r.height/2))) issues.push({label:'search input center not hittable',input:el.className})
            }
          }
          return {style:document.documentElement.dataset.style, viewport:[innerWidth,innerHeight], rect:root.toJSON(), issues}
        })()`)
        assert.equal(data.style, style)
        if (triggerMiss) data.issues.push({label:'model trigger center not hittable before opening'})
        frames.push({name, size:[width,height], percent, ...data})
        escape()
        await until(`!(${shown(selector)})`)
      }
    }
  }
  assert.equal(frames.filter(row => row.issues.length).length, 0, 'Inspect frames[].issues in dispatch-result.json')
}

async function verify() {
  app.setPath('userData', join(out, 'profile'))
  await app.whenReady()
  win = new BrowserWindow({ width: 1360, height: 860, show: false, webPreferences: {
    preload: join(out, 'preload.cjs'), sandbox: true, contextIsolation: true, nodeIntegration: false,
  } })
  await win.loadFile(join(out, 'index.html'), { query: { style } })
  await until(shown('.stream__col'))
  if (process.env.XERXES_QA_SCALE === '1') return verifyScale()
  await frame('conversation-dark', '.stream__col')
  await click(button('Retry loading Missing file'))
  await until(button('Enlarge image: Missing file'))
  win.webContents.send('fixture', 'Conversation navigation')
  const firstTurn = '.turn-nav__mark[data-turn="1"]'
  await until("document.querySelectorAll('.turn-nav__mark').length === 32")
  assert.ok(await run(`(() => {
    const list = document.querySelector('.turn-nav__list').getBoundingClientRect()
    const stream = document.querySelector('.stream').getBoundingClientRect()
    return Math.abs((list.top + list.bottom - stream.top - stream.bottom) / 2) < 3 &&
      !document.querySelector('.turn-nav__more')
  })()`), 'the tick marks should be centered beside the transcript')
  assert.equal(await run("document.querySelector('[data-turn-anchor=\"1\"]')"), null)
  await run("document.querySelector('.turn-nav__mark').dispatchEvent(new MouseEvent('mouseover', { bubbles: true }))")
  await until("document.querySelector('.turn-nav__jump')?.innerText.includes('Workspace 1 now restores')")
  await click(button('Bookmark turn'))
  await until(shown('.turn-nav__mark[data-saved]'))
  await frame('conversation-navigator-dark', '.turn-nav__card')
  await click(shown(firstTurn))
  await until("Math.abs(document.querySelector('[data-turn-anchor=\"1\"]')?.getBoundingClientRect().top - document.querySelector('.stream').getBoundingClientRect().top) < 70")
  await run("document.querySelector('.turn-nav__mark').dispatchEvent(new MouseEvent('mouseover', { bubbles: true }))")
  await click(button('Remove bookmark'))
  await until("!document.querySelector('.turn-nav__mark[data-saved]')")
  escape()
  assert.equal(await run(`document.querySelector('.chat__head').nextElementSibling?.classList.contains('chat__body')`), true, 'online conversation must start immediately beneath its header')
  win.webContents.send('fixture', 'Welcome')
  await frame('welcome-dark', '.welcome__next')
  await until("!document.querySelector('.welcome__wordmark')")
  const composer = shown('.chat__composer-host textarea[aria-label="Message"]')
  await until(`(${composer}).getBoundingClientRect().bottom < (${shown('.welcome__next')}).getBoundingClientRect().top`)
  const project = shown('.welcome__next button[data-workspace-trigger]')
  await click(project)
  await until(`document.activeElement === (${shown('.wsmenu[aria-label="Choose workspace for new thread"] input')})`)
  await wait(180)
  await frame('welcome-workspace', '.wsmenu')
  escape()
  await until(`!document.querySelector('.wsmenu') && document.activeElement === (${project})`)
  const modelTrigger = shown('.t3-model-trigger')
  await click(modelTrigger)
  await until(`(${button('All models')})?.getAttribute('aria-pressed') === 'true' && document.querySelectorAll('.t3-mpop__group').length === 5`)
  await until(`document.querySelector('.t3-mpop__list').textContent.includes('Connect to Codex')`)
  await wait(180)
  await frame('picker-dark', '.t3-mpop')
  await until('document.activeElement?.classList.contains("t3-mpop__search-in")')
  await win.webContents.insertText('shared')
  await until(`document.querySelectorAll('.t3-mpop__row').length === 2`)
  await wait(80)
  await frame('picker-cross-provider', '.t3-mpop')
  key('Down')
  await until(`document.querySelector('.t3-mpop__row.is-focused')?.getAttribute('aria-label')?.includes('Code review')`)
  key('Enter')
  await until(`document.querySelector('.t3-mpop__row.is-active')?.getAttribute('aria-label')?.includes('Code review')`)
  await click(button('Claude Code'))
  await until(`document.querySelectorAll('.t3-mpop__row').length === 6 && document.querySelector('.t3-mpop__list').textContent.includes('Claude Sonnet')`)
  escape()
  await until(`!(${shown('.t3-mpop')}) && document.activeElement === (${modelTrigger})`)
  await click(modelTrigger)
  await until(`(${button('All models')})?.getAttribute('aria-pressed') === 'true' && document.querySelector('.t3-mpop__search-in')?.value === ''`)
  await win.webContents.insertText('antigravity fast')
  await until(`document.querySelectorAll('.t3-mpop__row').length === 1`)
  key('Enter')
  await until(`document.querySelector('.t3-mpop__row.is-active')?.textContent?.includes('Fast model') && (${modelTrigger}).dataset.provider === 'antigravity'`)
  await click(button('All models'))
  await win.webContents.insertText('review shared')
  await until(`document.querySelectorAll('.t3-mpop__row').length === 1`)
  key('Enter')
  await until(`document.querySelector('.t3-mpop__row.is-active')?.getAttribute('aria-label')?.includes('Code review') && (${modelTrigger}).dataset.provider === 'xerxes'`)
  escape()
  await until(`!(${shown('.t3-mpop')})`)

  win.webContents.send('fixture', 'Two images')
  await until(`${button('Retry image 2')}`)
  await until(`document.querySelector('.msg-turn--user .msg__text')?.textContent === 'Compare these two screenshots'`)
  await click(button('Retry image 2'))
  await until(`document.querySelectorAll('.msg__images img').length === 2 && [...document.querySelectorAll('.msg__images img')].every((img,i) => img.complete && img.naturalWidth > 0 && img.alt === 'Attached image '+(i+1))`)
  await frame('two-images', '.msg__images')
  win.webContents.send('fixture', 'Welcome')
  await until(shown('.welcome__next'))

  await click(button('Settings'))
  const settings = '[role="dialog"][aria-label="Settings"]'
  const filter = shown('input[aria-label="Filter settings sections"]')
  await frame('settings-dark', settings)
  await until(filter)
  await run(`(${filter}).focus()`)
  await win.webContents.insertText('no-such-section')
  await until(button('Show all sections'))
  await frame('settings-no-match-dark', settings)
  await click(button('Show all sections'))
  await until(`document.activeElement === (${filter}) && !(${filter}).value && !(${button('Show all sections')})`)
  const tabs = await run(`Array.from(document.querySelectorAll('.modal__side button.mtab')).map(el => el.textContent.trim())`)
  assert.deepEqual(tabs, ['General', 'Personalization', 'Voice', 'Permissions', 'Terminals', 'macOS permissions', 'Models & providers', 'Agent intelligence', 'Agent presets', 'Channels', 'MCP servers', 'Language servers', 'Hub & phone'])
  for (const [index, label] of tabs.entries()) {
    await click(`Array.from(document.querySelectorAll('.modal__side button.mtab')).find(el => el.textContent.trim() === ${JSON.stringify(label)})`)
    await until(`document.querySelector('.settings-topbar__current')?.textContent === ${JSON.stringify(label)}`)
    await frame(`settings-section-${index + 1}-dark`, settings)
  }
  escape()
  await until(`!(${shown(settings)})`)

  win.webContents.send('fixture', 'Error')
  await click(button('Rewind last turn'))
  await frame('rewind-confirmation-dark', '.action-dialog')
  await click(button('Cancel'))
  await until(`!(${shown('.action-dialog')}) && Boolean(${shown('.terr')})`)
  await run(`(${composer}).focus()`)
  await win.webContents.insertText('Draft text kept when visiting workspace pages')

  // The top bar carries short names; each page keeps its full title.
  for (const [label, title, name] of [['Agents', 'Agents', 'specialists'], ['Plugins', 'Plugins', 'plugins'], ['Schedules', 'Schedules', 'schedules']]) {
    await click(`Array.from(document.querySelectorAll('.deskbar__nav button')).find(el => el.textContent.trim() === ${JSON.stringify(label)} && !el.disabled)`)
    await until(`document.querySelector('.desk-page-title')?.textContent === ${JSON.stringify(title)}`)
    await until(`!(${composer}) && !document.querySelector('.desktop-page header.desktop-page__bar')`)
    await frame(`${name}-dark`, '.desktop-page')
    await click(button('Back to conversation'))
    await until(`!(${shown('.desktop-page')}) && (${composer})?.value === 'Draft text kept when visiting workspace pages'`)
  }
  key('K', ['meta'])
  await frame('command-palette-dark', '[role="dialog"][aria-label="Command palette"]')
  await click(shown('[id="palette-option-panel:artifacts"]'))
  await frame('artifacts-dark', '.desktop-page[aria-label="Artifacts"]')
  await click(shown('.desktop-page[aria-label="Artifacts"] .rsec__open'))
  await click(button('Edit artifact'))
  await until(shown('.rsec__editor'))
  await frame('artifact-editor-dark', '.rsec--detail')
  await win.webContents.insertText(' unsaved')
  await click(button('Back to artifacts'))
  await until(`document.body.innerText.includes('Discard unsaved changes to this artifact?')`)
  await frame('artifact-discard-dark', '.rsec--detail')
  await click(button('Discard'))
  await until(`Boolean(${shown('.desktop-page[aria-label="Artifacts"] .rsec__open')}) && !(${shown('.rsec__editor')})`)
  await click(button('Back to conversation'))
  await run(`(${composer}).focus(); (${composer}).select()`)
  key('Backspace')
  await until(`!(${composer}).value`)

  const thread = shown('.t3-thread')
  const openSessionMenu = `(() => { const el = ${thread}; const r = el.getBoundingClientRect(); el.dispatchEvent(new MouseEvent('contextmenu', { bubbles: true, cancelable: true, clientX: r.left + 24, clientY: r.top + r.height / 2 })) })()`
  // The full thread list opens from the top bar.
  await click(shown('.deskbar__threads[aria-expanded="false"]'))
  await until(thread)
  await run(openSessionMenu)
  await frame('session-menu-dark', '[role="menu"][aria-label="Session actions"]')
  await click(`Array.from(document.querySelectorAll('[aria-label="Session actions"] button')).find(el => el.textContent.trim().startsWith('Rename'))`)
  await until(shown('input[aria-label="Session title"]'))
  await frame('session-rename-dark', '[aria-label="Rename session"]')
  escape()
  await until(`!(${shown('.menu')})`)
  await run(openSessionMenu)
  await click(`Array.from(document.querySelectorAll('[aria-label="Session actions"] button')).find(el => el.textContent.trim().startsWith('Delete'))`)
  await frame('session-delete-confirm-dark', '[role="dialog"][aria-label="Confirm delete session"]')
  await click(`Array.from(document.querySelectorAll('[aria-label="Confirm delete session"] button')).find(el => el.textContent.trim() === 'Cancel')`)
  escape()
  await until(`!(${shown('.menu')})`)

  await click(shown('.deskbar__threads[aria-expanded="true"]'))
  await click(`Array.from(document.querySelectorAll('.desktop-rail__tabmain,.work-links__item')).find(el => el.textContent.trim() === 'Files')`)
  await frame('context-rail-dark', '.desktop-rail[aria-label="Task context"]')
  await click(shown('.desktop-rail .rail-add__trigger'))
  await frame('context-menu-dark', '[role="menu"][aria-label="Views"]')
  escape()
  await until(`!(${shown('[role="menu"][aria-label="Views"]')}) && document.activeElement === (${shown('.rail-add__trigger')})`)
  for (const panel of ['subagents', 'docs', 'activity', 'btw', 'background', 'outputs', 'usage', 'terminal', 'browser', 'review']) {
    // Everyday views are fixed tabs; the rest open from More.
    const fixed = { subagents: 'Agents', activity: 'Activity', terminal: 'Terminal', browser: 'Browser', review: 'Changes' }[panel]
    if (fixed) await click(`Array.from(document.querySelectorAll('.desktop-rail__tabmain')).find(el => el.textContent.trim().startsWith(${JSON.stringify(fixed)}))`)
    else {
      await click(shown('.desktop-rail .rail-add__trigger'))
      await click(shown(`.rail-add__menu [data-surface="${panel}"]`))
    }
    await frame(`rail-${panel}-dark`, '.desktop-rail .studio-sheet-content')
    if (panel === 'btw') {
      const input = shown('.side-question__input')
      await until(input)
      await run(`(${input}).focus()`)
      await win.webContents.insertText('Unsent side question')
      escape()
      await until(`(${input}).value === 'Unsent side question' && document.activeElement !== (${input})`)
    }
    if (panel === 'background') {
      const tab = shown('.desktop-rail [role=tab][aria-label*="Side question" i]')
      await click(tab)
      await until(`(${shown('.side-question__input')}).value === 'Unsent side question'`)
    }
  }
  await frame('changes-dark', '.desktop-rail--git')
  await click(`Array.from(document.querySelectorAll('.desktop-rail--git button')).find(el => el.checkVisibility() && el.textContent.trim().startsWith('Snapshots & restore'))`)
  await frame('snapshots-dark', '[role="dialog"][aria-label="Snapshots"]')
  await click(button('Close dialog'))
  await click(button('Close task context'))

  await click(button('Schedules'))
  win.webContents.send('fixture', 'Question keyboard')
  await until(`${button('Review request')} && ${shown('.desktop-page__note')}`)
  await click(button('Review request'))
  await frame('review-request-dark', '[aria-label="Agent questions"]')
  await until('document.activeElement?.getAttribute("aria-label") === "Agent questions"')

  win.webContents.send('fixture', 'Choose workspace')
  await frame('first-workspace-dark', '.wsgate')
  win.webContents.send('fixture', 'Populated')
  await until(`!(${shown('.wsgate')})`)

  await click(button('Superagent'))
  const views = '.supervisor__views button'
  await until(`document.querySelectorAll('${views}').length > 1`)
  const viewNames = await run(`Array.from(document.querySelectorAll('${views}'), el => el.firstChild.textContent.trim())`)
  for (const name of viewNames.filter(name => name !== 'Inbox')) {
    const target = `Array.from(document.querySelectorAll('${views}')).find(el => el.firstChild.textContent.trim() === ${JSON.stringify(name)})`
    await click(target)
    await until(`(${target}).getAttribute('aria-pressed') === 'true'`)
    if (name === 'Chat') {
      await until(`document.querySelector('.supervisor__thinking')?.innerText.includes('Listing workspaces')`)
      const thread = await run(`document.querySelector('.xthread').innerText`)
      assert.match(thread, /14 steps[\s\S]*Script blocked[\s\S]*status[\s\S]*1 step[\s\S]*Model timed out/)
      assert.doesNotMatch(thread, /Running echo|Autopilot did|Autopilot needs|Infinity|Tier-D/)
      assert.equal(await run(`document.querySelectorAll('.xevent__issue').length`), 2)
      const issue = "document.querySelector('.xevent__issue')"
      await run(`${issue}.querySelector('summary').focus()`)
      assert.equal(await run("document.activeElement.tagName"), "SUMMARY")
      key('Space')
      await until(`${issue}.open && ${issue}.innerText.includes('Review package versions')`)
      await frame('supervisor-details-dark', '.xevent__issue[open]')
      key('Space')
      await until(`!${issue}.open`)
      const historyTop = await run("document.querySelector('.xevents__history summary').getBoundingClientRect().top")
      await click("document.querySelector('.xevents__history summary')")
      await until(`document.querySelector('.xthread').innerText.includes('Ran echo')`)
      await wait(120)
      assert.ok(Math.abs(await run("document.querySelector('.xevents__history summary').getBoundingClientRect().top") - historyTop) < 2)
      await click("document.querySelector('.xevents__history summary')")
      await wait(120)
    }
    await frame(`supervisor-${name.toLowerCase()}-dark`, '.supervisor')
    if (['Satraps', 'Watches', 'Jobs'].includes(name)) {
      await run(`document.querySelector('.super-editor textarea, .super-editor input').focus()`)
      await win.webContents.insertText('Draft for ' + name)
    }
  }
  for (const name of ['Satraps', 'Watches', 'Jobs']) {
    await click(button(name))
    await until(`document.querySelector('.super-editor textarea, .super-editor input')?.value === ${JSON.stringify('Draft for ' + name)}`)
  }
  await click(`Array.from(document.querySelectorAll('.supervisor__bar button')).find(el => el.textContent.trim().startsWith('Inbox'))`)
  await until('document.body.innerText.includes("Keep the compatibility shim?")')
  await until(`document.querySelector('[aria-label="Needs review"]')?.textContent.includes('Keep the compatibility shim?')`)
  await frame('inbox-dark', '[aria-label="Superagent inbox"]')
  await click(button('Mark all read'))
  await until(`!(${button('Mark all read')}) && Boolean(${shown('[aria-label="Already read"]')})`)
  await frame('inbox-all-read-dark', '[aria-label="Superagent inbox"]')

  await run(`document.documentElement.dataset.theme = 'light'`)
  win.setSize(760, 700)
  await until('innerWidth <= 760')
  await frame('inbox-narrow-light', '[aria-label="Superagent inbox"]')
  await click(`Array.from(document.querySelectorAll('${views}')).find(el => el.firstChild.textContent.trim() === 'Chat')`)
  await until(`document.querySelector('.supervisor__views [aria-pressed=true]')?.textContent.includes('Chat')`)
  await wait(320)
  await frame('supervisor-chat-narrow-light', '.xevent__issue')
  assert.ok(await run(`Array.from(document.querySelectorAll('.xthread, .xevent__issue, .xevent__issue summary')).every(el => el.scrollWidth <= el.clientWidth + 1)`))
  await click(button('Back to conversation'))
  await click(shown('.deskbar .action-menu__trigger'))
  await click(`Array.from(document.querySelectorAll('.deskbar [role=menuitem]')).find(el => el.textContent.trim() === 'Schedules')`)
  await frame('jobs-narrow-light', '.desktop-page[aria-label="Scheduled jobs"]')
  await click(button('Back to conversation'))
  await click(shown('.rail-add__trigger'))
  await click(shown('.rail-add__menu [data-surface="activity"]'))
  await frame('context-narrow-light', '.desktop-rail[aria-label="Task context"]')
  await click(button('Close task context'))
  await until(`Boolean(${composer}) && !(${shown('.desktop-rail')})`)
  win.webContents.send('fixture', 'Welcome')
  await frame('welcome-narrow-light', '.welcome__next')
  await until(`(${composer}).getBoundingClientRect().bottom <= innerHeight && (${shown('.welcome__next')}).getBoundingClientRect().bottom <= innerHeight`)
  await click(modelTrigger)
  await frame('picker-narrow-light', '.t3-mpop')
  const picker = frames.at(-1)
  assert.ok(picker.rect.x >= 0 && picker.rect.y >= 0 && picker.rect.right <= picker.width && picker.rect.bottom <= picker.height, 'picker exceeds the narrow viewport')
  escape()
  await click(button('Settings'))
  for (const [index, label] of tabs.entries()) {
    await click(`Array.from(document.querySelectorAll('.modal__side button.mtab')).find(el => el.textContent.trim() === ${JSON.stringify(label)})`)
    await until(`document.querySelector('.settings-topbar__current')?.textContent === ${JSON.stringify(label)}`)
    await frame(`settings-section-${index + 1}-narrow-light`, settings)
    if (index === 0) {
      const truncated = await run(`Array.from(document.querySelectorAll('.settings-nav-groups .mtab__label'))
        .filter(el => el.scrollWidth > el.clientWidth + 1 || el.scrollHeight > el.closest('button').clientHeight + 1)
        .map(el => el.textContent.trim())`)
      assert.deepEqual(truncated, [], 'narrow Settings section names should remain readable')
    }
    const clipped = await run(`Array.from(document.querySelectorAll('.modal__main :is(.settings-group,.pcardlist) button'))
      .filter(el => el.checkVisibility() && el.getBoundingClientRect().right > el.closest('.settings-group,.pcardlist').getBoundingClientRect().right + 1)
      .map(el => el.textContent.trim())`)
    assert.deepEqual(clipped, [], `${label} has clipped controls`)
    assert.ok(await run(`Boolean(${shown('.settings-topbar__group')}) && !(${shown('.settings-topbar__current')})`), 'narrow Settings should show the parent group rather than repeat the section title')
  }
}

verify().then(async () => {
  await writeFile(join(out, 'dispatch-result.json'), JSON.stringify({ passed: true, frames }, null, 2))
  app.quit()
}).catch(async error => {
  await writeFile(join(out, 'dispatch-result.json'), JSON.stringify({ passed: false, error: String(error), frames }, null, 2))
  console.error(error)
  app.exit(1)
})
