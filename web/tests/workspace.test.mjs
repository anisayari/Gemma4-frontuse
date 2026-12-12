import assert from 'node:assert/strict'
import { test } from 'node:test'
import {
  createInitialWorkspace,
  persistWorkspace,
  serializeHistoryMessages,
} from '../src/workspace.js'

function storage(t, initial = null) {
  const localStorage = {
    raw: initial,
    getItem(key) {
      assert.equal(key, 'gemma4-lab-workspace-v1')
      return this.raw
    },
    setItem(key, value) {
      assert.equal(key, 'gemma4-lab-workspace-v1')
      this.raw = value
    },
  }
  globalThis.window = { localStorage }
  t.after(() => { delete globalThis.window })
  return localStorage
}

const pair = (content) => [
  { role: 'user', content: 'prompt ' + content },
  { role: 'assistant', content },
]

test('a fresh conversation round-trips with the existing key and selected thread', (t) => {
  storage(t)
  const workspace = createInitialWorkspace()
  workspace.threads.unshift({ id: 'another', title: 'Test', messages: [] })
  assert.equal(persistWorkspace(workspace), true)
  const restored = createInitialWorkspace()
  assert.equal(restored.activeThreadId, workspace.activeThreadId)
  assert.equal(restored.threads.length, 2)
  assert.equal(restored.readFailed, false)
})

test('incomplete replies remain readable but are excluded from the next request', (t) => {
  const store = storage(t)
  for (const streamingState of ['waiting', 'streaming', 'error']) {
    const messages = [...pair('old'), ...pair('partial')]
    messages.at(-1).streamingState = streamingState
    store.raw = JSON.stringify({ threads: [{ id: 'a', messages }] })
    const restored = createInitialWorkspace()
    const saved = restored.threads[0].messages
    assert.equal(restored.activeThreadId, 'a')
    assert.equal(saved.at(-1).content, 'partial')
    assert.equal(saved.at(-1).streamingState, 'error')
    assert.deepEqual(serializeHistoryMessages(saved), pair('old'))
  }
})

test('only the last eight complete messages are sent without local metadata', () => {
  const complete = [0, 1, 2, 3, 4].flatMap((i) => pair('answer ' + i))
  const messages = complete.map((item) => ({ ...item, meta: { local: true } }))
  messages.push(...pair('interruption'))
  messages.at(-1).streamingState = 'error'
  assert.deepEqual(serializeHistoryMessages(messages), complete.slice(-8))
})

test('unreadable history is never replaced by the fallback workspace', (t) => {
  const store = storage(t)
  for (const raw of ['{', '{}', '{"threads":[{"id":"a","messages":[{"role":"user","content":{}}]}]}']) {
    store.raw = raw
    const workspace = createInitialWorkspace()
    assert.equal(workspace.readFailed, true)
    assert.equal(persistWorkspace(workspace), false)
    assert.equal(store.raw, raw)
  }
})

test('quota failures are visible and recover on the next save', (t) => {
  const store = storage(t)
  const workspace = createInitialWorkspace()
  const original = store.setItem
  store.setItem = () => { throw new Error('quota exceeded') }
  assert.equal(persistWorkspace(workspace), false)
  store.setItem = original
  assert.equal(persistWorkspace(workspace), true)
})

test('a stale tab does not overwrite a newer conversation or resurrect cleared data', (t) => {
  const store = storage(t)
  const workspace = createInitialWorkspace()
  const lastSaved = { current: workspace.raw }
  assert.equal(persistWorkspace(workspace, lastSaved), true)
  assert.equal(lastSaved.current, store.raw)
  workspace.threads[0].messages = pair('another edit')
  for (const raw of ['{"threads":[{"id":"other","messages":[]}]}', null]) {
    store.raw = raw
    assert.equal(persistWorkspace(workspace, lastSaved), false)
    assert.equal(store.raw, raw)
  }
})
