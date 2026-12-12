const WORKSPACE_STORAGE_KEY = 'gemma4-lab-workspace-v1'

export function createThread(title) {
  const now = Date.now()
  return {
    id: crypto.randomUUID(),
    title,
    createdAt: now,
    updatedAt: now,
    messages: [],
  }
}

function normalizeStoredMessage(message) {
  if (
    !['user', 'assistant'].includes(message?.role) ||
    typeof message.content !== 'string' ||
    (message.attachmentLabels != null &&
      (!Array.isArray(message.attachmentLabels) ||
        message.attachmentLabels.some((label) => typeof label !== 'string')))
  ) {
    throw new Error('Invalid stored message.')
  }

  if (message.streamingState === 'waiting' || message.streamingState === 'streaming') {
    return {
      ...message,
      streamingState: 'error',
      streamError: 'The page closed before this reply finished. You can resend your message.',
    }
  }

  return message
}

export function createInitialWorkspace() {
  let readFailed = false
  try {
    const raw = typeof window === 'undefined' ? null : window.localStorage.getItem(WORKSPACE_STORAGE_KEY)
    if (raw !== null) {
      const parsed = JSON.parse(raw)
      if (!Array.isArray(parsed?.threads) || parsed.threads.length === 0) {
        throw new Error('Invalid workspace.')
      }

      const threads = parsed.threads.map((thread) => {
        if (typeof thread?.id !== 'string' || !thread.id || !Array.isArray(thread.messages)) {
          throw new Error('Invalid thread.')
        }

        return {
          ...thread,
          title: typeof thread.title === 'string' && thread.title.trim() ? thread.title : 'New Chat',
          updatedAt: Number(thread.updatedAt) || Date.now(),
          createdAt: Number(thread.createdAt) || Date.now(),
          messages: thread.messages.map(normalizeStoredMessage),
        }
      })

      return {
        threads,
        activeThreadId: threads.some((thread) => thread.id === parsed.activeThreadId)
          ? parsed.activeThreadId
          : threads[0].id,
        readFailed,
        raw,
      }
    }
  } catch {
    // Do not replace unreadable history with the empty fallback conversation.
    readFailed = true
  }

  const firstThread = createThread('New Chat')
  return { threads: [firstThread], activeThreadId: firstThread.id, readFailed, raw: null }
}

export function persistWorkspace({ threads, activeThreadId, readFailed }, lastSaved) {
  if (readFailed || typeof window === 'undefined') return false
  try {
    const raw = JSON.stringify({ threads, activeThreadId })
    if (lastSaved) {
      if (lastSaved.current === raw) return true
      // Another tab may have saved a newer version while this one was open.
      if (window.localStorage.getItem(WORKSPACE_STORAGE_KEY) !== lastSaved.current) return false
    }
    window.localStorage.setItem(WORKSPACE_STORAGE_KEY, raw)
    if (lastSaved) lastSaved.current = raw
    return true
  } catch {
    return false
  }
}

export function serializeHistoryMessages(messages) {
  const history = []
  for (let i = messages.length - 1; i >= 0 && history.length < 8; i--) {
    const { role, content, streamingState } = messages[i]
    if (streamingState && streamingState !== 'done') {
      // Keep interrupted exchanges on screen, but omit both halves when retrying.
      if (role === 'assistant' && messages[i - 1]?.role === 'user') i--
      continue
    }
    history.push({ role, content })
  }
  return history.reverse()
}
