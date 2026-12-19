import { useEffect, useRef, useState } from 'react'
import type { ChatMessage } from '../types'
import MessageBubble from './MessageBubble'

// The text input's own state lives here, isolated from ChatWindow — so a
// keystroke only re-renders this small component, not the entire message
// list (which previously re-ran a full Markdown/HTML render pass on every
// past message, on every keystroke, since `input` used to live in the same
// component that renders `messages`).
function MessageInput({ sending, onSend }: { sending: boolean; onSend: (query: string) => void }) {
  const [input, setInput] = useState('')
  const textareaRef = useRef<HTMLTextAreaElement>(null)

  // rows={1} alone doesn't grow with content — a second line just got
  // clipped inside the fixed-height box. Resize the element to fit its
  // content on every change, capped by the max-h-32 class below (which then
  // takes over via its own scrollbar for anything taller).
  useEffect(() => {
    const el = textareaRef.current
    if (!el) return
    el.style.height = 'auto'
    el.style.height = `${el.scrollHeight}px`
  }, [input])

  const submit = () => {
    const q = input.trim()
    if (!q || sending) return
    onSend(q)
    setInput('')
  }

  return (
    <div className="border-t border-slate-200 bg-white/90 px-4 py-3 backdrop-blur-sm">
      <div className="mx-auto max-w-3xl">
        <div className="flex items-end gap-2 rounded-2xl border border-slate-200 bg-white p-1.5 shadow-sm transition focus-within:border-brand-400 focus-within:ring-2 focus-within:ring-brand-100">
          <textarea
            ref={textareaRef}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault()
                submit()
              }
            }}
            rows={1}
            placeholder="Ask about the document…"
            className="max-h-32 flex-1 resize-none overflow-y-auto rounded-xl bg-transparent px-2.5 py-2 text-sm text-slate-800 outline-none placeholder:text-slate-400"
          />
          <button
            type="button"
            onClick={submit}
            disabled={sending || !input.trim()}
            className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-gradient-to-br from-brand-500 to-brand-700 text-white shadow-sm transition hover:brightness-105 active:scale-95 disabled:cursor-not-allowed disabled:opacity-40 disabled:hover:brightness-100"
          >
            <svg className="h-4 w-4" fill="none" viewBox="0 0 24 24" stroke="currentColor">
              <path
                strokeLinecap="round"
                strokeLinejoin="round"
                strokeWidth={2}
                d="M6 12 3.269 3.126A59.769 59.769 0 0 1 21.485 12 59.768 59.768 0 0 1 3.27 20.876L5.999 12Zm0 0h7.5"
              />
            </svg>
          </button>
        </div>
      </div>
    </div>
  )
}

export default function ChatWindow({
  messages,
  sending,
  onSend,
  scrollTarget,
}: {
  messages: ChatMessage[]
  sending: boolean
  onSend: (query: string) => void
  scrollTarget?: { msgIndex: number; nonce: number } | null
}) {
  const bottomRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, sending])

  // Jumping in from the sidebar's "History" list — scroll to that specific
  // question instead of the bottom, and briefly highlight it so it's easy to
  // spot in a long transcript. Runs after the bottom-scroll effect above, so
  // it wins when both fire on the same session switch.
  useEffect(() => {
    if (!scrollTarget) return
    const el = document.getElementById(`msg-${scrollTarget.msgIndex}`)
    if (!el) return
    el.scrollIntoView({ behavior: 'smooth', block: 'center' })
    el.classList.add('ring-2', 'ring-brand-400', 'ring-offset-2')
    const t = setTimeout(() => {
      el.classList.remove('ring-2', 'ring-brand-400', 'ring-offset-2')
    }, 1600)
    return () => clearTimeout(t)
  }, [scrollTarget])

  return (
    <div className="flex h-full flex-col">
      <div className="thin-scroll flex-1 overflow-y-auto px-4 py-5">
        <div className="mx-auto flex max-w-3xl flex-col gap-4">
          {messages.length === 0 && (
            <div className="mt-16 flex flex-col items-center text-center">
              <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-2xl border border-white/15 bg-white/10 backdrop-blur-sm">
                <svg className="h-6 w-6 text-brand-300" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                  <path
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    strokeWidth={1.6}
                    d="M8.625 12a.375.375 0 1 1-.75 0 .375.375 0 0 1 .75 0Zm0 0H8.25m4.125 0a.375.375 0 1 1-.75 0 .375.375 0 0 1 .75 0Zm0 0H12m4.125 0a.375.375 0 1 1-.75 0 .375.375 0 0 1 .75 0Zm0 0h-.375M21 12c0 4.556-4.03 8.25-9 8.25a9.764 9.764 0 0 1-2.555-.337A5.972 5.972 0 0 1 5.41 20.97a5.969 5.969 0 0 1-.474-.065 4.48 4.48 0 0 0 .978-2.025c.09-.457-.133-.901-.467-1.226C3.93 16.178 3 14.189 3 12c0-4.556 4.03-8.25 9-8.25s9 3.694 9 8.25Z"
                  />
                </svg>
              </div>
              <p className="text-sm font-medium text-slate-200">
                Ask a question about the document
              </p>
              <p className="mt-0.5 text-xs text-slate-400">or pick a suggestion below to get started</p>
            </div>
          )}
          {messages.map((m, i) => (
            <MessageBubble key={i} message={m} id={`msg-${i}`} />
          ))}
          {sending && (
            <div className="flex animate-fade-up items-end gap-2.5">
              <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-gradient-to-br from-brand-400 to-brand-700 shadow-sm" />
              <div className="rounded-2xl rounded-bl-md border border-slate-200 bg-white px-4 py-3 shadow-sm">
                <span className="flex gap-1">
                  <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-brand-400 [animation-delay:-0.3s]" />
                  <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-brand-400 [animation-delay:-0.15s]" />
                  <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-brand-400" />
                </span>
              </div>
            </div>
          )}
          <div ref={bottomRef} />
        </div>
      </div>

      <MessageInput sending={sending} onSend={onSend} />
    </div>
  )
}
