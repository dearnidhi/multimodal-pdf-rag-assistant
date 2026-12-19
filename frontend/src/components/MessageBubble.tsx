import { memo } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import rehypeRaw from 'rehype-raw'
import type { ChatMessage } from '../types'

function Avatar({ isUser }: { isUser: boolean }) {
  if (isUser) {
    return (
      <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-slate-700 text-xs font-semibold text-white shadow-sm">
        <svg className="h-4 w-4" fill="none" viewBox="0 0 24 24" stroke="currentColor">
          <path
            strokeLinecap="round"
            strokeLinejoin="round"
            strokeWidth={2}
            d="M15.75 6a3.75 3.75 0 1 1-7.5 0 3.75 3.75 0 0 1 7.5 0ZM4.501 20.118a7.5 7.5 0 0 1 14.998 0A17.933 17.933 0 0 1 12 21.75c-2.676 0-5.216-.584-7.499-1.632Z"
          />
        </svg>
      </div>
    )
  }
  return (
    <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-gradient-to-br from-brand-400 to-brand-700 text-white shadow-sm">
      <svg className="h-4 w-4" fill="none" viewBox="0 0 24 24" stroke="currentColor">
        <path
          strokeLinecap="round"
          strokeLinejoin="round"
          strokeWidth={1.8}
          d="M9 12.75 11.25 15 15 9.75M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0Z"
        />
      </svg>
    </div>
  )
}

// The backend embeds raw HTML (image galleries, tables) directly inside the
// assistant's markdown-ish answer text, so rehype-raw is required to render
// those <div>/<img> blocks rather than showing them as escaped text.
//
// Wrapped in memo: each bubble re-parses Markdown (and any embedded base64
// images) on render, which is expensive for image-heavy answers — memo skips
// that work for bubbles whose own message content hasn't changed, so typing
// in the input box (or any other unrelated state change) doesn't force every
// past message to re-render.
function MessageBubble({ message, id }: { message: ChatMessage; id?: string }) {
  const isUser = message.role === 'user'

  return (
    <div className={`flex animate-fade-up items-end gap-2.5 ${isUser ? 'flex-row-reverse' : 'flex-row'}`}>
      <Avatar isUser={isUser} />
      <div
        id={id}
        className={`max-w-[82%] rounded-2xl px-4 py-3 text-sm leading-relaxed shadow-sm transition-shadow ${
          isUser
            ? 'rounded-br-md bg-gradient-to-br from-brand-500 to-brand-700 text-white'
            : 'rounded-bl-md border border-slate-200 bg-white text-slate-800'
        }`}
      >
        {isUser ? (
          <p className="whitespace-pre-wrap">{message.content}</p>
        ) : (
          <div className="prose prose-sm max-w-none prose-p:my-1.5 prose-ul:my-1.5 prose-headings:my-2 prose-headings:font-display prose-img:my-2 prose-img:rounded-lg prose-table:text-xs prose-strong:text-slate-800 prose-a:text-brand-700">
            <ReactMarkdown remarkPlugins={[remarkGfm]} rehypePlugins={[rehypeRaw]}>
              {message.content}
            </ReactMarkdown>
          </div>
        )}
      </div>
    </div>
  )
}

export default memo(MessageBubble)
