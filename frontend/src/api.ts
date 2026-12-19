import type { ChatMessage, ChatResponse, ProcessProgress, StatusResponse } from './types'

async function jsonOrThrow<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = res.statusText
    try {
      const data = await res.json()
      detail = typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail ?? data)
    } catch {
      // response had no JSON body — fall back to statusText
    }
    throw new Error(detail || `Request failed with ${res.status}`)
  }
  return res.json() as Promise<T>
}

export function getStatus(): Promise<StatusResponse> {
  return fetch('/status').then((r) => jsonOrThrow<StatusResponse>(r))
}

export function getFaq(): Promise<{ faq: string[] }> {
  return fetch('/faq').then((r) => jsonOrThrow<{ faq: string[] }>(r))
}

export function uploadPdf(file: File): Promise<{ job_id: string; state: string }> {
  const form = new FormData()
  form.append('file', file)
  return fetch('/process_pdf', { method: 'POST', body: form }).then((r) =>
    jsonOrThrow<{ job_id: string; state: string }>(r),
  )
}

export function getProgress(): Promise<ProcessProgress> {
  return fetch('/process_progress').then((r) => jsonOrThrow<ProcessProgress>(r))
}

export function sendChat(query: string, history: ChatMessage[]): Promise<ChatResponse> {
  return fetch('/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ query, history }),
  }).then((r) => jsonOrThrow<ChatResponse>(r))
}

export function resetChat(): Promise<{ ok: boolean }> {
  return fetch('/reset_chat', { method: 'POST' }).then((r) => jsonOrThrow<{ ok: boolean }>(r))
}
