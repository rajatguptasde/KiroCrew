/** The REAL owner action surfaces, with only the grants read replaced by example data:
 *  the owner.action card in a chat (the attach sentence that names the pods' key), the
 *  install card's list of what an app's tools may ask the owner to do, and the app
 *  page's "Allowed without asking" box (with its rows, and with a lookup that failed).
 *  `?part=card|list|grants|grants-error` picks one; `?theme=light|dark`. */
import { createRoot } from 'react-dom/client'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { Provider } from 'react-redux'
import { MemoryRouter } from 'react-router-dom'
import { store } from '../src/store'
import { api } from '../src/api/client'
import type { Card } from '../src/api/cards'
import ChangeCard from '../src/cards/ChangeCard'
import { OwnerActionList } from '../src/components/appstore/OwnerActionList'
import { declaredOwnerActions } from '../src/components/appstore/ownerActions'
import AppDetailOwnerActionGrants from '../src/pages/AppDetailOwnerActionGrants'
import { initI18n } from '../src/i18n/all'
import '../src/index.css'

const params = new URLSearchParams(location.search)
const mode = params.get('theme') === 'light' ? 'light' : 'dark'
const part = params.get('part') || 'card'
localStorage.setItem('mc-theme', mode)
localStorage.setItem('mc-color-theme', 'kiro')
document.documentElement.setAttribute('data-theme', mode === 'light' ? 'kiro-light' : 'kiro-dark')
initI18n('en')

const now = Date.now()
const card: Card = {
  id: 'cc_owner_1',
  slot_key: 'chat-1',
  kind: 'owner.action',
  revision: 1,
  status: 'pending',
  risk: 'normal',
  title: 'Host Check asks to let ec2-user@target receive the Kiro API key saved for pods.',
  changes: [
    { label: 'Host', before: '', after: 'ec2-user@target (93ec4f994677)' },
    { label: 'For app', before: '', after: 'Host Check' },
  ],
  editable: [],
  params: { kind: 'host.check', facts: { notice_id: 'attach_key_notice', user: 'ec2-user' } },
  plan: { apply: [], undo: [] },
  created_at: Math.floor(now / 1000),
  expires_at: now + 3_600_000,
} as unknown as Card

const ROWS = [
  { kind: 'host.attach', performer: 'core', words: '', risk: 'high', entry: 'host.attach@aa' },
  { kind: 'host.detach', performer: 'core', words: '', risk: 'high', entry: 'host.detach@bb' },
  { kind: 'host.check', performer: 'core', words: '', risk: 'no_question', entry: 'host.check@cc' },
  { kind: 'main.pull_build', performer: 'app', words: 'pull and build main in its checkout', risk: 'low', entry: 'main.pull_build@dd' },
  { kind: 'pod_sign_in.set_key', performer: 'core', words: '', risk: 'owner_types', entry: 'pod_sign_in.set_key@ee' },
]

const day = 86_400
const sec = Math.floor(now / 1000)
const GRANTS = [
  { id: 'g_1', app: 'host-check', kind: 'host.attach', scope: { destination: '*.lab.example' }, uses_left: 3, created_at: sec - day, expires_at: sec + 29 * day },
  { id: 'g_2', app: 'host-check', kind: 'host.detach', scope: { destination: 'builder@*.lab.example' }, uses_left: null, created_at: sec - day, expires_at: sec + 6 * day },
]
const a = api as unknown as Record<string, unknown>
a.getOwnerActionGrants = async () => {
  if (part === 'grants-error') throw new Error('the grants store could not be read')
  return { grants: GRANTS }
}
a.revokeOwnerActionGrant = async () => ({ ok: true, revoked: 1 })

const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })
const body =
  part === 'list' ? <OwnerActionList actions={declaredOwnerActions(ROWS)} testId="owner-actions" />
  : part.startsWith('grants') ? <AppDetailOwnerActionGrants appName="host-check" />
  : <ChangeCard card={card} store={() => {}} refresh={() => {}} remove={() => {}} />

createRoot(document.getElementById('root')!).render(
  <Provider store={store}>
    <QueryClientProvider client={qc}>
      <MemoryRouter>
        <div className="min-h-screen bg-base text-content p-6" style={{ maxWidth: 720 }} data-testid="capture-root">
          {body}
        </div>
      </MemoryRouter>
    </QueryClientProvider>
  </Provider>,
)
