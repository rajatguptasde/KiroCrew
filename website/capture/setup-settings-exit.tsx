/**
 * Isolated capture entry for the setup screen's way to Settings.
 *
 * Mounts the REAL KiroPrerequisiteGate on a host where no agent is ready, with
 * only the API reads stubbed: "Open Settings" and the line for a waiting update,
 * or, from setup-settings-exit-check-failed.html, for a failed check. Theme from ?theme=dark|light.
 */
import { createRoot } from 'react-dom/client'
import { Provider } from 'react-redux'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { MemoryRouter } from 'react-router-dom'

import KiroPrerequisiteGate from '../src/components/KiroPrerequisiteGate'
import { api } from '../src/api/client'
import { initI18n } from '../src/i18n/all'
import { store } from '../src/store'
import '../src/index.css'

const params = new URLSearchParams(location.search)
document.documentElement.setAttribute('data-theme', params.get('theme') === 'light' ? 'kiro-light' : 'kiro-dark')
initI18n('en')

api.kiroPrerequisite = () => Promise.resolve({
  platform: 'Linux',
  installed: false,
  authenticated: false,
  ready: false,
  initial_setup_complete: false,
  setup_allowed: true,
  kiro_cli_unused: true,
  sandbox_backend_available: true,
}) as unknown as ReturnType<typeof api.kiroPrerequisite>
api.kirocrewConfig = () => Promise.resolve({ agent: { acp_backend: 'claude' } }) as ReturnType<typeof api.kirocrewConfig>
api.acpBackends = () => Promise.resolve({
  backends: [{
    id: 'claude', policy_id: 'claude', selectable: true, independent_setup: true, installed: 'missing',
    missing_components: [], install_command: 'npm install -g @anthropic-ai/claude-code', restart_required: false,
  }],
}) as unknown as ReturnType<typeof api.acpBackends>
api.status = () => Promise.resolve(location.pathname.includes('check-failed')
  ? { update_check_status: 'failed' }
  : { update_available: true, update_latest_version: '9.9.9' }) as ReturnType<typeof api.status>

createRoot(document.getElementById('root')!).render(
  <Provider store={store}>
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter>
        <KiroPrerequisiteGate>
          <div>Dashboard loaded</div>
        </KiroPrerequisiteGate>
      </MemoryRouter>
    </QueryClientProvider>
  </Provider>,
)
