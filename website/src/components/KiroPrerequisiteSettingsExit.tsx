import { createContext, useCallback, useContext, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { useNavigate } from 'react-router-dom'
import { ArrowRight, Download } from 'lucide-react'

import { api } from '../api/client'
import { useUpdateReminders } from '../hooks/useUpdateReminders'
import { useUpdateSubscription, type UpdateState } from '../hooks/useUpdateSubscription'
import { i18nT } from '../i18n/t'
import { useAppSelector } from '../store'
import type { StatusData } from '../types'
import { containerImageUpdateDue } from '../utils/releaseVersion'
import ErrorNotice from './ErrorNotice'
import { settingsPath } from './settingsPath'
import { Btn } from './ui'

/** The gateway checks for updates shortly after it starts, so a screen opened before that asks again. */
const UPDATE_POLL_MS = 60_000

/** How a setup screen lets the app behind it open; null where the screen may not. */
export const SettingsExitContext = createContext<(() => void) | null>(null)

/**
 * The app was opened from a setup screen's Settings button on this page load, so
 * first run's own chapters wait for the next load instead of covering Settings.
 */
export const LeftForSettingsContext = createContext(false)

/** Whether the setup gate was left for Settings. Lasts for this page load; nothing is saved. */
export function useSettingsExit(admit: () => void) {
  const [left, setLeft] = useState(false)
  const leave = useCallback(() => {
    admit()
    setLeft(true)
  }, [admit])
  return { left, leave }
}

/** The waiting update as one line, or null. The top-bar pill that says it is part of the app the gate covers. */
function useUpdateLine(status: StatusData | undefined, build: UpdateState | null | undefined): string | null {
  const desktop = useAppSelector(s => s.dashboard.desktopUpdateAvailable)
  const ready = status?.update_restart_ready === true
  const armed = !!status?.update_armed_version
  const due = desktop || ready || armed || status?.update_available === true || containerImageUpdateDue(status)
  const reminders = useUpdateReminders({ enabled: due }).on || status?.update_required === true
  if (!due || !reminders) return null
  // UpdatePill's order of states. No percent: this line is a live region, and each tick would be read out.
  if (build?.state === 'downloading') return i18nT('components.updatePill.downloading')
  if (build?.state === 'installing') return i18nT('components.updatePill.installing')
  if (build?.state === 'downloaded' || ready) return i18nT('components.updatePill.update_ready')
  // The gateway's own install, as `selectUpdateInstalling` reads it from the app's store.
  const step = status?.update_progress?.step
  if (step && !['done', 'failed', 'error', 'restarting'].includes(step)) return i18nT('components.updatePill.installing')
  if (armed) return i18nT('components.updatePill.update_when_i_restart')
  // Each offer names its own version. A checkout only behind by commits offers the running one: name none.
  const target = status?.update_available ? status.update_latest_version_display || status.update_latest_version : status?.update_image_version
  // The desktop app's other events (a recheck, an error) carry the running version.
  const offered = build?.state === 'found' || build?.state === 'available' ? build.version : ''
  const version = desktop ? offered : [status?.version, status?.version_display].includes(target) ? '' : target
  return version
    ? i18nT('pages.settings.aboutPanel.named_update_available', { name: 'Kiro Crew', version })
    : i18nT('components.updatePill.update_available')
}

function Exit({ leave }: { leave: () => void }) {
  const navigate = useNavigate()
  const statusQuery = useQuery<StatusData>({
    queryKey: ['setup-update-status'],
    queryFn: () => api.status(),
    refetchInterval: UPDATE_POLL_MS,
  })
  useUpdateSubscription(true)
  const { data: build } = useQuery<UpdateState | null>({
    queryKey: ['update-state'],
    queryFn: () => null,
    enabled: false, // populated by useUpdateSubscription above
    staleTime: Infinity,
  })
  const update = useUpdateLine(statusQuery.data, build)
  const checkFailed = statusQuery.isError || statusQuery.data?.update_check_status === 'failed'
    || (build?.state === 'error' && build.phase === 'check')
  const openSettings = (tab: string) => { leave(); navigate(settingsPath({ tab })) }
  return (
    <div className="mt-5 space-y-3 border-t border-border pt-4 text-[13px]" data-testid="setup-settings-exit">
      {update && (
        <div role="status" className="flex flex-wrap items-center gap-x-3 gap-y-2 text-text" data-testid="setup-update-notice">
          <span className="inline-flex items-center gap-1.5">
            <Download className="lucide-inline text-accent" aria-hidden="true" />
            {update}
          </span>
          <Btn type="button" onClick={() => openSettings('about')}>
            {i18nT('components.updatePill.open_update_settings')}
          </Btn>
        </div>
      )}
      {/* No hand-off: OtherCodingAgents above holds the unsaved agent choice in
          `picked` until Use is pressed; navigating to the chat would lose it. */}
      <ErrorNotice
        impact="minor"
        message={checkFailed ? i18nT('pages.discoverPage.updates_check_failed') : null}
        testId="setup-update-error"
      />
      <Btn type="button" onClick={() => openSettings('agent')}>
        {i18nT('components.firstRunHarnessSetup.open_settings')}
        <ArrowRight className="lucide-inline" aria-hidden="true" />
      </Btn>
    </div>
  )
}

/** The way from a setup screen to Settings, and to the update waiting there. */
export default function SetupSettingsExit() {
  const leave = useContext(SettingsExitContext)
  return leave ? <Exit leave={leave} /> : null
}
