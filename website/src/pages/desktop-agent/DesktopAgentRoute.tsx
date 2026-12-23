import { useState } from 'react'
import { useDesktopAgentState } from '../../hooks/useDesktopAgent'
import { usePreviewFlag } from '../../hooks/usePreviewFlag'
import { PREVIEW_ASK_KIRO_CREW } from '../../utils/previewFlags'
import DesktopAgentPage from './DesktopAgentPage'

/**
 * `/desktop-agent`: the panel, while its feature preview is on or a run is going.
 * Otherwise nothing of the panel is mounted, so a page opened by hand takes no
 * key and sends nothing. A panel that is live stays until it has reported to the
 * desktop app that its run is over, which only the panel does.
 */
export default function DesktopAgentRoute() {
  const preview = usePreviewFlag(PREVIEW_ASK_KIRO_CREW)
  const run = useDesktopAgentState().state?.run.state
  const [live, setLive] = useState(false)
  return preview || live || run === 'running' || run === 'paused' ? <DesktopAgentPage onLive={setLive} /> : null
}
