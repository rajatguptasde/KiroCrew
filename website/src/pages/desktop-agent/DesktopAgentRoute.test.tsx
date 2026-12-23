/**
 * `/desktop-agent` and the Ask Kiro Crew feature preview. The desktop app never shows
 * the panel while the preview is off, but the page can be opened by hand: it then
 * mounts nothing of the panel, unless a run is going, which keeps its Stop.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { act, fireEvent, screen, waitFor } from '@testing-library/react'
import { api } from '../../api/client'
import type { DesktopAgentState } from '../../api/client/browserAndComputerUse'
import { DESKTOP_AGENT_STATE_QUERY_KEY } from '../../api/desktopAgentStateQuery'
import { bridge, calls, endDesktopAgentPageCase, fx, resetDesktopAgentPageCase, state } from '../../test/desktopAgentPageSetup'
import { createTestStore, renderWithProviders } from '../../test/helpers'
import { cachePreviewFlag, PREVIEW_ASK_KIRO_CREW } from '../../utils/previewFlags'
import DesktopAgentRoute from './DesktopAgentRoute'
import { INPUT_MODE_STORAGE_KEY } from './useDesktopAgentPanel'

const setPreview = (on: boolean) => act(() => { cachePreviewFlag(PREVIEW_ASK_KIRO_CREW, on) })
/** Command+D on the page; true when something took the key. */
const commandD = () => !fireEvent.keyDown(document.body, { key: 'd', code: 'KeyD', metaKey: true })

function open(initial: DesktopAgentState) {
  vi.spyOn(api, 'getDesktopAgentState').mockResolvedValue(initial)
  return renderWithProviders(<DesktopAgentRoute />, { route: '/desktop-agent', store: createTestStore() })
}

beforeEach(() => { resetDesktopAgentPageCase() })
afterEach(() => {
  endDesktopAgentPageCase()
  localStorage.removeItem(PREVIEW_ASK_KIRO_CREW)
})

describe('desktop agent route: the feature preview', () => {
  it('off with no run: draws nothing, and Command+D and a click change and send nothing', async () => {
    localStorage.setItem(INPUT_MODE_STORAGE_KEY, 'typing')
    const { queryClient } = open(state('idle'))
    await waitFor(() => expect(queryClient.getQueryData(DESKTOP_AGENT_STATE_QUERY_KEY)).toBeTruthy())
    expect(screen.queryByTestId('desktop-agent-panel')).toBeNull()
    expect(commandD()).toBe(false)
    fireEvent.pointerDown(document.body)
    expect(localStorage.getItem(INPUT_MODE_STORAGE_KEY)).toBe('typing')
    expect(calls).toEqual([])
    expect(fx.startVoice).not.toHaveBeenCalled()
    expect(api.noteDesktopAgentPanelInput).not.toHaveBeenCalled()
    expect(bridge.reportState).not.toHaveBeenCalled()

    // The same keys reach the panel once the preview is on.
    setPreview(true)
    await screen.findByTestId('desktop-agent-field')
    expect(commandD()).toBe(true)
    expect(localStorage.getItem(INPUT_MODE_STORAGE_KEY)).toBe('voice')
  })

  it('off with a run going: the page is there with Stop, tells the app when the run is over, then goes', async () => {
    const { queryClient } = open(state('running'))
    expect(await screen.findByTestId('desktop-agent-stop')).toBeInTheDocument()
    await waitFor(() => expect(bridge.reportState).toHaveBeenLastCalledWith({ live: true, listening: false }))
    act(() => { queryClient.setQueryData(DESKTOP_AGENT_STATE_QUERY_KEY, state('idle')) })
    await waitFor(() => expect(screen.queryByTestId('desktop-agent-panel')).toBeNull())
    expect(bridge.reportState).toHaveBeenLastCalledWith({ live: false, listening: false })
    expect(commandD()).toBe(false)
  })

  it('turned off while idle: the page goes, and takes no key', async () => {
    cachePreviewFlag(PREVIEW_ASK_KIRO_CREW, true)
    open(state('idle'))
    await screen.findByTestId('desktop-agent-field')
    setPreview(false)
    expect(screen.queryByTestId('desktop-agent-panel')).toBeNull()
    expect(commandD()).toBe(false)
  })

  it('turned off with words not sent: they are in the field when it is on again', async () => {
    cachePreviewFlag(PREVIEW_ASK_KIRO_CREW, true)
    localStorage.setItem(INPUT_MODE_STORAGE_KEY, 'typing')
    open(state('idle'))
    fireEvent.change(await screen.findByTestId('desktop-agent-field'), { target: { value: 'add milk to my list' } })
    setPreview(false)
    expect(screen.queryByTestId('desktop-agent-field')).toBeNull()
    setPreview(true)
    expect(await screen.findByTestId('desktop-agent-field')).toHaveValue('add milk to my list')
  })

  it('turned off during a run: Stop stays', async () => {
    cachePreviewFlag(PREVIEW_ASK_KIRO_CREW, true)
    open(state('running'))
    await screen.findByTestId('desktop-agent-stop')
    setPreview(false)
    expect(screen.getByTestId('desktop-agent-stop')).toBeInTheDocument()
  })
})
