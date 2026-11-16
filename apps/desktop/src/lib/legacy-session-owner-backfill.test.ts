import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { DesktopConnectionConfig } from '@/global'

import { resolveLegacyOwnerBackfillScope } from './session-owner-stamp'

const ATTEMPTED_STORAGE_KEY = 'hermes.legacy-owner-backfill.attempted'

const api = vi.fn<(request: unknown) => Promise<unknown>>()

vi.mock('@/api/client', () => ({
  getApiRequestConnection: () => 'gw-b',
  hermesApi: (request: unknown) => api(request)
}))
vi.mock('@/store/connection-registry-state', () => ({
  $connectionsRegistry: { get: () => ({ connections: [{ id: 'local' }, { id: 'gw-b' }] }) },
  hasRegistryTopology: () => true
}))

function mockWindowConnectionConfig(getConnectionConfig: unknown): void {
  ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = { getConnectionConfig }
}

function clearWindowConnectionConfig(): void {
  delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
}

function remoteOauthConfig(connected: boolean): DesktopConnectionConfig {
  return {
    cloudOrg: '',
    envOverride: false,
    mode: 'remote',
    profile: null,
    remoteAuthMode: 'oauth',
    remoteOauthConnected: connected,
    remoteTokenPlainText: false,
    remoteTokenPreview: null,
    remoteTokenSet: connected,
    remoteUrl: 'https://gateway.example',
    secureTokenStorage: false,
    sshHost: '',
    sshKeyPath: '',
    sshPort: null,
    sshRemoteHermesPath: '',
    sshRemoteProfile: '',
    sshUser: ''
  }
}

const maintenance409 = new Error(
  "Error invoking remote method 'hermes:api': Error: 409: " +
    '{"detail":"Exclusive maintenance refused: Gateway runtime already owns profile /x"}'
)

interface OwnerBackfillModule {
  maybeBackfillLegacySessionOwners: () => Promise<void>
  resetLegacyOwnerBackfillAttempts: () => void
}

async function importModule(): Promise<OwnerBackfillModule> {
  return import('./legacy-session-owner-backfill')
}

async function enumerateTwice(): Promise<number> {
  const { maybeBackfillLegacySessionOwners } = await importModule()
  await maybeBackfillLegacySessionOwners()
  await maybeBackfillLegacySessionOwners()

  return api.mock.calls.length
}

describe('maybeBackfillLegacySessionOwners (one-shot per scope)', () => {
  beforeEach(async () => {
    api.mockReset()
    clearWindowConnectionConfig()
    localStorage.removeItem(ATTEMPTED_STORAGE_KEY)
    const { resetLegacyOwnerBackfillAttempts } = await importModule()
    resetLegacyOwnerBackfillAttempts()
  })

  it('treats the owning gateway\'s 409 maintenance refusal as terminal, like version skew', async () => {
    // The gateway answers 409 for as long as it owns the profile: re-arming here is a request
    // storm the backend will keep refusing. Reported and verified by @ahrazzle (#106742).
    api.mockRejectedValue(maintenance409)
    expect(await enumerateTwice()).toBe(1)
  })

  it('persists the terminal scope across a renderer reload (fresh module evaluation)', async () => {
    // The attempted marker used to live in a module-level Set, so every reload
    // re-probed scopes the backend had already answered 409 — the every-10s
    // "session write refused" spam. A fresh module evaluation must re-seed the
    // marker from storage instead of re-arming it.
    api.mockRejectedValue(maintenance409)
    const first = await importModule()
    await first.maybeBackfillLegacySessionOwners()
    expect(api).toHaveBeenCalledTimes(1)

    vi.resetModules()
    api.mockClear()
    const fresh = await importModule()
    await fresh.maybeBackfillLegacySessionOwners()
    expect(api).toHaveBeenCalledTimes(0)
  })

  it('writes the attempted marker to localStorage when the backend refuses with 409', async () => {
    api.mockRejectedValue(maintenance409)
    const { maybeBackfillLegacySessionOwners } = await importModule()
    await maybeBackfillLegacySessionOwners()

    const persisted: Record<string, number> = JSON.parse(
      localStorage.getItem(ATTEMPTED_STORAGE_KEY) ?? '{}'
    )

    expect(Object.keys(persisted)).toContain('gw-b::')
  })

  it('re-arms the scope after a transient failure so the next enumeration retries', async () => {
    api.mockRejectedValue(new Error('503: {"detail":"storage_unavailable"}'))
    expect(await enumerateTwice()).toBe(2)
  })

  it('never posts the backfill from an unsigned-in remote-OAuth window', async () => {
    // The omasky window state: remote gateway over OAuth, session not live.
    // The renderer cycles toward sign-in re-arm the attempted markers on every
    // reload, so letting it post owner-backfill produces endless maintenance
    // refusals on the backend. Suppressed WITHOUT marking the scope, so the
    // backfill still fires once the user actually signs in.
    mockWindowConnectionConfig(async () => remoteOauthConfig(false))
    expect(await enumerateTwice()).toBe(0)

    // ...and the suppressed scope stays fresh: a signed-in window posts once.

    mockWindowConnectionConfig(async () => remoteOauthConfig(true))
    const { maybeBackfillLegacySessionOwners } = await importModule()
    api.mockResolvedValue({ ok: true, profile: '', stamped: 0 })
    await maybeBackfillLegacySessionOwners()
    expect(api).toHaveBeenCalledTimes(1)
  })

  it('posts the backfill from a signed-in remote-OAuth window', async () => {
    mockWindowConnectionConfig(async () => remoteOauthConfig(true))
    api.mockResolvedValue({ ok: true, profile: '', stamped: 0 })
    expect(await enumerateTwice()).toBe(1)
  })

  it('posts the backfill when no window connection config is available (webapp surface)', async () => {
    api.mockResolvedValue({ ok: true, profile: '', stamped: 0 })
    expect(await enumerateTwice()).toBe(1)
  })

  it('posts the backfill when the config probe fails (fail open to existing behaviour)', async () => {
    mockWindowConnectionConfig(async () => {
      throw new Error('ipc unavailable')
    })
    api.mockResolvedValue({ ok: true, profile: '', stamped: 0 })
    expect(await enumerateTwice()).toBe(1)
  })
})

describe('resolveLegacyOwnerBackfillScope (#94724 single-match owner backfill)', () => {
  it('targets the serving registered connection (the backend that serves a page owns its rows)', () => {
    const scope = resolveLegacyOwnerBackfillScope({
      hasRegistryTopology: true,
      registryConnectionIds: ['local', 'gw-b', 'gw-c'],
      servingConnectionId: 'gw-b'
    })

    expect(scope).toEqual({ connectionId: 'gw-b', profile: null })
  })

  it('targets the primary store when the primary pool is serving', () => {
    // The primary's own per-profile store is a single known owner even with
    // several registered connections — its rows can live nowhere else.
    const scope = resolveLegacyOwnerBackfillScope({
      hasRegistryTopology: true,
      registryConnectionIds: ['gw-b', 'gw-c'],
      servingConnectionId: null
    })

    expect(scope).toEqual({ connectionId: null, profile: null })
  })

  it("treats the explicit 'local' source as the primary store", () => {
    expect(
      resolveLegacyOwnerBackfillScope({
        hasRegistryTopology: true,
        registryConnectionIds: ['gw-b'],
        servingConnectionId: 'local'
      })
    ).toEqual({ connectionId: null, profile: null })
  })

  it('fails closed when the serving source is unknown and several backends could own the store', () => {
    // Multi-candidate: never guess. The rows stay NULL and the read-only
    // stored-transcript path keeps their history reachable.
    expect(
      resolveLegacyOwnerBackfillScope({
        hasRegistryTopology: true,
        registryConnectionIds: ['gw-b', 'gw-c'],
        servingConnectionId: undefined
      })
    ).toBeNull()
  })

  it('resolves the single registered backend when the serving source is unknown but only one candidate exists', () => {
    expect(
      resolveLegacyOwnerBackfillScope({
        hasRegistryTopology: true,
        registryConnectionIds: ['local', 'gw-b'],
        servingConnectionId: undefined
      })
    ).toEqual({ connectionId: 'gw-b', profile: null })
  })

  it('fails closed when the serving connection is not in the registry', () => {
    expect(
      resolveLegacyOwnerBackfillScope({
        hasRegistryTopology: true,
        registryConnectionIds: ['gw-b'],
        servingConnectionId: 'gw-unregistered'
      })
    ).toBeNull()
  })

  it('does nothing without registry topology (legacy single-backend installs are unaffected)', () => {
    expect(
      resolveLegacyOwnerBackfillScope({
        hasRegistryTopology: false,
        registryConnectionIds: [],
        servingConnectionId: null
      })
    ).toBeNull()
  })
})
