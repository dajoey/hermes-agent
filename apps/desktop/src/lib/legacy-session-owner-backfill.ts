/**
 * One-shot durable owner backfill for legacy NULL-profile session rows
 * (#94724 legacy-session migration).
 *
 * The #95407 durable-ownership work made owner resolution fail closed under
 * registry topology, but shipped no migration for rows minted BEFORE
 * ownership existed (`profile_name = NULL` in state.db). On any install with
 * ≥2 registered connections every one of those rows became unresumable — the
 * reporter's install had 1,120 of 1,122 rows stranded with their transcripts
 * fully intact.
 *
 * This module is the desktop half of the migration: at enumeration time,
 * when a served page contains legacy unowned rows AND the owner is a single
 * match (see `resolveLegacyOwnerBackfillScope`), ask that backend — over the
 * existing session-update REST surface — to stamp its own legacy rows with
 * its own serving-profile identity. Ambiguous topologies are left alone
 * (fail closed); the read-only stored-transcript path keeps their history
 * reachable.
 *
 * The request is one-shot per (connection, profile) scope. The attempted
 * marker persists in localStorage, not renderer memory: a marker that died
 * with the renderer made every reload or re-mount re-probe scopes the
 * backend had already answered 409/404 — the every-10s "session write
 * refused" spam while an owning gateway runs. A transport failure re-arms
 * the scope so the next refresh retries; a backend without the endpoint
 * (version skew) or a backend that refuses offline maintenance because it
 * owns the profile (409, the steady state while that gateway runs) stays
 * armed-off across renderer lifetimes — retrying either every enumeration is
 * a request storm the backend will keep refusing. Terminal markers expire
 * (TTL below) so a backend upgraded to add the endpoint re-probes eventually.
 *
 * An unauthenticated remote-OAuth window never posts the backfill at all:
 * with no live session it has no owner identity to stamp rows with, and its
 * renderer cycles toward sign-in would otherwise re-probe (fresh marker set
 * per reload) a backend that only answers with maintenance refusals.
 */
import { getApiRequestConnection, hermesApi } from '@/api/client'
import type { DesktopConnectionConfig } from '@/global'
import { isMissingRestEndpoint, isOfflineMaintenance } from '@/lib/gateway-rpc'
import { resolveLegacyOwnerBackfillScope } from '@/lib/session-owner-stamp'
import { $connectionsRegistry, hasRegistryTopology } from '@/store/connection-registry-state'

// ---------------------------------------------------------------------------
// Attempted-scope persistence
// ---------------------------------------------------------------------------

const ATTEMPTED_STORAGE_KEY = 'hermes.legacy-owner-backfill.attempted'
// Terminal answers (404 version skew, 409 owning gateway) are re-probed after
// this long: a backend that later gains the endpoint (or stops owning the
// profile) gets its backfill eventually without any scope being sticky forever.
const ATTEMPTED_TTL_MS = 7 * 24 * 60 * 60 * 1000
const ATTEMPTED_MAX_ENTRIES = 200

/** scope key -> epoch ms the scope was last attempted. */
type AttemptedScopes = Record<string, number>

const attemptedScopes = new Set<string>()

function readPersistedScopes(): AttemptedScopes {
  try {
    const raw = window.localStorage.getItem(ATTEMPTED_STORAGE_KEY)

    if (!raw) {
      return {}
    }

    const parsed: unknown = JSON.parse(raw)

    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      return {}
    }

    const now = Date.now()

    return Object.fromEntries(
      Object.entries(parsed as AttemptedScopes).filter(
        ([, at]) => typeof at === 'number' && now - at < ATTEMPTED_TTL_MS
      )
    )
  } catch {
    return {}
  }
}

function writePersistedScopes(scopes: AttemptedScopes): void {
  try {
    const entries = Object.entries(scopes)
      .sort(([, a], [, b]) => a - b)
      .slice(-ATTEMPTED_MAX_ENTRIES)

    window.localStorage.setItem(ATTEMPTED_STORAGE_KEY, JSON.stringify(Object.fromEntries(entries)))
  } catch {
    // Storage unavailable (quota, privacy mode): the in-memory set still
    // gates this renderer lifetime, which is the pre-persistence behaviour.
  }
}

// Fresh module evaluation (renderer reload, re-mount after HMR) re-seeds the
// in-memory set from storage — that re-seed is the fix for the reload loop.
for (const key of Object.keys(readPersistedScopes())) {
  attemptedScopes.add(key)
}

function markAttemptedScope(key: string): void {
  attemptedScopes.add(key)

  const persisted = readPersistedScopes()
  persisted[key] = Date.now()
  writePersistedScopes(persisted)
}

function forgetAttemptedScope(key: string): void {
  attemptedScopes.delete(key)

  const persisted = readPersistedScopes()

  if (key in persisted) {
    delete persisted[key]
    writePersistedScopes(persisted)
  }
}

/** Test seam: forget which scopes were already backfilled (memory + storage). */
export function resetLegacyOwnerBackfillAttempts(): void {
  attemptedScopes.clear()

  try {
    window.localStorage.removeItem(ATTEMPTED_STORAGE_KEY)
  } catch {
    // Ignore: nothing to clear is the same as cleared.
  }
}

function scopeKey(connectionId: null | string, profile: null | string): string {
  return `${connectionId ?? 'local'}::${profile ?? ''}`
}

// ---------------------------------------------------------------------------
// Unauthenticated remote-OAuth gate
// ---------------------------------------------------------------------------

/**
 * True when this window's primary backend is remote/cloud over OAuth with no
 * live session — the boot-failure overlay's `isRemoteReauthFailure` verdict,
 * re-derived here to keep this lib free of the component copy layer. An
 * unauthenticated remote client has no owner identity to stamp rows with, and
 * its renderer cycles toward sign-in re-arm the (previously per-lifetime)
 * attempted markers on every reload — so letting it post owner-backfill only
 * produces maintenance refusals on the backend, forever.
 */
function remoteOauthUnsignedIn(config: DesktopConnectionConfig | null | undefined): boolean {
  if (!config) {
    return false
  }

  const remoteLike = (config.mode === 'remote' || config.mode === 'cloud') && Boolean(config.remoteUrl)

  return remoteLike && config.remoteAuthMode === 'oauth' && !config.remoteOauthConnected
}

async function windowRemoteOauthUnsignedIn(): Promise<boolean> {
  const getConfig = window.hermesDesktop?.getConnectionConfig

  if (!getConfig) {
    // Not the native Desktop bridge (webapp surface): no window-level config
    // to consult; the bootstrap auth gate covers those surfaces elsewhere.
    return false
  }

  try {
    return remoteOauthUnsignedIn(await getConfig(null))
  } catch {
    return false
  }
}

// ---------------------------------------------------------------------------
// Backfill
// ---------------------------------------------------------------------------

/**
 * Fire-and-forget: enumeration paths call this on every served page. It is
 * synchronous-cheap on the no-op paths (no registry topology, scope already
 * attempted) and never blocks or fails the list request that triggered it.
 */
export async function maybeBackfillLegacySessionOwners(): Promise<void> {
  const scope = resolveLegacyOwnerBackfillScope({
    hasRegistryTopology: hasRegistryTopology(),
    registryConnectionIds: ($connectionsRegistry.get()?.connections ?? []).map(
      (connection: { id: string }) => connection.id
    ),
    servingConnectionId: getApiRequestConnection()
  })

  if (!scope) {
    return
  }

  const key = scopeKey(scope.connectionId, scope.profile)

  if (attemptedScopes.has(key)) {
    return
  }

  // Unauthenticated remote windows are suppressed WITHOUT marking the scope:
  // after the user signs in, the scope is still fresh and the backfill fires.
  if (await windowRemoteOauthUnsignedIn()) {
    return
  }

  markAttemptedScope(key)

  try {
    const result = await hermesApi<{ ok: boolean; profile: string; stamped: number }>({
      ...(scope.connectionId ? { connectionId: scope.connectionId } : {}),
      ...(scope.profile ? { profile: scope.profile } : {}),
      path: '/api/sessions/owner-backfill',
      method: 'POST',
      body: scope.profile ? { profile: scope.profile } : {}
    })

    if (result.stamped > 0) {
      console.info(
        `[legacy-session-owner-backfill] stamped ${result.stamped} legacy session row(s) ` +
          `with profile "${result.profile}" on ${scope.connectionId ?? 'the primary backend'}`
      )
    }
  } catch (error) {
    // Terminal for this scope: version skew (no endpoint) or the owning
    // gateway's 409 maintenance refusal. Keep the scope marked (now across
    // renderer lifetimes) so we don't re-probe a route that will answer the
    // same way every refresh.
    if (isMissingRestEndpoint(error) || isOfflineMaintenance(error)) {
      return
    }

    // Transient failure: re-arm so the next enumeration retries.
    forgetAttemptedScope(key)
  }
}
