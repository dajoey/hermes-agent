/** Pragma: seal_child.c — LD_PRELOAD constructor to re-seal an exec'd child.
 *
 * Loaded via LD_PRELOAD; its constructor runs before any user code in the child
 * process, calling prctl(PR_SET_DUMPABLE, 0) so that /proc/<pid>/environ of the
 * child falls back to root ownership (EACCES for same-uid readers).
 *
 * This closes the exec gap: the parent worker was sealed with PR_SET_DUMPABLE=0,
 * but execve resets dumpable to 1. The library restores the seal.
 *
 * No dependencies beyond libc. Safe to pre-load into any same-uid process.
 */
#include <sys/prctl.h>
#include <linux/prctl.h>

__attribute__((constructor))
static void seal_child(void)
{
    prctl(PR_SET_DUMPABLE, 0, 0, 0, 0);
}
