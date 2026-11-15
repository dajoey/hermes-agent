#include <sys/prctl.h>

/* __attribute__((constructor)) ensures this runs before main() in any
 * exec'd child that inherits LD_PRELOAD. It sets PR_SET_DUMPABLE=0 so
 * /proc/<pid>/environ of the child becomes unreadable to same-uid
 * processes — the same limit the parent worker's own seal enforces. */
__attribute__((constructor))
static void seal_child(void) {
    prctl(PR_SET_DUMPABLE, 0, 0, 0, 0);
}
