/* Counts the heap allocations of a program that is run with it preloaded:
   cc -O2 -shared -fPIC -o count.so heap/count.c, then LD_PRELOAD=./count.so.
   `allocations()` is the count so far. */
#define _GNU_SOURCE
#include <errno.h>
#include <stddef.h>

extern void *__libc_malloc(size_t), *__libc_calloc(size_t, size_t);
extern void *__libc_realloc(void *, size_t), *__libc_memalign(size_t, size_t);
static unsigned long made;
#define COUNT __atomic_fetch_add(&made, 1, __ATOMIC_RELAXED)

unsigned long allocations(void) { return __atomic_load_n(&made, __ATOMIC_RELAXED); }
void *malloc(size_t n) { COUNT; return __libc_malloc(n); }
void *calloc(size_t n, size_t s) { COUNT; return __libc_calloc(n, s); }
void *realloc(void *p, size_t n) { COUNT; return __libc_realloc(p, n); }
void *memalign(size_t a, size_t n) { COUNT; return __libc_memalign(a, n); }
void *aligned_alloc(size_t a, size_t n) { COUNT; return __libc_memalign(a, n); }
int posix_memalign(void **p, size_t a, size_t n) {
  COUNT;
  *p = __libc_memalign(a, n);
  return *p || !n ? 0 : ENOMEM;
}
