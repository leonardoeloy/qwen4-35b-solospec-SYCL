// Private diagnostic. Request deterministic primitives on each new oneDNN attribute.
#define _GNU_SOURCE
#include <oneapi/dnnl/dnnl.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdlib.h>
#include <stdio.h>

static pthread_once_t init = PTHREAD_ONCE_INIT;
static __typeof__(&dnnl_primitive_attr_create) create_attr;
static __typeof__(&dnnl_primitive_attr_set_deterministic) deterministic;
static void resolve(void) {
    void *lib = dlopen("libdnnl.so.3", RTLD_NOW|RTLD_NOLOAD);
    if (!lib) abort();
    create_attr = dlsym(lib, "dnnl_primitive_attr_create");
    deterministic = dlsym(lib, "dnnl_primitive_attr_set_deterministic");
    if (!create_attr || !deterministic) abort();
    fprintf(stderr, "q4_deterministic_dnnl active\n");
}
dnnl_status_t dnnl_primitive_attr_create(dnnl_primitive_attr_t *out) {
    pthread_once(&init,resolve);
    dnnl_status_t status=create_attr(out);
    if (status==dnnl_success && deterministic(*out,1)!=dnnl_success) abort();
    return status;
}
