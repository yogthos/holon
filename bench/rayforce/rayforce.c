/* Distances on a grid of places, and lookups in a table of episodes.
   A search goes at most 255 steps far, so the largest grid is not covered. */
#include <rayforce.h>
#include "mem/heap.h"
#include "ops/ops.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Not in the public header. */
ray_t *ray_graph_build_fn(ray_t **, int64_t);
ray_t *ray_graph_dijkstra_fn(ray_t **, int64_t);

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

static ray_t *checked(ray_t *r, const char *what) {
  if (RAY_IS_ERR(r)) {
    const char *why = ray_error_msg();
    fprintf(stderr, "%s: %s\n", what, why ? why : "failed");
    exit(1);
  }
  return r;
}

static void query(const char *name, const char *q, int times) {
  long rows = 0;
  double start = now();
  for (int i = 0; i < times; i++) {
    ray_t *r = checked(ray_eval_str(q), name);
    rows = !r ? 0 : r->type == RAY_TABLE ? (long)ray_table_nrows(r) : (long)ray_len(r);
    ray_release(r);
  }
  printf("rayforce %-28s %9.4f ms  rows %ld\n", name, (now() - start) / times, rows);
}

static ray_t *with_column(ray_t *table, const char *name, int type, void *data, long n) {
  ray_t *col = ray_vec_from_raw(type, data, n);
  table = ray_table_add_col(table, ray_sym_intern(name, strlen(name)), col);
  ray_release(col);
  return table;
}

static void distances(int side) {
  static const int step[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
  long places = (long)side * side, edges = 0, rows = 0;
  int times = places < 2000 ? 200 : 5;
  int64_t *from = malloc(places * 4 * sizeof *from), *to = malloc(places * 4 * sizeof *to);
  double *cost = malloc(places * 4 * sizeof *cost), build = 0, search = 0;
  if (!from || !to || !cost) exit(1);
  for (int x = 0; x < side; x++)
    for (int y = 0; y < side; y++)
      for (int i = 0; i < 4; i++) {
        int a = x + step[i][0], b = y + step[i][1];
        if (a < 0 || b < 0 || a >= side || b >= side) continue;
        from[edges] = x * side + y;
        to[edges] = a * side + b;
        cost[edges++] = 1 + ((x * 7 + y * 13 + i) % 5) / 10.0;
      }
  for (int r = 0; r < times; r++) {
    double start = now();
    ray_t *table = ray_table_new(3);
    table = with_column(table, "src", RAY_I64, from, edges);
    table = with_column(table, "dst", RAY_I64, to, edges);
    table = with_column(table, "w", RAY_F64, cost, edges);
    ray_t *args[4] = {table, ray_sym(ray_sym_intern("src", 3)),
                      ray_sym(ray_sym_intern("dst", 3)), ray_sym(ray_sym_intern("w", 1))};
    ray_t *graph = checked(ray_graph_build_fn(args, 4), "build");
    build += now() - start;
    start = now();
    ray_t *source = ray_alloc(0);
    source->type = -RAY_I64;
    source->i64 = 0;
    ray_t *ask[2] = {graph, source};
    ray_t *out = checked(ray_graph_dijkstra_fn(ask, 2), "search");
    rows = ray_table_nrows(out);
    search += now() - start;
    ray_release(out);
    ray_release(graph);
    ray_release(table);
  }
  printf("rayforce places %6ld  build %9.4f ms  distances from one %9.4f ms  rows %ld\n",
         places, build / times, search / times, rows);
  free(from);
  free(to);
  free(cost);
}

int main(void) {
  if (!ray_runtime_create(0, 0)) return 1;
  int sides[] = {5, 32, 100, 316}, rows[] = {10000, 100000};
  for (int i = 0; i < 4; i++) distances(sides[i]);
  for (int i = 0; i < 2; i++) {
    int n = rows[i];
    char make[512];
    snprintf(make, sizeof make,
             "(set e (table [id cell state end sal] (list (til %d) (%% (* 7919 (til %d)) 400) "
             "(%% (til %d) 9) (til %d) (%% (* 31 (til %d)) 97))))", n, n, n, n, n);
    printf("rows %d\n", n);
    query("make", make, 1);
    query("by cell and state", "(select {from: e where: (and (== cell 37) (== state 3))})", 200);
    query("last 32 of a cell", "(take (select {from: e where: (== cell 37) desc: end}) 32)", 200);
    query("count by cell", "(select {from: e by: cell n: (count id)})", 50);
    query("append a row (memory)", "(insert 'e (list 1 2 3 4 5))", 50);
  }
  return 0;
}
