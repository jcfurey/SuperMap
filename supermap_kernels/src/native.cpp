// Compiled kernels for SuperMap's semantic_mapping package.
//
// Each function reimplements one NumPy/SciPy routine of semantic_mapping
// (named in its docstring) with the same inputs, outputs and semantics; the
// Python code stays the reference implementation and the fallback when this
// module is not installed. Neighbour searches use a uniform grid instead of a
// KD-tree, run one query per point without temporaries, and release the GIL.
//
// Neighbour semantics follow scipy.spatial.cKDTree.query(k=..., distance_upper_bound=r):
// a point is a neighbour when its squared distance is strictly below r^2, and the
// k nearest are kept. cKDTree orders equal distances by its tree layout; here they
// are ordered by point index, so results are deterministic and independent of the
// thread count, and equal SciPy's wherever no tie decides which point is k-th.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include "supermap_kernels/mask_runs.hpp"
#include "supermap_kernels/camera_annotation.hpp"
#include "supermap_kernels/voxel_index.hpp"
#include "supermap_kernels/persistent_graph.hpp"
#include "supermap_kernels/persistent_map.hpp"
#include "supermap_kernels/region_summary.hpp"
#include "supermap_kernels/object_geometry.hpp"
#include "supermap_kernels/object_depth.hpp"
#include "supermap_kernels/object_records.hpp"
#include "supermap_kernels/object_obb.hpp"
#include "spatial_grid.hpp"
#include "surface_math.hpp"
#include "supermap_kernels/pinhole_projection.hpp"
#ifdef SUPERMAP_HAS_CUDA
#include "supermap_kernels/cuda_projection.hpp"
#include "supermap_kernels/cuda_annotation.hpp"
#include "supermap_kernels/cuda_surface_graph.hpp"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace py = pybind11;

namespace {

using Index = std::int64_t;
using Points = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Indices = py::array_t<Index, py::array::c_style | py::array::forcecast>;
using Labels = py::array_t<std::int32_t, py::array::c_style | py::array::forcecast>;
using Flags = py::array_t<bool, py::array::c_style | py::array::forcecast>;

int thread_count(int workers) {
#ifdef _OPENMP
  return workers > 0 ? workers : omp_get_max_threads();
#else
  (void)workers;
  return 1;
#endif
}

// Threads for `work` items: one below `min_work`. Waking a thread team for a
// small input costs more than it saves, and its spinning workers then compete
// with NumPy's BLAS threads for the cores (a per-detection crop, a VGA frame).
int thread_count(int workers, Index work, Index min_work) { return work < min_work ? 1 : thread_count(workers); }

constexpr Index kParallelQueries = 16384;       // neighbour searches, normals, edges, within
constexpr Index kParallelPixels = Index{1} << 19;  // image kernels (about 1024 x 512)
constexpr Index kParallelEdges = Index{1} << 20;   // edge remapping

Index rows_of(const Points& points, const char* name) {
  if (points.ndim() != 2 || points.shape(1) != 3) {
    throw std::invalid_argument(std::string(name) + " must have shape (N, 3)");
  }
  return points.shape(0);
}

void check_indices(const Indices& index, Index n) {
  if (index.ndim() != 1) throw std::invalid_argument("index must be one-dimensional");
  const Index* data = index.data();
  for (Index i = 0; i < index.shape(0); ++i) {
    if (data[i] < 0 || data[i] >= n) throw std::out_of_range("index out of range");
  }
}

// Every coordinate finite and small enough that its grid cell index fits in
// int64. Checked before any parallel region, where exceptions cannot propagate.
void check_coordinates(const double* p, Index n, double radius, const char* name) {
  const double limit = 1e18 * radius;
  for (Index i = 0; i < 3 * n; ++i) {
    if (!(std::fabs(p[i]) < limit)) throw std::invalid_argument(std::string(name) + " must be finite");
  }
}

// ----------------------------------------------------------------------------- grid

using supermap_kernels::detail::Cell;
using supermap_kernels::detail::Grid;
using supermap_kernels::detail::squared_distance;
using supermap_kernels::detail::normal_from;
using supermap_kernels::detail::keep_edge;


using Neighbours = std::vector<std::pair<double, Index>>;
using Ranges = std::vector<std::pair<std::size_t,std::size_t>>;

// Same distance ordering and k-tie rule for grouped and arbitrary queries.
void nearest_for_point(const Grid& grid,const double* q,const Ranges& ranges,double r2,
                       std::size_t k,Neighbours& found) {
  found.clear();
  for (const auto& range:ranges) {
    for (std::size_t slot=range.first;slot<range.second;++slot) {
      const double d2=squared_distance(grid.coords(slot),q);
      if (d2<r2) found.emplace_back(d2,grid.point_index(slot));
    }
  }
  if (found.size()>k) {
    std::nth_element(found.begin(),found.begin()+static_cast<std::ptrdiff_t>(k),found.end());
    found.resize(k);
  }
  std::sort(found.begin(),found.end());
}


// Calls visit(i, neighbours) for every query position i in [0, m): the (at most)
// k points with d^2 < r2 around points[index[i]], ordered by (d^2, point index).
// Queries are grouped by grid cell so each neighbourhood is looked up once per
// cell; groups run in parallel, and visit must only write data owned by i.
template <class Visit>
void visit_nearest(const Grid& grid, const double* points, const Index* index, Index m, double r2, std::size_t k,
                   int threads, Visit visit) {
  std::vector<std::pair<Cell, Index>> queries(static_cast<std::size_t>(m));
  for (Index i = 0; i < m; ++i) queries[i] = {grid.cell_of(points + 3 * index[i]), i};
  std::sort(queries.begin(), queries.end(), [](const auto& a, const auto& b) {
    return a.first == b.first ? a.second < b.second : a.first < b.first;
  });
  std::vector<std::size_t> starts;
  for (std::size_t j = 0; j < queries.size(); ++j) {
    if (j == 0 || !(queries[j].first == queries[j - 1].first)) starts.push_back(j);
  }
  starts.push_back(queries.size());
  const Index groups = static_cast<Index>(starts.size()) - 1;
#pragma omp parallel num_threads(threads)
  {
    std::vector<std::pair<std::size_t, std::size_t>> ranges;
    Neighbours found;
#pragma omp for schedule(dynamic, 8)
    for (Index g = 0; g < groups; ++g) {
      grid.neighbourhood(queries[starts[g]].first, ranges);
      for (std::size_t j = starts[g]; j < starts[g + 1]; ++j) {
        const Index i = queries[j].second;
        const double* q = points + 3 * index[i];
        nearest_for_point(grid,q,ranges,r2,k,found);
        visit(i, found);
      }
    }
  }
}

// A fresh snapshot queries every stored point exactly once. Reuse the
// already-sorted grid groups instead of constructing and sorting queries.
// The callback's index is the ORIGINAL point index, not its storage slot.
template<class Visit>
void visit_all_nearest(const Grid& grid,double r2,std::size_t k,int threads,Visit visit) {
  const auto& groups=grid.groups();
#pragma omp parallel num_threads(threads)
  {
    Ranges ranges;
    Neighbours found;
#pragma omp for schedule(dynamic,8)
    for (Index g=0;g<static_cast<Index>(groups.size());++g) {
      const auto& group=groups[g];
      grid.neighbourhood(group.cell,ranges);
      for (auto i=group.begin;i<group.end;++i) {
        nearest_for_point(grid,grid.coords(i),ranges,r2,k,found);
        visit(grid.point_index(i),found);
      }
    }
  }
}

// ---------------------------------------------------------------- 3x3 symmetric eigen

// Eigenvalues (ascending) and unit eigenvectors (columns of v) of a symmetric
// 3x3 matrix by cyclic Jacobi rotations, accurate to machine precision.


void check_radius(double radius) {
  if (!(radius > 0) || !std::isfinite(radius)) throw std::invalid_argument("radius must be finite and positive");
}

// Concatenates per-query edge lists (query i: kept[i * k + j], j < counts[i]) into rows/cols, in query order.
py::tuple collect_edges(const Index* rows_of_query, Index m, std::size_t k, const std::vector<std::int32_t>& kept,
                        const std::vector<std::uint32_t>& counts) {
  std::size_t total = 0;
  for (auto c : counts) total += c;
  py::array_t<std::int32_t> rows(static_cast<Index>(total)), cols(static_cast<Index>(total));
  std::int32_t* out_r = rows.mutable_data();
  std::int32_t* out_c = cols.mutable_data();
  std::size_t e = 0;
  for (Index i = 0; i < m; ++i) {
    for (std::uint32_t j = 0; j < counts[i]; ++j, ++e) {
      out_r[e] = static_cast<std::int32_t>(rows_of_query[i]);
      out_c[e] = kept[static_cast<std::size_t>(i) * k + j];
    }
  }
  return py::make_tuple(rows, cols);
}

py::tuple surface_normals(Points points, Indices index, double radius, int max_neighbors, int workers) {
  const Index n = rows_of(points, "points");
  check_indices(index, n);
  if (max_neighbors < 1) throw std::invalid_argument("max_neighbors must be positive");
  check_radius(radius);
  const Index m = index.shape(0);
  py::array_t<double> normals({m, static_cast<Index>(3)});
  py::array_t<bool> reliable(m);
  if (m == 0) return py::make_tuple(normals, reliable);
  const double* p = points.data();
  const Index* idx = index.data();
  double* out_n = normals.mutable_data();
  bool* out_r = reliable.mutable_data();
  const std::size_t k = static_cast<std::size_t>(std::min<Index>(n, max_neighbors));
  check_coordinates(p, n, radius, "points");
  {
    py::gil_scoped_release release;
    const Grid grid(p, n, radius);
    visit_nearest(grid, p, idx, m, radius * radius, k, thread_count(workers, m, kParallelQueries), [&](Index i, const Neighbours& found) {
      normal_from(p, found.size(), [&](std::size_t j) { return found[j].second; }, out_n + 3 * i, out_r + i);
    });
  }
  return py::make_tuple(normals, reliable);
}

py::tuple surface_edges(Points points, Points normals, Flags reliable, Indices index, double radius, int max_neighbors,
                        double cos_angle, double plane_tolerance, int workers) {
  const Index n = rows_of(points, "points");
  if (rows_of(normals, "normals") != n || reliable.ndim() != 1 || reliable.shape(0) != n) {
    throw std::invalid_argument("normals and reliable must have one row per point");
  }
  if (n > std::numeric_limits<std::int32_t>::max()) throw std::invalid_argument("too many points for int32 edges");
  check_indices(index, n);
  if (max_neighbors < 1) throw std::invalid_argument("max_neighbors must be positive");
  check_radius(radius);
  const Index m = index.shape(0);
  const double* p = points.data();
  const double* nv = normals.data();
  const bool* rel = reliable.data();
  const Index* idx = index.data();
  const std::size_t k = static_cast<std::size_t>(std::min<Index>(n, max_neighbors));
  check_coordinates(p, n, radius, "points");
  std::vector<std::int32_t> kept(static_cast<std::size_t>(m) * k);
  std::vector<std::uint32_t> counts(static_cast<std::size_t>(m), 0);
  {
    py::gil_scoped_release release;
    if (m > 0) {
      const Grid grid(p, n, radius);
      visit_nearest(grid, p, idx, m, radius * radius, k, thread_count(workers, m, kParallelQueries), [&](Index i, const Neighbours& found) {
        const Index a = idx[i];
        std::uint32_t c = 0;
        for (const auto& f : found) {
          if (f.second != a && keep_edge(p, nv, rel, a, f.second, cos_angle, plane_tolerance)) {
            kept[static_cast<std::size_t>(i) * k + c++] = static_cast<std::int32_t>(f.second);
          }
        }
        counts[i] = c;
      });
    }
  }
  return collect_edges(idx, m, k, kept, counts);
}

// Normals of points[normal_index] and edges from points[edge_index] from one
// neighbour search: the k nearest within the larger radius, ordered by
// (distance, index), start with the k nearest within the smaller one, so each
// result equals surface_normals / surface_edges run separately. normals_in /
// reliable_in give every other point's normal (an incremental update keeps
// them); returns (normals, reliable, rows, cols) for all points.
py::tuple surface_graph(Points points, Indices normal_index, Indices edge_index, double normal_radius,
                        double neighbor_radius, int max_neighbors, double cos_angle, double plane_tolerance,
                        Points normals_in, Flags reliable_in, int workers, bool reuse_grid=false, bool profile=false) {
  using Clock=std::chrono::steady_clock;
  const auto started=Clock::now();
  const auto ms=[](auto duration){return std::chrono::duration<double,std::milli>(duration).count();};
  double group_ms=0,grid_ms=0,neighbor_ms=0,normals_ms=0,edges_ms=0;
  const Index n = rows_of(points, "points");
  if (rows_of(normals_in, "normals") != n || reliable_in.ndim() != 1 || reliable_in.shape(0) != n) {
    throw std::invalid_argument("normals and reliable must have one row per point");
  }
  if (n > std::numeric_limits<std::int32_t>::max()) throw std::invalid_argument("too many points for int32 edges");
  check_indices(normal_index, n);
  check_indices(edge_index, n);
  if (max_neighbors < 1) throw std::invalid_argument("max_neighbors must be positive");
  check_radius(normal_radius);
  check_radius(neighbor_radius);
  const double radius = std::max(normal_radius, neighbor_radius);
  const double* p = points.data();
  check_coordinates(p, n, radius, "points");
  const Index mn = normal_index.shape(0), me = edge_index.shape(0);
  const Index* nidx = normal_index.data();
  const Index* eidx = edge_index.data();
  py::array_t<double> normals({n, static_cast<Index>(3)});
  py::array_t<bool> reliable(n);
  double* out_n = normals.mutable_data();
  bool* out_r = reliable.mutable_data();
  std::copy(normals_in.data(), normals_in.data() + 3 * n, out_n);
  std::copy(reliable_in.data(), reliable_in.data() + n, out_r);
  const std::size_t k = static_cast<std::size_t>(std::min<Index>(n, max_neighbors));
  std::vector<std::int32_t> kept(static_cast<std::size_t>(me) * k);
  std::vector<std::uint32_t> edge_counts(static_cast<std::size_t>(me), 0);
  {
    py::gil_scoped_release release;
    const auto grouping_start=Clock::now();
    bool identity=reuse_grid && mn==n && me==n;
    if (identity) for (Index i=0;i<n;++i) {
      if (nidx[i]!=i || eidx[i]!=i) {identity=false;break;}
    }
    // One nearest list per distinct query. The full snapshot uses original
    // point indices directly; partial/incremental calls preserve query order.
    std::vector<Index> slot,queries;
    if (!identity) {
      slot.assign(static_cast<std::size_t>(n),-1);
      const auto add_queries=[&](const Index* list,Index count) {
        for (Index i=0;i<count;++i) if (slot[list[i]]<0) {
          slot[list[i]]=static_cast<Index>(queries.size());queries.push_back(list[i]);
        }
      };
      add_queries(nidx,mn);add_queries(eidx,me);
    }
    const Index q=identity?n:static_cast<Index>(queries.size());
    const auto query_slot=[&](Index a){return identity?a:slot[a];};
    std::vector<std::int32_t> lists(static_cast<std::size_t>(q)*k);
    std::vector<std::uint32_t> list_counts(static_cast<std::size_t>(q),0);
    std::vector<std::uint32_t> normal_counts,edge_prefix;
    if (reuse_grid) {normal_counts.resize(q);edge_prefix.resize(q);}
    const int threads=thread_count(workers,q,kParallelQueries);
    group_ms=ms(Clock::now()-grouping_start);
    if (q>0) {
      const auto grid_start=Clock::now();
      const Grid grid(p,n,radius,identity);
      const auto nearest_start=Clock::now();grid_ms=ms(nearest_start-grid_start);
      const double normal_r2=normal_radius*normal_radius,edge_r2=neighbor_radius*neighbor_radius;
      const auto save=[&](Index i,const Neighbours& found) {
        std::uint32_t nc=0,ec=0;
        for (std::size_t j=0;j<found.size();++j) {
          lists[static_cast<std::size_t>(i)*k+j]=static_cast<std::int32_t>(found[j].second);
          if (reuse_grid) {nc+=found[j].first<normal_r2;ec+=found[j].first<edge_r2;}
        }
        list_counts[i]=static_cast<std::uint32_t>(found.size());
        if (reuse_grid) {normal_counts[i]=nc;edge_prefix[i]=ec;}
      };
      if (identity) visit_all_nearest(grid,radius*radius,k,threads,save);
      else visit_nearest(grid,p,queries.data(),q,radius*radius,k,threads,save);
      neighbor_ms=ms(Clock::now()-nearest_start);
    }
    // Fast backend saves both strict-radius prefix lengths during the search;
    // reference uses the identical distance arithmetic after the search.
    const auto within=[&](Index a,double r,bool normal) {
      const auto i=query_slot(a);
      const std::int32_t* list=lists.data()+static_cast<std::size_t>(i)*k;
      std::size_t c=0;
      if (reuse_grid) c=normal?normal_counts[i]:edge_prefix[i];
      else {
        const double r2=r*r;
        while (c<list_counts[i] && squared_distance(p+3*static_cast<Index>(list[c]),p+3*a)<r2) ++c;
      }
      return std::make_pair(list,c);
    };
    const auto normal_start=Clock::now();
#pragma omp parallel for num_threads(threads) schedule(dynamic, 256)
    for (Index i = 0; i < mn; ++i) {
      const Index a = nidx[i];
      const auto [list, count] = within(a, normal_radius,true);
      normal_from(p, count, [&](std::size_t j) { return static_cast<Index>(list[j]); }, out_n + 3 * a, out_r + a);
    }
    const auto edge_start=Clock::now();normals_ms=ms(edge_start-normal_start);
#pragma omp parallel for num_threads(threads) schedule(dynamic, 256)
    for (Index i = 0; i < me; ++i) {
      const Index a = eidx[i];
      const auto [list, count] = within(a, neighbor_radius,false);
      std::uint32_t c = 0;
      for (std::size_t j = 0; j < count; ++j) {
        const Index b = list[j];
        if (b != a && keep_edge(p, out_n, out_r, a, b, cos_angle, plane_tolerance)) {
          kept[static_cast<std::size_t>(i) * k + c++] = static_cast<std::int32_t>(b);
        }
      }
      edge_counts[i] = c;
    }
    edges_ms=ms(Clock::now()-edge_start);
  }
  const auto collect_start=Clock::now();
  py::tuple edges = collect_edges(eidx, me, k, kept, edge_counts);
  if (profile) {
    py::dict dates;
    dates["grouping_ms"]=group_ms;dates["grid_ms"]=grid_ms;dates["neighbors_ms"]=neighbor_ms;
    dates["normals_ms"]=normals_ms;dates["edges_ms"]=edges_ms;dates["collect_ms"]=ms(Clock::now()-collect_start);
    dates["wall_ms"]=ms(Clock::now()-started);
    return py::make_tuple(normals,reliable,edges[0],edges[1],dates);
  }
  return py::make_tuple(normals, reliable, edges[0], edges[1]);
}

// Edges renumbered through old_to_new, dropping those with a removed endpoint
// or a dirty (renumbered) row, in order, followed by fresh_rows / fresh_cols:
// the incremental update's edge list, written once into its final arrays.
py::tuple remap_edges(Labels rows, Labels cols, Labels old_to_new, Flags dirty, Labels fresh_rows, Labels fresh_cols,
                      int workers) {
  if (rows.ndim() != 1 || cols.ndim() != 1 || rows.shape(0) != cols.shape(0) || old_to_new.ndim() != 1 ||
      dirty.ndim() != 1 || fresh_rows.ndim() != 1 || fresh_cols.ndim() != 1 ||
      fresh_rows.shape(0) != fresh_cols.shape(0)) {
    throw std::invalid_argument("edge arrays must be one-dimensional, rows and cols equally long");
  }
  const Index e = rows.shape(0), old_n = old_to_new.shape(0), new_n = dirty.shape(0), fresh = fresh_rows.shape(0);
  const std::int32_t* r = rows.data();
  const std::int32_t* c = cols.data();
  const std::int32_t* map = old_to_new.data();
  const bool* drop = dirty.data();
  for (Index i = 0; i < old_n; ++i) {
    if (map[i] < -1 || map[i] >= new_n) throw std::out_of_range("old_to_new entry out of range");
  }
  const int threads = thread_count(workers, e, kParallelEdges);
  const Index chunk = 1 << 16;
  const Index chunks = (e + chunk - 1) / chunk;
  std::vector<Index> kept(static_cast<std::size_t>(chunks) + 1, 0);
  bool invalid = false;
  {
    py::gil_scoped_release release;
#pragma omp parallel for num_threads(threads) schedule(static) reduction(|| : invalid)
    for (Index b = 0; b < chunks; ++b) {
      Index count = 0;
      for (Index i = b * chunk; i < std::min(e, (b + 1) * chunk); ++i) {
        if (r[i] < 0 || r[i] >= old_n || c[i] < 0 || c[i] >= old_n) {
          invalid = true;
          continue;
        }
        const std::int32_t a = map[r[i]], d = map[c[i]];
        count += a >= 0 && d >= 0 && !drop[a];
      }
      kept[b + 1] = count;
    }
  }
  if (invalid) throw std::out_of_range("edge endpoint out of range");
  for (Index b = 0; b < chunks; ++b) kept[b + 1] += kept[b];
  const Index total = kept[chunks] + fresh;
  py::array_t<std::int32_t> new_rows(total), new_cols(total);
  std::int32_t* out_r = new_rows.mutable_data();
  std::int32_t* out_c = new_cols.mutable_data();
  {
    py::gil_scoped_release release;
#pragma omp parallel for num_threads(threads) schedule(static)
    for (Index b = 0; b < chunks; ++b) {
      Index o = kept[b];
      for (Index i = b * chunk; i < std::min(e, (b + 1) * chunk); ++i) {
        const std::int32_t a = map[r[i]], d = map[c[i]];
        if (a >= 0 && d >= 0 && !drop[a]) {
          out_r[o] = a;
          out_c[o] = d;
          ++o;
        }
      }
    }
    std::copy(fresh_rows.data(), fresh_rows.data() + fresh, out_r + kept[chunks]);
    std::copy(fresh_cols.data(), fresh_cols.data() + fresh, out_c + kept[chunks]);
  }
  return py::make_tuple(new_rows, new_cols);
}

Index find_root(std::vector<Index>& parent, Index x) {
  while (parent[x] != x) {
    parent[x] = parent[parent[x]];
    x = parent[x];
  }
  return x;
}

py::array_t<std::int32_t> connected_components(Index n, Labels rows, Labels cols) {
  if (n < 0 || n > std::numeric_limits<std::int32_t>::max()) throw std::invalid_argument("invalid node count");
  if (rows.ndim() != 1 || cols.ndim() != 1 || rows.shape(0) != cols.shape(0)) {
    throw std::invalid_argument("rows and cols must be one-dimensional and equally long");
  }
  const Index e = rows.shape(0);
  const std::int32_t* r = rows.data();
  const std::int32_t* c = cols.data();
  for (Index i = 0; i < e; ++i) {
    if (r[i] < 0 || r[i] >= n || c[i] < 0 || c[i] >= n) throw std::out_of_range("edge endpoint out of range");
  }
  py::array_t<std::int32_t> labels(n);
  std::int32_t* out = labels.mutable_data();
  {
    py::gil_scoped_release release;
    std::vector<Index> parent(static_cast<std::size_t>(n));
    for (Index i = 0; i < n; ++i) parent[i] = i;
    for (Index i = 0; i < e; ++i) {
      Index a = find_root(parent, r[i]), b = find_root(parent, c[i]);
      if (a != b) parent[std::max(a, b)] = std::min(a, b);  // the root is the smallest node
    }
    // Components numbered in order of their smallest node, as scipy.sparse.csgraph does.
    std::vector<std::int32_t> label_of_root(static_cast<std::size_t>(n), -1);
    std::int32_t next = 0;
    for (Index i = 0; i < n; ++i) {
      const Index root = find_root(parent, i);
      if (label_of_root[root] < 0) label_of_root[root] = next++;
      out[i] = label_of_root[root];
    }
  }
  return labels;
}

py::array_t<bool> within(Points points, Points seeds, double radius, int workers) {
  const Index n = rows_of(points, "points");
  const Index s = rows_of(seeds, "seeds");
  py::array_t<bool> result(n);
  bool* out = result.mutable_data();
  const double* p = points.data();
  const double r2 = radius * radius;
  if (!(radius > 0) || !std::isfinite(radius)) throw std::invalid_argument("radius must be finite and positive");
  check_coordinates(p, n, radius, "points");
  check_coordinates(seeds.data(), s, radius, "seeds");
  {
    py::gil_scoped_release release;
    if (s == 0) {
      std::fill(out, out + n, false);
    } else {
      const Grid grid(seeds.data(), s, radius);
      const int threads = thread_count(workers, n, kParallelQueries);
#pragma omp parallel num_threads(threads)
      {
        std::vector<std::pair<std::size_t, std::size_t>> ranges;
        Cell last{0, 0, 0};
        bool has_last = false;
#pragma omp for schedule(dynamic, 1024)
        for (Index i = 0; i < n; ++i) {
          const double* q = p + 3 * i;
          const Cell cell = grid.cell_of(q);
          if (!has_last || !(cell == last)) {
            grid.neighbourhood(cell, ranges);
            last = cell;
            has_last = true;
          }
          bool hit = false;
          for (const auto& range : ranges) {
            for (std::size_t slot = range.first; slot < range.second && !hit; ++slot) {
              hit = squared_distance(grid.coords(slot), q) < r2;
            }
            if (hit) break;
          }
          out[i] = hit;
        }
      }
    }
  }
  return result;
}

// semantic_mapping.geometry_utils.fit_ground_plane: every step but the least
// squares is reproduced operation for operation; the least-squares plane (NumPy:
// LAPACK lstsq) and the collinearity test (NumPy: eigvalsh of np.cov) agree to
// rounding. Returns (plane or None, fitted), or None for coordinates too large
// for integer cells (the caller then uses NumPy).
py::object fit_ground_plane(Points points_in, double tolerance_m, double max_slope, double cell_m, int iterations) {
  const Index n_in = rows_of(points_in, "points");
  const double* raw = points_in.data();
  // Ground fitting runs for each object in each camera. Keep the math
  // outside the interpreter lock just like the other native kernels.
  struct Fit { int state; std::array<double, 3> plane; };
  const auto fit = [&]() -> Fit {
    py::gil_scoped_release release;
    std::vector<std::array<double, 3>> points;
    points.reserve(static_cast<std::size_t>(n_in));
    for (Index i = 0; i < n_in; ++i) {
      const double* p = raw + 3 * i;
      if (std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2])) points.push_back({p[0], p[1], p[2]});
    }
    const std::size_t n = points.size();
    if (n == 0) return {1, {}};
    std::vector<std::int64_t> cx(n), cy(n);
    for (std::size_t i = 0; i < n; ++i) {
      const double fx = std::floor(points[i][0] / cell_m), fy = std::floor(points[i][1] / cell_m);
      if (!(std::fabs(fx) < 1e18) || !(std::fabs(fy) < 1e18)) return {0, {}};
      cx[i] = static_cast<std::int64_t>(fx);
      cy[i] = static_cast<std::int64_t>(fy);
    }
    const std::int64_t min_x = *std::min_element(cx.begin(), cx.end()), min_y = *std::min_element(cy.begin(), cy.end());
    std::int64_t max_y = 0;
    for (std::size_t i = 0; i < n; ++i) max_y = std::max(max_y, cy[i] - min_y);
    // The same integer cell key NumPy computes (wrapping like int64 arrays do).
    std::vector<std::int64_t> cell(n);
    for (std::size_t i = 0; i < n; ++i) {
      cell[i] = static_cast<std::int64_t>(static_cast<std::uint64_t>(cx[i] - min_x) * static_cast<std::uint64_t>(max_y + 1) +
                                          static_cast<std::uint64_t>(cy[i] - min_y));
    }
    // The first row of np.lexsort((z, cell)) per cell: its lowest return, the
    // earliest point on ties. Seeds are in ascending cell order, as NumPy's are.
    const auto lower = [&](std::size_t a, std::size_t b) {
      return points[a][2] < points[b][2] || (points[a][2] == points[b][2] && a < b);
    };
    std::vector<std::pair<std::int64_t, std::size_t>> lowest;
    std::int64_t max_x = 0;
    for (std::size_t i = 0; i < n; ++i) max_x = std::max(max_x, cx[i] - min_x);
    const double cells_spanned = (static_cast<double>(max_x) + 1) * (static_cast<double>(max_y) + 1);
    if (cells_spanned <= std::max<double>(4.0 * static_cast<double>(n), 4096.0)) {
      // Compact footprint (the usual case): one slot per cell, no sort of all points.
      std::vector<std::int64_t> best(static_cast<std::size_t>(cells_spanned), -1);
      for (std::size_t i = 0; i < n; ++i) {
        std::int64_t& slot = best[static_cast<std::size_t>(cell[i])];
        if (slot < 0 || lower(i, static_cast<std::size_t>(slot))) slot = static_cast<std::int64_t>(i);
      }
      for (std::size_t c = 0; c < best.size(); ++c) {
        if (best[c] >= 0) lowest.emplace_back(static_cast<std::int64_t>(c), static_cast<std::size_t>(best[c]));
      }
    } else {
      std::unordered_map<std::int64_t, std::size_t> best;
      for (std::size_t i = 0; i < n; ++i) {
        auto it = best.emplace(cell[i], i).first;
        if (lower(i, it->second)) it->second = i;
      }
      lowest.assign(best.begin(), best.end());
      std::sort(lowest.begin(), lowest.end());
    }
    std::vector<std::array<double, 3>> seeds;
    seeds.reserve(lowest.size());
    for (const auto& entry : lowest) seeds.push_back(points[entry.second]);
    const std::size_t s = seeds.size();
    std::vector<std::size_t> by_height(s);
    for (std::size_t i = 0; i < s; ++i) by_height[i] = i;
    std::stable_sort(by_height.begin(), by_height.end(), [&](std::size_t a, std::size_t b) { return seeds[a][2] < seeds[b][2]; });
    const std::array<double, 3> anchor = seeds[by_height[static_cast<std::size_t>(0.1 * static_cast<double>(s - 1))]];
    const std::array<double, 3> level{0.0, 0.0, anchor[2]};
    std::vector<char> inliers(s);
    for (std::size_t i = 0; i < s; ++i) {
      const double dx = seeds[i][0] - anchor[0], dy = seeds[i][1] - anchor[1];
      const double reach = tolerance_m + max_slope * std::sqrt(dx * dx + dy * dy);
      inliers[i] = std::fabs(seeds[i][2] - anchor[2]) <= reach;
    }
    const double min_spread = (cell_m / 2) * (cell_m / 2);
    double plane[3] = {0.0, 0.0, anchor[2]};
    for (int iteration = 0; iteration < iterations; ++iteration) {
      std::size_t m = 0;
      double mx = 0, my = 0, mz = 0;
      for (std::size_t i = 0; i < s; ++i) {
        if (!inliers[i]) continue;
        ++m;
        mx += seeds[i][0];
        my += seeds[i][1];
        mz += seeds[i][2];
      }
      if (m < 3) return {2, level};
      mx /= static_cast<double>(m);
      my /= static_cast<double>(m);
      mz /= static_cast<double>(m);
      double sxx = 0, sxy = 0, syy = 0, sxz = 0, syz = 0;
      for (std::size_t i = 0; i < s; ++i) {
        if (!inliers[i]) continue;
        const double dx = seeds[i][0] - mx, dy = seeds[i][1] - my, dz = seeds[i][2] - mz;
        sxx += dx * dx;
        sxy += dx * dy;
        syy += dy * dy;
        sxz += dx * dz;
        syz += dy * dz;
      }
      // Smaller eigenvalue of the sample covariance (np.cov, N - 1): too thin a spread is no plane.
      const double scale = 1.0 / static_cast<double>(m - 1);
      const double cxx = sxx * scale, cyy = syy * scale, cxy = sxy * scale;
      const double half_gap = (cxx - cyy) / 2;
      const double smallest = (cxx + cyy) / 2 - std::sqrt(half_gap * half_gap + cxy * cxy);
      if (smallest < min_spread) return {2, level};
      const double det = sxx * syy - sxy * sxy;
      plane[0] = (syy * sxz - sxy * syz) / det;
      plane[1] = (sxx * syz - sxy * sxz) / det;
      plane[2] = mz - plane[0] * mx - plane[1] * my;
      if (std::hypot(plane[0], plane[1]) > max_slope) return {2, level};
      for (std::size_t i = 0; i < s; ++i) {
        const double fitted = seeds[i][0] * plane[0] + seeds[i][1] * plane[1];
        inliers[i] = std::fabs(seeds[i][2] - fitted - plane[2]) <= tolerance_m;
      }
    }
    return {3, {plane[0], plane[1], plane[2]}};
  }();
  if (fit.state == 0) return py::none();
  if (fit.state == 1) return py::make_tuple(py::none(), false);
  py::array_t<double> result(3);
  std::copy(fit.plane.begin(), fit.plane.end(), result.mutable_data());
  return py::make_tuple(result, fit.state == 3);
}

// np.minimum semantics: NaN in either operand gives NaN.
inline double nan_min(double a, double b) {
  if (std::isnan(a) || std::isnan(b)) return std::numeric_limits<double>::quiet_NaN();
  return b < a ? b : a;
}

void check_pixels(const Index* u, const Index* v, Index n, Index width, Index height) {
  for (Index i = 0; i < n; ++i) {
    if (u[i] < 0 || u[i] >= width || v[i] < 0 || v[i] >= height) throw std::out_of_range("pixel outside the image");
  }
}

// One bit per pixel: which pixels hold a point. Lets a per-pixel buffer stay
// uninitialized (and its memory untouched) except where points land, which at
// 5 MP and a LiDAR's tens of thousands of points is most of the cost otherwise.
class Occupancy {
 public:
  explicit Occupancy(std::size_t pixels) : bits_((pixels + 63) / 64, 0) {}
  bool test(std::size_t p) const { return (bits_[p >> 6] >> (p & 63)) & 1u; }
  // Marks p; returns whether it was already marked.
  bool mark(std::size_t p) {
    const std::uint64_t bit = std::uint64_t{1} << (p & 63);
    const bool was = bits_[p >> 6] & bit;
    bits_[p >> 6] |= bit;
    return was;
  }

 private:
  std::vector<std::uint64_t> bits_;
};

// np.minimum.at(values, v * width + u, z) on a +inf buffer, stored sparsely:
// ``values[p]`` is meaningful only where ``occupied`` is marked (+inf elsewhere).
void scatter_nearest(double* values, Occupancy& occupied, const Index* u, const Index* v, const double* z, Index n,
                     Index width) {
  for (Index i = 0; i < n; ++i) {
    const std::size_t p = static_cast<std::size_t>(v[i] * width + u[i]);
    values[p] = occupied.mark(p) ? nan_min(values[p], z[i]) : nan_min(std::numeric_limits<double>::infinity(), z[i]);
  }
}

void splat_into(double* out, const Index* u, const Index* v, const double* z, Index count, double focal, Index width,
                Index height, double radius_m, Index max_px) {
  std::fill(out, out + width * height, std::numeric_limits<double>::infinity());
  if (!(radius_m > 0) || count == 0) return;
  const double scale = focal * radius_m;
  for (Index i = 0; i < count; ++i) {
    // Footprint radius exactly as NumPy computes it; a NaN radius never writes.
    const double r = std::min(std::floor(scale / z[i] + 0.5), static_cast<double>(max_px));
    if (std::isnan(r) || r < 0) continue;
    const Index radius = static_cast<Index>(r);
    const Index x0 = std::max<Index>(u[i] - radius, 0), x1 = std::min<Index>(u[i] + radius, width - 1);
    const Index y0 = std::max<Index>(v[i] - radius, 0), y1 = std::min<Index>(v[i] + radius, height - 1);
    const double depth = z[i];
    for (Index y = y0; y <= y1; ++y) {
      double* row = out + y * width;
      for (Index x = x0; x <= x1; ++x) row[x] = std::min(row[x], depth);
    }
  }
}

// semantic_mapping.geometry_utils.occlusion_visible, step for step.
py::array_t<bool> occlusion_visible(Indices us, Indices vs, Points z_in, double focal, Index width, Index height,
                                    double radius_m, Index max_px, double gap_m, Index grid_px, bool keep_dense_surfaces) {
  if (us.ndim() != 1 || vs.ndim() != 1 || us.shape(0) != vs.shape(0) || z_in.size() != us.shape(0)) {
    throw std::invalid_argument("us, vs and z must be one-dimensional and equally long");
  }
  const Index n = us.shape(0);
  py::array_t<bool> visible(n);
  bool* out = visible.mutable_data();
  if (!(radius_m > 0) || n == 0) {
    std::fill(out, out + n, true);
    return visible;
  }
  const Index* u = us.data();
  const Index* v = vs.data();
  const double* z = z_in.data();
  check_pixels(u, v, n, width, height);
  {
    py::gil_scoped_release release;
    std::vector<char> dense(static_cast<std::size_t>(n), 0);
    if (keep_dense_surfaces) {
      const std::size_t pixels = static_cast<std::size_t>(width * height);
      std::unique_ptr<double[]> nearest(new double[pixels]);  // uninitialized: only occupied pixels are read
      Occupancy occupied(pixels);
      scatter_nearest(nearest.get(), occupied, u, v, z, n, width);
      const auto found = [&](Index i, Index du, Index dv) {
        const Index uu = u[i] + du, vv = v[i] + dv;
        if (uu < 0 || uu >= width || vv < 0 || vv >= height) return false;
        const std::size_t p = static_cast<std::size_t>(vv * width + uu);
        return occupied.test(p) && std::fabs(nearest[p] - z[i]) <= gap_m;  // |inf - z| <= gap never holds
      };
      for (Index i = 0; i < n; ++i) {
        dense[i] = (found(i, -1, 0) || found(i, 1, 0)) && (found(i, 0, -1) || found(i, 0, 1));
      }
    }
    const Index grid = max_px > 0 ? std::max<Index>(grid_px, 1) : 1;
    Index w = width, h = height, cap = max_px;
    double f = focal;
    std::vector<Index> gu, gv;
    const Index *su = u, *sv = v;
    if (grid > 1) {
      gu.resize(static_cast<std::size_t>(n));
      gv.resize(static_cast<std::size_t>(n));
      for (Index i = 0; i < n; ++i) {
        gu[i] = u[i] / grid;  // non-negative: floor division
        gv[i] = v[i] / grid;
      }
      su = gu.data();
      sv = gv.data();
      w = width / grid + (width % grid != 0);
      h = height / grid + (height % grid != 0);
      f = focal / static_cast<double>(grid);
      cap = max_px / grid + (max_px % grid != 0);
    }
    std::vector<double> buffer(static_cast<std::size_t>(w * h));
    splat_into(buffer.data(), su, sv, z, n, f, w, h, radius_m, cap);
    for (Index i = 0; i < n; ++i) {
      out[i] = dense[i] || z[i] <= buffer[static_cast<std::size_t>(sv[i] * w + su[i])] + gap_m;
    }
  }
  return visible;
}

// The z-buffer image of rasterize_depth: nearest depth per pixel, 0 where no point (or not finite).
py::array_t<double> depth_image(Indices us, Indices vs, Points z_in, Index width, Index height) {
  if (us.ndim() != 1 || vs.ndim() != 1 || us.shape(0) != vs.shape(0) || z_in.size() != us.shape(0)) {
    throw std::invalid_argument("us, vs and z must be one-dimensional and equally long");
  }
  const Index n = us.shape(0);
  const Index* u = us.data();
  const Index* v = vs.data();
  check_pixels(u, v, n, width, height);
  // numpy.zeros: the OS provides zero pages lazily, so pixels without a point cost nothing.
  py::array_t<double> image = py::module_::import("numpy").attr("zeros")(py::make_tuple(height, width));
  double* out = image.mutable_data();
  {
    py::gil_scoped_release release;
    Occupancy occupied(static_cast<std::size_t>(width * height));
    scatter_nearest(out, occupied, u, v, z_in.data(), n, width);
    for (Index i = 0; i < n; ++i) {
      double& value = out[static_cast<std::size_t>(v[i] * width + u[i])];
      if (!std::isfinite(value)) value = 0.0;
    }
  }
  return image;
}

// semantic_mapping.geometry_utils.fill_sparse_depth: readings (finite, > 0) are kept;
// every other pixel takes the minimum reading within radius_px (a square window,
// clipped at the border like mode "nearest"), or 0 when there is none. Bands of
// rows run in parallel, each keeping the horizontal minima of its rows (plus a
// radius of rows on each side) in a small buffer rather than a full-size image.
py::array_t<double> fill_sparse_depth(Points depth_in, Index radius_px, int workers) {
  if (depth_in.ndim() != 2) throw std::invalid_argument("depth must be two-dimensional");
  if (radius_px < 0) throw std::invalid_argument("radius_px must be non-negative");
  const Index h = depth_in.shape(0), w = depth_in.shape(1);
  const double* depth = depth_in.data();
  py::array_t<double> filled({h, w});
  double* out = filled.mutable_data();
  {
    py::gil_scoped_release release;
    const double inf = std::numeric_limits<double>::infinity();
    const Index band = 64;
    const Index bands = (h + band - 1) / band;
    const int threads = thread_count(workers, h * w, kParallelPixels);
#pragma omp parallel num_threads(threads)
    {
      std::vector<double> minima, candidates(static_cast<std::size_t>(w));
#pragma omp for schedule(dynamic, 1)
      for (Index b = 0; b < bands; ++b) {
        const Index y_begin = b * band, y_end = std::min(y_begin + band, h);
        const Index r0 = std::max<Index>(y_begin - radius_px, 0), r1 = std::min<Index>(y_end - 1 + radius_px, h - 1);
        minima.resize(static_cast<std::size_t>((r1 - r0 + 1) * w));
        // Horizontal minimum of the candidates (a reading, else +inf): the
        // running minimum of the row shifted by 1..radius each way, in
        // branch-free loops the compiler vectorizes.
        const Index reach = std::min<Index>(radius_px, w - 1);
        for (Index y = r0; y <= r1; ++y) {
          const double* src = depth + y * w;
          double* c = candidates.data();
          for (Index x = 0; x < w; ++x) c[x] = (std::isfinite(src[x]) && src[x] > 0) ? src[x] : inf;
          double* dst = minima.data() + (y - r0) * w;
          std::copy(c, c + w, dst);
          for (Index o = 1; o <= reach; ++o) {
            for (Index x = 0; x + o < w; ++x) dst[x] = std::min(dst[x], c[x + o]);
            for (Index x = o; x < w; ++x) dst[x] = std::min(dst[x], c[x - o]);
          }
        }
        // Vertical minimum over the rows within the radius, then keep readings as they are.
        for (Index y = y_begin; y < y_end; ++y) {
          const Index k0 = std::max<Index>(y - radius_px, 0), k1 = std::min<Index>(y + radius_px, h - 1);
          double* row = out + y * w;
          std::copy(minima.data() + (k0 - r0) * w, minima.data() + (k0 - r0 + 1) * w, row);
          for (Index k = k0 + 1; k <= k1; ++k) {
            const double* m = minima.data() + (k - r0) * w;
            for (Index x = 0; x < w; ++x) row[x] = std::min(row[x], m[x]);
          }
          const double* src = depth + y * w;
          for (Index x = 0; x < w; ++x) {
            const double d = src[x];
            row[x] = (std::isfinite(d) && d > 0) ? d : (std::isfinite(row[x]) ? row[x] : 0.0);
          }
        }
      }
    }
  }
  return filled;
}

py::array_t<double> splat_depth_buffer(Indices us, Indices vs, Points z_in, double focal, Index width, Index height,
                                       double radius_m, Index max_px) {
  if (us.ndim() != 1 || vs.ndim() != 1 || us.shape(0) != vs.shape(0)) {
    throw std::invalid_argument("us and vs must be one-dimensional and equally long");
  }
  if (width < 0 || height < 0) throw std::invalid_argument("image size must be non-negative");
  const Index count = us.shape(0);
  if (z_in.size() != count) throw std::invalid_argument("z must hold one depth per point");
  py::array_t<double> buffer(width * height);
  double* out = buffer.mutable_data();
  const Index* u = us.data();
  const Index* v = vs.data();
  const double* z = z_in.data();
  {
    py::gil_scoped_release release;
    splat_into(out, u, v, z, count, focal, width, height, radius_m, max_px);
  }
  return buffer;
}

py::tuple decode_mask_spans(const py::array& input, py::ssize_t size, py::ssize_t width) {
  if (!input.dtype().is(py::dtype::of<std::int64_t>()) || input.ndim() != 2 ||
      input.shape(1) != 2 || size < 0 || width < 0 || (width && size % width != 0)) {
    throw std::invalid_argument("expected int64 [start, length] pairs and valid mask layout");
  }
  Indices runs(input);
  py::array_t<bool> mask(size);
  const auto* data = runs.data();
  const auto count = static_cast<std::size_t>(runs.shape(0));
  auto* output = mask.mutable_data();
  supermap_kernels::MaskBounds bounds;
  {
    py::gil_scoped_release release;
    bounds = supermap_kernels::decode_mask_runs(data, count,
        static_cast<std::size_t>(size), static_cast<std::size_t>(width), output);
  }
  return py::make_tuple(mask, py::make_tuple(bounds.x_min, bounds.y_min, bounds.x_max, bounds.y_max));
}

// Transfer vector ownership to NumPy without copying the compact projection.
template<typename T>
py::array_t<T> vector_array(std::vector<T>&& values) {
  if (values.empty()) return py::array_t<T>(0);
  auto owned = std::make_unique<std::vector<T>>(std::move(values));
  auto* raw = owned.get();
  py::capsule owner(raw, [](void* p) { delete static_cast<std::vector<T>*>(p); });
  owned.release();
  return py::array_t<T>(static_cast<py::ssize_t>(raw->size()), raw->data(), owner);
}

py::array decode_object_cloud(py::buffer data,py::ssize_t width,py::ssize_t height,
    py::ssize_t point_step,py::ssize_t row_step,Indices offsets,Indices types,bool big_endian,bool homogeneous) {
  const auto info=data.request();
  if(info.ndim!=1||info.itemsize!=1||(info.size&&info.strides[0]!=1)||
     width<0||height<0||point_step<0||row_step<0||offsets.ndim()!=1||types.ndim()!=1||
     offsets.size()!=3||types.size()!=3)throw std::invalid_argument("invalid PointCloud2 byte layout");
  supermap_kernels::CloudLayout layout{static_cast<std::size_t>(width),static_cast<std::size_t>(height),
    static_cast<std::size_t>(point_step),static_cast<std::size_t>(row_step),big_endian,{}};
  for(int i=0;i<3;++i){
    if(offsets.data()[i]<0||types.data()[i]<1||types.data()[i]>8)
      throw std::invalid_argument("invalid PointCloud2 xyz field");
    layout.xyz[i]={static_cast<std::size_t>(offsets.data()[i]),static_cast<int>(types.data()[i])};
  }
  std::vector<double> xyz;
  {py::gil_scoped_release release;
   xyz=supermap_kernels::decode_object_cloud(static_cast<const std::uint8_t*>(info.ptr),info.size,layout,homogeneous);}
  const py::ssize_t stride=homogeneous?4:3,n=xyz.size()/stride;
  return vector_array(std::move(xyz)).reshape({n,stride});
}

py::array_t<double> raster_object_depth(supermap_kernels::ObjectDepthRasterizer& workspace,
    Points hx,Points hy,Points z,int width,int height,double focal,double radius_m,
    int max_px,double gap_m,int grid_px) {
  if(hx.ndim()!=1||hy.ndim()!=1||z.ndim()!=1||hx.size()!=z.size()||hy.size()!=z.size()||
     width<=0||height<=0||static_cast<std::int64_t>(width)*height>std::numeric_limits<std::int32_t>::max())
    throw std::invalid_argument("invalid object depth projection shape");
  supermap_kernels::ObjectDepthOptions options{width,height,grid_px,max_px,focal,radius_m,gap_m};
  double placeholder=0.;
  supermap_kernels::validate_object_depth(hx.data(),hy.data(),z.data(),z.size(),options,&placeholder);
  auto out=py::array_t<double>(py::module_::import("numpy").attr("zeros")(py::make_tuple(height,width)));
  auto* output=out.mutable_data();
  {py::gil_scoped_release release;
   workspace.rasterize(hx.data(),hy.data(),z.data(),z.size(),options,output);}
  return out;
}

py::dict object_depth_timing(const supermap_kernels::ObjectDepthRasterizer& workspace){
  supermap_kernels::ObjectDepthTiming t;
  {py::gil_scoped_release release;t=workspace.last_timing();}
  py::dict result;
  result["wall_ms"]=t.wall_ms;
  result["project_ms"]=t.project_ms;
  result["nearest_ms"]=t.nearest_ms;
  result["footprint_ms"]=t.footprint_ms;
  result["filter_ms"]=t.filter_ms;
  result["upload_ms"]=t.upload_ms;
  result["kernel_ms"]=t.kernel_ms;
  result["download_ms"]=t.download_ms;
  result["scatter_ms"]=t.scatter_ms;
  result["projected"]=t.projected;
  result["surviving"]=t.surviving;
  result["upload_bytes"]=t.upload_bytes;
  result["download_bytes"]=t.download_bytes;
  result["scratch_bytes"]=t.scratch_bytes;
  result["device_capacity_bytes"]=t.device_capacity_bytes;
  result["pinned_capacity_bytes"]=t.pinned_capacity_bytes;
  return result;
}

template<class T,class State>
py::array_t<T> persistent_view(const std::shared_ptr<State>& state,
                               const T* data,std::vector<py::ssize_t> shape,bool writable=false) {
  // Each NumPy view independently retains its immutable C++ snapshot, even
  // if the mapper advances to another graph or an external result outlives it.
  py::array_t<T> array;
  if (std::find(shape.begin(),shape.end(),0)!=shape.end()) array=py::array_t<T>(shape);
  else {
    auto owned=std::make_unique<std::shared_ptr<State>>(state);
    py::capsule base(owned.get(),[](void* p){delete static_cast<std::shared_ptr<State>*>(p);});
    owned.release();array=py::array_t<T>(shape,data,base);
  }
  if(!writable)array.attr("setflags")(false);
  return array;
}

using RecordState=supermap_kernels::ObjectRecordState;
using RecordPtr=supermap_kernels::ObjectRecordPtr;

template<class T>
py::array_t<T> record_buffer_view(const std::shared_ptr<supermap_kernels::ObjectRecordBuffer<T>>& buffer,
                                 std::vector<py::ssize_t> shape){
  if(!buffer->size())return py::array_t<T>(shape);
  auto retained=std::make_unique<std::shared_ptr<supermap_kernels::ObjectRecordBuffer<T>>>(buffer);
  py::capsule owner(retained.get(),[](void* p){
    delete static_cast<std::shared_ptr<supermap_kernels::ObjectRecordBuffer<T>>*>(p);
  });
  retained.release();
  return py::array_t<T>(shape,buffer->data(),owner);
}
template<class T>
py::object reuse_record_view(bool shared,py::handle previous,
    const std::shared_ptr<supermap_kernels::ObjectRecordBuffer<T>>& buffer,std::vector<py::ssize_t> shape){
  // Reuse only the exact typed, contiguous native allocation. Callers may
  // hold or replace public NumPy views, so do not trust tuple identity alone.
  if(shared&&py::isinstance<py::array>(previous)){
    const auto a=py::reinterpret_borrow<py::array>(previous);
    bool valid=a.dtype().is(py::dtype::of<T>())&&a.ndim()==static_cast<py::ssize_t>(shape.size())&&
        (a.flags()&py::array::c_style);
    for(py::ssize_t i=0;valid&&i<a.ndim();++i)valid=a.shape(i)==shape[i];
    if(valid&&(!buffer->size()||(a.data()==buffer->data()&&py::isinstance<py::capsule>(a.base()))))
      return a;
  }
  return record_buffer_view(buffer,std::move(shape));
}
py::tuple record_arrays(const RecordState& state,RecordPtr previous,py::tuple prior) {
  const auto n=static_cast<py::ssize_t>(state.size());
  if(previous&&prior.size()!=5)throw std::invalid_argument("previous object views must contain five arrays");
  const auto shared=previous?state.shares(*previous):std::array<bool,5>{};
  const auto old=[&](int i)->py::object{return previous?prior[i].cast<py::object>():py::none();};
  return py::make_tuple(reuse_record_view(shared[0],old(0),state.points(),{n,3}),
    reuse_record_view(shared[1],old(1),state.log_odds(),{n}),
    reuse_record_view(shared[2],old(2),state.membership(),{n}),
    reuse_record_view(shared[3],old(3),state.support(),{static_cast<py::ssize_t>(state.support()->size())}),
    reuse_record_view(shared[4],old(4),state.captures(),{static_cast<py::ssize_t>(state.captures()->size())}));
}

template<class T,class Array>
std::vector<T> record_copy(const Array& values){
  return values.size()?std::vector<T>(values.data(),values.data()+values.size()):std::vector<T>{};
}
RecordPtr adopt_object_records(Points points,Points odds,Points member,Points support,Indices captures){
  const auto n=rows_of(points,"object points");
  if(odds.ndim()!=1||member.ndim()!=1||support.ndim()!=1||captures.ndim()!=1||
     odds.size()!=n||member.size()!=n||(support.size()&&support.size()!=n)||(captures.size()&&captures.size()!=n))
    throw std::invalid_argument("invalid aligned object record arrays");
  py::gil_scoped_release release;
  supermap_kernels::ObjectPointRecords r;
  r.points=record_copy<double>(points);r.log_odds=record_copy<double>(odds);r.membership=record_copy<double>(member);
  r.support=record_copy<double>(support);r.captures=record_copy<std::int64_t>(captures);r.existing_count=n;
  return RecordState::adopt(std::move(r));
}

py::tuple record_evidence(const RecordState& state,Indices states,Indices pixels,py::object inside,
    double hit,double miss,double unknown,double log_min,double log_max,double inside_step,double outside_step,
    double clamp,double prune_odds,double prune_membership,bool preserve_body,bool track_support){
  const auto n=static_cast<Index>(state.size());
  if(states.ndim()!=1||states.size()!=n||pixels.ndim()!=2||pixels.shape(0)!=n||pixels.shape(1)!=2)
    throw std::invalid_argument("invalid object evidence arrays");
  Flags flags;
  const bool* mask=nullptr;
  if(!inside.is_none()){
    flags=py::cast<Flags>(inside);
    if(flags.ndim()!=1||flags.size()!=n)throw std::invalid_argument("invalid object membership mask");
    mask=flags.data();
  }
  supermap_kernels::ObjectEvidenceOptions opts{hit,miss,unknown,log_min,log_max,inside_step,outside_step,
    clamp,prune_odds,prune_membership,preserve_body,track_support};
  supermap_kernels::ObjectRecordChange r;
  {py::gil_scoped_release release;r=state.evidence(states.data(),pixels.data(),mask,opts);}
  return py::make_tuple(r.state,r.confirmed,r.seen_through,r.unread,r.contradicted,r.removed);
}
py::tuple record_reinforce(const RecordState& state,Flags hits,py::object seen,double miss,double maximum,double cull_at){
  const auto n=static_cast<Index>(state.size());
  if(hits.ndim()!=1||hits.size()!=n)throw std::invalid_argument("invalid object support hits");
  Flags flags;const bool* observed=nullptr;
  if(!seen.is_none()){
    flags=py::cast<Flags>(seen);
    if(flags.ndim()!=1||flags.size()!=n)throw std::invalid_argument("invalid object support visibility");
    observed=flags.data();
  }
  supermap_kernels::ObjectRecordChange r;
  {py::gil_scoped_release release;r=state.reinforce(hits.data(),observed,miss,maximum,cull_at);}
  return py::make_tuple(r.state,r.removed);
}

py::array_t<bool> object_flags(const std::vector<std::uint8_t>& values) {
  py::array_t<bool> result(values.size());
  auto* out=result.mutable_data();
  for(std::size_t i=0;i<values.size();++i)out[i]=values[i]!=0;
  return result;
}

py::tuple collect_object_depth(py::array_t<double,py::array::forcecast> depth,py::object mask_object,
                                std::int64_t origin_u,std::int64_t origin_v,double mad_factor,double min_tolerance) {
  if(depth.ndim()!=2||reinterpret_cast<std::uintptr_t>(depth.data())%alignof(double)||
      depth.strides(0)%static_cast<py::ssize_t>(sizeof(double))||
      depth.strides(1)%static_cast<py::ssize_t>(sizeof(double)))throw std::invalid_argument("expected aligned depth image");
  py::array_t<bool,py::array::forcecast> mask;
  const bool* m=nullptr;std::ptrdiff_t mr=0,mc=0;
  if(!mask_object.is_none()) {
    mask=py::array_t<bool,py::array::forcecast>::ensure(mask_object);
    if(!mask||mask.ndim()!=2||mask.shape(0)!=depth.shape(0)||mask.shape(1)!=depth.shape(1))
      throw std::invalid_argument("expected aligned object mask");
    m=mask.data();mr=mask.strides(0)/static_cast<py::ssize_t>(sizeof(bool));mc=mask.strides(1)/static_cast<py::ssize_t>(sizeof(bool));
  }
  const auto* d=depth.data();const auto h=depth.shape(0),w=depth.shape(1);
  const auto dr=depth.strides(0)/static_cast<py::ssize_t>(sizeof(double)),
             dc=depth.strides(1)/static_cast<py::ssize_t>(sizeof(double));
  supermap_kernels::ObjectDepthSamples out;
  {py::gil_scoped_release release;out=supermap_kernels::collect_object_depth(d,m,h,w,dr,dc,mr,mc,origin_u,origin_v,mad_factor,min_tolerance);}
  return py::make_tuple(vector_array(std::move(out.u)),vector_array(std::move(out.v)),vector_array(std::move(out.z)));
}
py::array lift_object_depth(Indices u,Indices v,Points z,double fx,double fy,double cx,double cy) {
  if(u.ndim()!=1||v.ndim()!=1||z.ndim()!=1||u.size()!=v.size()||u.size()!=z.size())
    throw std::invalid_argument("expected aligned depth samples");
  const auto* up=u.data();const auto* vp=v.data();const auto* zp=z.data();const auto n=u.size();
  std::vector<double> out;{py::gil_scoped_release release;out=supermap_kernels::lift_object_depth(up,vp,zp,n,fx,fy,cx,cy);}
  return vector_array(std::move(out)).reshape({n,static_cast<py::ssize_t>(3)});
}
py::array object_voxel_indices(Points points,double size) {
  const auto n=rows_of(points,"points");const auto* p=points.data();
  std::vector<std::int64_t> out;{py::gil_scoped_release release;out=supermap_kernels::object_voxel_indices(p,n,size);}
  return vector_array(std::move(out));
}
bool object_has_distinct_voxels(Points points,double size,py::ssize_t minimum) {
  if(minimum<0)throw std::invalid_argument("invalid minimum voxel support");
  const auto n=rows_of(points,"points");const auto* p=points.data();
  py::gil_scoped_release release;return supermap_kernels::object_has_distinct_voxels(p,n,size,minimum);
}
py::array object_dominant_component(Points points,double size) {
  const auto n=rows_of(points,"points");const auto* p=points.data();
  std::vector<std::uint8_t> out;{py::gil_scoped_release release;out=supermap_kernels::object_dominant_component(p,n,size);}
  return object_flags(out);
}
py::array object_bounds(Points points,double trim) {
  const auto n=rows_of(points,"points");const auto* p=points.data();
  std::array<double,6> out;{py::gil_scoped_release release;out=supermap_kernels::object_bounds(p,n,trim);}
  py::array_t<double> result(6);std::copy(out.begin(),out.end(),result.mutable_data());return result;
}
py::array object_radius_hits(Points reference,Points query,double radius) {
  const auto nr=rows_of(reference,"reference"),nq=rows_of(query,"query");
  const auto* r=reference.data();const auto* q=query.data();
  std::vector<std::uint8_t> out;{py::gil_scoped_release release;out=supermap_kernels::object_radius_hits(r,nr,q,nq,radius);}
  return object_flags(out);
}
py::tuple fuse_object_records(Points points,Points odds,Points member,Points support,Indices captures,
                             Points incoming,double size,std::int64_t capture_id,bool track_support) {
  const auto n=rows_of(points,"points"),m=rows_of(incoming,"incoming");
  if(odds.ndim()!=1||member.ndim()!=1||support.ndim()!=1||captures.ndim()!=1||odds.size()!=n||member.size()!=n||
     captures.size()!=n||(track_support&&support.size()!=n))throw std::invalid_argument("expected aligned object evidence");
  const auto* p=points.data();const auto* o=odds.data();const auto* l=member.data();const auto* s=support.data();
  const auto* c=captures.data();const auto* in=incoming.data();
  supermap_kernels::ObjectPointRecords out;
  {py::gil_scoped_release release;out=supermap_kernels::fuse_object_records(p,o,l,s,c,n,in,m,size,capture_id,track_support);}
  const auto rows=static_cast<py::ssize_t>(out.captures.size());
  return py::make_tuple(vector_array(std::move(out.points)).reshape({rows,static_cast<py::ssize_t>(3)}),
    vector_array(std::move(out.log_odds)),vector_array(std::move(out.membership)),vector_array(std::move(out.support)),
    vector_array(std::move(out.captures)),out.existing_count);
}
py::tuple classify_object_projection(Points pixels,Points projected,Points depth,double tau,int window) {
  if(pixels.ndim()!=2||pixels.shape(1)!=2||projected.ndim()!=1||projected.size()!=pixels.shape(0)||depth.ndim()!=2)
    throw std::invalid_argument("expected Nx2 projection, depth and image");
  const auto* p=pixels.data();const auto* z=projected.data();const auto* d=depth.data();
  const auto n=projected.size(),h=depth.shape(0),w=depth.shape(1);
  supermap_kernels::ObjectClassification out;
  {py::gil_scoped_release release;out=supermap_kernels::classify_object_projection(p,z,n,d,h,w,tau,window);}
  return py::make_tuple(vector_array(std::move(out.states)),vector_array(std::move(out.delta)),
      vector_array(std::move(out.pixels)).reshape({n,static_cast<py::ssize_t>(2)}));
}
py::array object_box_iou_matrix(Points a,Points b,int dimensions) {
  if((dimensions!=2&&dimensions!=3)||a.ndim()!=2||b.ndim()!=2||a.shape(1)!=2*dimensions||b.shape(1)!=2*dimensions)
    throw std::invalid_argument("invalid box array shape");
  const auto* ap=a.data();const auto* bp=b.data();const auto na=a.shape(0),nb=b.shape(0);
  std::vector<double> out;{py::gil_scoped_release release;out=supermap_kernels::object_box_iou_matrix(ap,na,bp,nb,dimensions);}
  return vector_array(std::move(out)).reshape({na,nb});
}
py::tuple object_3d_candidates(Points objects,Points detections,Flags compatible,double threshold,double margin) {
  if(objects.ndim()!=2||detections.ndim()!=2||objects.shape(1)!=6||detections.shape(1)!=6||
     compatible.ndim()!=2||compatible.shape(0)!=objects.shape(0)||compatible.shape(1)!=detections.shape(0))
    throw std::invalid_argument("invalid 3D candidate arrays");
  const auto* o=objects.data();const auto* d=detections.data();const auto* c=compatible.data();
  const auto no=objects.shape(0),nd=detections.shape(0);
  supermap_kernels::ObjectCandidates out;
  {py::gil_scoped_release release;out=supermap_kernels::object_3d_candidates(o,no,d,nd,c,threshold,margin);}
  return py::make_tuple(vector_array(std::move(out.iou)).reshape({no,nd}), object_flags(out.admissible).reshape({no,nd}));
}

py::tuple object_surface_normals(Points points,double radius,int max_neighbors,int min_neighbors,double min_planarity){
  const auto n=rows_of(points,"object points");
  supermap_kernels::ObjectNormalCloud out;
  {py::gil_scoped_release release;
   out=supermap_kernels::object_surface_normals(points.data(),n,radius,max_neighbors,min_neighbors,min_planarity);}
  return py::make_tuple(vector_array(std::move(out.normals)).reshape({n,static_cast<Index>(3)}),
    object_flags(out.reliable),vector_array(std::move(out.planarity)),vector_array(std::move(out.neighbors)));
}
py::dict fit_gravity_object_box(Points points,Points normals,
    py::array_t<std::uint8_t,py::array::c_style|py::array::forcecast> reliable,Points planarity,Points weights,
    double voxel_size,double trim_percentile,double patch_size,double patch_vote_cap,double min_horizontal,
    double angular_tolerance,double min_consensus,double min_inlier_fraction,std::size_t min_normals,
    std::size_t min_patches,double previous_yaw){
  const auto n=rows_of(points,"object points");
  if(rows_of(normals,"object normals")!=n||reliable.ndim()!=1||reliable.size()!=n||
     planarity.ndim()!=1||planarity.size()!=n||weights.ndim()!=1||weights.size()!=n)
    throw std::invalid_argument("object OBB inputs must align");
  const supermap_kernels::ObjectObbOptions options{voxel_size,trim_percentile,patch_size,patch_vote_cap,min_horizontal,
    angular_tolerance,min_consensus,min_inlier_fraction,min_normals,min_patches};
  supermap_kernels::ObjectObb result;
  {py::gil_scoped_release release;result=supermap_kernels::fit_gravity_object_box(points.data(),normals.data(),
     reliable.data(),planarity.data(),weights.data(),n,options,previous_yaw);}
  py::dict o;
  o["status"]=static_cast<int>(result.status);
  auto center=py::array_t<double>(3),dims=py::array_t<double>(3);
  std::copy(result.center.begin(),result.center.end(),center.mutable_data());
  std::copy(result.dimensions.begin(),result.dimensions.end(),dims.mutable_data());
  o["center"]=center;o["dimensions"]=dims;o["yaw"]=result.yaw;o["consensus"]=result.consensus;
  o["inlier_fraction"]=result.inlier_fraction;o["angular_rms"]=result.angular_rms;
  o["supported_points"]=result.supported_points;o["reliable_normals"]=result.reliable_normals;
  o["horizontal_normals"]=result.horizontal_normals;o["patches"]=result.patches;
  return o;
}

py::tuple object_3d_candidate_pairs(Points objects,Points detections,Indices offsets,Indices labels,
    Indices detection_labels,double threshold,double margin) {
  if(objects.ndim()!=2||detections.ndim()!=2||objects.shape(1)!=6||detections.shape(1)!=6||
     offsets.ndim()!=1||offsets.size()!=objects.shape(0)+1||labels.ndim()!=1||
     detection_labels.ndim()!=1||detection_labels.size()!=detections.shape(0))
    throw std::invalid_argument("invalid compact 3D candidate arrays");
  supermap_kernels::ObjectCandidatePairs r;
  {py::gil_scoped_release release;
   r=supermap_kernels::object_3d_candidate_pairs(objects.data(),objects.shape(0),detections.data(),
       detections.shape(0),offsets.data(),labels.data(),labels.size(),detection_labels.data(),threshold,margin);}
  return py::make_tuple(vector_array(std::move(r.rows)),vector_array(std::move(r.cols)),vector_array(std::move(r.iou)));
}

py::dict summarize_regions(Points points,Labels regions,Labels labels) {
  const auto n=rows_of(points,"points");
  if(regions.ndim()!=1||labels.ndim()!=1||regions.size()!=n||labels.size()!=n)
    throw std::invalid_argument("expected aligned region summary arrays");
  const auto* p=points.data();const auto* r=regions.data();const auto* l=labels.data();
  supermap_kernels::RegionSummary out;
  {py::gil_scoped_release release;out=supermap_kernels::summarize_regions(p,r,l,n);}
  const auto nr=static_cast<py::ssize_t>(out.ids.size()),npairs=static_cast<py::ssize_t>(out.label_counts.size());
  py::dict result;
  result["ids"]=vector_array(std::move(out.ids));result["counts"]=vector_array(std::move(out.counts));
  result["min"]=vector_array(std::move(out.low)).reshape({nr,static_cast<py::ssize_t>(3)});
  result["max"]=vector_array(std::move(out.high)).reshape({nr,static_cast<py::ssize_t>(3)});
  result["label_pairs"]=vector_array(std::move(out.label_pairs)).reshape({npairs,static_cast<py::ssize_t>(2)});
  result["label_counts"]=vector_array(std::move(out.label_counts));result["label_offsets"]=vector_array(std::move(out.label_offsets));
  return result;
}

py::dict graph_timing(const supermap_kernels::PersistentGraphTiming& t) {
  py::dict d;
  d["wall_ms"]=t.wall_ms;d["grid_ms"]=t.grid_ms;d["changes_ms"]=t.changes_ms;d["normal_halo_ms"]=t.normal_halo_ms;
  d["edge_halo_ms"]=t.edge_halo_ms;d["neighbors_ms"]=t.neighbors_ms;d["normals_ms"]=t.normals_ms;d["edges_ms"]=t.edges_ms;
  d["remap_ms"]=t.remap_ms;d["components_ms"]=t.components_ms;d["normal_dirty"]=t.normal_dirty;d["edge_dirty"]=t.edge_dirty;
  d["grid_retained"]=t.grid_retained;d["component_forest_retained"]=t.component_forest_retained;
  d["component_edges_visited"]=t.component_edges_visited;d["local_components"]=t.local_components;
  d["retained_bytes"]=t.retained_bytes;d["scratch_bytes_peak"]=t.scratch_bytes_peak;
  d["edge_runs_retained"]=t.edge_runs_retained;d["used_gpu"]=t.used_gpu;
  d["gpu_prepare_ms"]=t.gpu_prepare_ms;d["gpu_halo_ms"]=t.gpu_halo_ms;
  d["gpu_recalculate_ms"]=t.gpu_recalculate_ms;d["gpu_upload_ms"]=t.gpu_upload_ms;
  d["gpu_download_ms"]=t.gpu_download_ms;d["gpu_group_ms"]=t.gpu_group_ms;d["gpu_compact_ms"]=t.gpu_compact_ms;
  d["gpu_upload_bytes"]=t.gpu_upload_bytes;d["gpu_download_bytes"]=t.gpu_download_bytes;
  d["gpu_device_capacity_bytes"]=t.gpu_device_capacity_bytes;d["gpu_pinned_capacity_bytes"]=t.gpu_pinned_capacity_bytes;return d;
}

py::tuple update_persistent_surface(std::shared_ptr<supermap_kernels::PersistentSurfaceSnapshot> previous,
                                   Points points,Indices old_index,Indices new_index,double normal_radius,
                                   double neighbor_radius,int max_neighbors,double cosine,double tolerance,
                                   int min_region_voxels,int workers,double max_dirty_fraction,bool reuse_state,
                                   supermap_kernels::PersistentGraphAccelerator* accelerator,bool compact_edges) {
  const auto n=rows_of(points,"points");
  if(old_index.ndim()!=1||new_index.ndim()!=1||old_index.size()!=new_index.size())throw std::invalid_argument("expected aligned retained voxel matches");
  const auto* p=points.data();const auto* a=old_index.data();const auto* b=new_index.data();
  const auto matches=static_cast<std::size_t>(old_index.size());
  const supermap_kernels::SurfaceOptions options{normal_radius,neighbor_radius,cosine,tolerance,max_neighbors,min_region_voxels,workers};
  supermap_kernels::PersistentSurfaceUpdate result;
  {py::gil_scoped_release release;result=supermap_kernels::update_persistent_surface(previous,p,n,a,b,matches,options,max_dirty_fraction,reuse_state,{accelerator,compact_edges});}
  return py::make_tuple(result.snapshot,result.incremental,result.dirty_voxels,graph_timing(result.timing));
}

py::tuple advance_persistent_map(std::shared_ptr<supermap_kernels::PersistentMapState> previous,
                                Points world,double voxel_size,py::ssize_t capacity,double normal_radius,
                                double neighbor_radius,int max_neighbors,double cosine,double tolerance,
                                int min_region_voxels,int workers,bool incremental,std::int64_t capture_id,
                                double stamp,double ttl,std::int64_t next_region,
                                supermap_kernels::PersistentGraphAccelerator* accelerator,bool compact_edges) {
  const auto n=rows_of(world,"world");
  if(capacity<0)throw std::invalid_argument("invalid map capacity");
  const supermap_kernels::SurfaceOptions options{normal_radius,neighbor_radius,cosine,tolerance,max_neighbors,min_region_voxels,workers};
  const auto* p=world.data();
  supermap_kernels::PersistentMapUpdate result;
  {py::gil_scoped_release release;result=supermap_kernels::advance_persistent_map(previous,p,n,voxel_size,capacity,options,
      incremental,capture_id,stamp,ttl,next_region,{accelerator,compact_edges});}
  auto timing=graph_timing(result.surface.timing);
  timing["map_wall_ms"]=result.wall_ms;timing["map_voxel_ms"]=result.voxel_ms;
  timing["map_metadata_ms"]=result.metadata_ms;timing["map_regions_ms"]=result.regions_ms;
  timing["map_retained_bytes"]=result.retained_bytes;timing["map_previous_bytes"]=result.previous_bytes;
  return py::make_tuple(result.state,result.surface.incremental,result.surface.dirty_voxels,timing);
}

template<typename T,int Flags>
std::vector<T> copy_vector(const py::array_t<T,Flags>& array) {
  return array.size()?std::vector<T>(array.data(),array.data()+array.size()):std::vector<T>{};
}

std::shared_ptr<supermap_kernels::PersistentMapState> adopt_persistent_map(
    std::shared_ptr<supermap_kernels::PersistentSurfaceSnapshot> graph,Indices cells,Indices captures,
    Labels regions,Labels semantic,py::array_t<float,py::array::c_style|py::array::forcecast> confidence,
    Points label_stamp,Indices input_map,std::int64_t next_region,double stamp) {
  if(cells.ndim()!=2||cells.shape(1)!=3||captures.ndim()!=1||regions.ndim()!=1||
      semantic.ndim()!=1||confidence.ndim()!=1||label_stamp.ndim()!=1||input_map.ndim()!=1)
    throw std::invalid_argument("invalid corrected map array shape");
  auto c=copy_vector(cells),cap=copy_vector(captures),input=copy_vector(input_map);
  auto r=copy_vector(regions),s=copy_vector(semantic);
  auto f=copy_vector(confidence);auto t=copy_vector(label_stamp);
  py::gil_scoped_release release;
  return supermap_kernels::adopt_persistent_map(std::move(graph),std::move(c),std::move(cap),
      std::move(r),std::move(s),std::move(f),std::move(t),std::move(input),next_region,stamp);
}

py::tuple assign_stable_regions(Labels components,Labels old_regions,std::int64_t next_region) {
  if(components.ndim()!=1||old_regions.ndim()!=1||components.size()!=old_regions.size())throw std::invalid_argument("expected aligned region arrays");
  const auto* c=components.data();const auto* r=old_regions.data();const auto n=static_cast<std::size_t>(components.size());
  supermap_kernels::StableRegions result;
  {py::gil_scoped_release release;result=supermap_kernels::assign_stable_regions(c,r,n,next_region);}
  return py::make_tuple(vector_array(std::move(result.regions)),result.next_region);
}

py::tuple remap_voxel_metadata(py::ssize_t n,Indices old_index,Indices new_index,Indices current_map,
    Indices captures,Labels regions,Labels semantic,py::array_t<float,py::array::c_style|py::array::forcecast> confidence,
    Points label_stamp,std::int64_t capture_id,double stamp,double ttl) {
  const auto old_n=captures.size();
  if(n<0||old_index.ndim()!=1||new_index.ndim()!=1||old_index.size()!=new_index.size()||current_map.ndim()!=1||
     captures.ndim()!=1||regions.ndim()!=1||semantic.ndim()!=1||confidence.ndim()!=1||label_stamp.ndim()!=1||
     regions.size()!=old_n||semantic.size()!=old_n||confidence.size()!=old_n||label_stamp.size()!=old_n)
    throw std::invalid_argument("expected aligned voxel metadata arrays");
  const auto* a=old_index.data();const auto* b=new_index.data();const auto* cur=current_map.data();const auto* c=captures.data();
  const auto* r=regions.data();const auto* s=semantic.data();const auto* f=confidence.data();const auto* t=label_stamp.data();
  const auto matches=static_cast<std::size_t>(old_index.size()),current=static_cast<std::size_t>(current_map.size());
  supermap_kernels::VoxelMetadata out;
  {py::gil_scoped_release release;out=supermap_kernels::remap_voxel_metadata(n,old_n,a,b,matches,cur,current,c,r,s,f,t,capture_id,stamp,ttl);}
  return py::make_tuple(vector_array(std::move(out.captures)),vector_array(std::move(out.old_regions)),
    vector_array(std::move(out.semantic)),vector_array(std::move(out.confidence)),vector_array(std::move(out.label_stamp)));
}

py::tuple prepare_voxel_scan(Points world, const py::array& cells, Points old_points,
                              double voxel_size, bool accumulate, py::ssize_t capacity) {
  if (world.ndim()!=2 || world.shape(1)!=3 || cells.ndim()!=2 || cells.shape(1)!=3 ||
      !cells.dtype().is(py::dtype::of<std::int64_t>()) || old_points.ndim()!=2 || old_points.shape(1)!=3 ||
      old_points.shape(0)!=cells.shape(0) || capacity<0) throw std::invalid_argument("expected Nx3 world and aligned old voxel arrays");
  Indices old_cells(cells);
  const auto* xyz=world.data(); const auto* c=old_cells.data();const auto* p=old_points.data();
  const auto n=static_cast<std::size_t>(world.shape(0)), old=static_cast<std::size_t>(cells.shape(0));
  supermap_kernels::VoxelScan r;
  {py::gil_scoped_release release;r=supermap_kernels::prepare_voxel_scan(xyz,n,c,p,old,voxel_size,accumulate,capacity);}
  auto result_cells=vector_array(std::move(r.cells));
  auto result_points=vector_array(std::move(r.points));
  const auto rows=result_cells.size()/3;
  return py::make_tuple(result_cells.reshape({rows,static_cast<py::ssize_t>(3)}),
      result_points.reshape({rows,static_cast<py::ssize_t>(3)}),vector_array(std::move(r.old_index)),
      vector_array(std::move(r.new_index)),vector_array(std::move(r.current_map)),vector_array(std::move(r.input_map)));
}

py::tuple match_voxel_cells(const py::array& old,const py::array& current) {
  if (old.ndim()!=2 || old.shape(1)!=3 || current.ndim()!=2 || current.shape(1)!=3 ||
      !old.dtype().is(py::dtype::of<std::int64_t>()) || !current.dtype().is(py::dtype::of<std::int64_t>()))
    throw std::invalid_argument("expected sorted Nx3 int64 voxel cells");
  Indices a(old),b(current);
  const auto* ap=a.data();const auto* bp=b.data();
  const auto n=static_cast<std::size_t>(a.shape(0)),m=static_cast<std::size_t>(b.shape(0));
  supermap_kernels::CellMatches result;
  {py::gil_scoped_release release;result=supermap_kernels::match_voxel_cells(ap,n,bp,m);}
  return py::make_tuple(vector_array(std::move(result.old_index)),vector_array(std::move(result.new_index)));
}

py::array encode_mask_spans(const py::array& mask) {
  if (mask.ndim()!=2 || !mask.dtype().is(py::dtype::of<bool>()))
    throw std::invalid_argument("expected HxW boolean mask");
  Flags contiguous(mask);
  std::vector<std::uint32_t> result;
  const auto* data=contiguous.data();
  const auto size=static_cast<std::size_t>(contiguous.size());
  { py::gil_scoped_release release; result=supermap_kernels::encode_mask_spans(data,size); }
  auto array=vector_array(std::move(result));
  return array.reshape({array.size()/2,static_cast<py::ssize_t>(2)});
}

py::array canonical_mask_spans(const py::array& runs, py::ssize_t size) {
  if (size<0 || runs.ndim()!=2 || runs.shape(1)!=2 || !runs.dtype().is(py::dtype::of<std::int64_t>()))
    throw std::invalid_argument("expected int64 [start,length] spans and nonnegative image size");
  Indices contiguous(runs);
  std::vector<std::uint32_t> result;
  const auto* data=contiguous.data();
  const auto count=static_cast<std::size_t>(contiguous.shape(0));
  { py::gil_scoped_release release; result=supermap_kernels::canonical_mask_spans(data,count,static_cast<std::size_t>(size)); }
  auto array=vector_array(std::move(result));
  return array.reshape({array.size()/2,static_cast<py::ssize_t>(2)});
}

supermap_kernels::PinholeCamera annotation_camera(const double* t, double fx, double fy, double cx, double cy,
                                                std::int32_t width, std::int32_t height) {
  for (int j = 0; j < 4; ++j) {
    const double target = j==3 ? 1. : 0.;
    if (!(std::abs(t[12+j]-target) <= 1e-8+1e-5*target)) {
      throw std::invalid_argument("invalid homogeneous camera pose");
    }
  }
  supermap_kernels::PinholeCamera camera{};
  for (int row = 0; row < 3; ++row) {
    for (int col = 0; col < 3; ++col) camera.rotation[3*row+col] = t[4*row+col];
    camera.translation[row] = t[4*row+3];
  }
  camera.fx=fx; camera.fy=fy; camera.cx=cx; camera.cy=cy; camera.width=width; camera.height=height;
  return camera;
}

py::tuple compact_projection_tuple(supermap_kernels::CameraProjection&& result) {
  py::array_t<bool> visible(static_cast<py::ssize_t>(result.visible.size()));
  if (!result.visible.empty()) std::copy(result.visible.begin(), result.visible.end(), visible.mutable_data());
  return py::make_tuple(vector_array(std::move(result.index)), vector_array(std::move(result.v)),
      vector_array(std::move(result.u)), vector_array(std::move(result.depth)),
      vector_array(std::move(result.nearest)), visible);
}

py::tuple project_annotation_cpu(Points xyz, Indices input_map, Points pose,
                                 double fx, double fy, double cx, double cy,
                                 std::int32_t width, std::int32_t height,
                                 double radius, Index max_px, double tolerance, double gap) {
  if (xyz.ndim() != 2 || xyz.shape(1) != 3 || input_map.ndim() != 1 ||
      input_map.shape(0) != xyz.shape(0) || pose.ndim() != 2 || pose.shape(0) != 4 || pose.shape(1) != 4) {
    throw std::invalid_argument("expected Nx3 points, N input map indices and 4x4 pose");
  }
  const auto camera=annotation_camera(pose.data(),fx,fy,cx,cy,width,height);
  supermap_kernels::CameraProjection result;
  const auto* points = xyz.data();
  const auto* map = input_map.data();
  const auto n = static_cast<std::size_t>(xyz.shape(0));
  {
    py::gil_scoped_release release;
    result = supermap_kernels::project_annotation_cpu(points, map, n, camera, radius, max_px, tolerance, gap);
  }
  return compact_projection_tuple(std::move(result));
}

#ifdef SUPERMAP_HAS_CUDA
py::list project_annotation_cuda(supermap_kernels::CudaAnnotationWorkspace& workspace,
                                 Points xyz, Indices input_map, Points poses, Points intrinsics,
                                 const py::array& image_sizes, double radius, Index max_px,
                                 double tolerance, double gap, const py::object& packed_masks) {
  if (xyz.ndim()!=2 || xyz.shape(1)!=3 || input_map.ndim()!=1 || input_map.shape(0)!=xyz.shape(0) ||
      poses.ndim()!=3 || poses.shape(1)!=4 || poses.shape(2)!=4 || poses.shape(0)>32 ||
      intrinsics.ndim()!=2 || intrinsics.shape(1)!=4 || intrinsics.shape(0)!=poses.shape(0) ||
      image_sizes.ndim()!=2 || image_sizes.shape(0)!=poses.shape(0) || image_sizes.shape(1)!=2 ||
      !image_sizes.dtype().is(py::dtype::of<std::int32_t>())) {
    throw std::invalid_argument("expected Nx3 points, N input map, Cx4x4 poses, Cx4 intrinsics, Cx2 int32 sizes");
  }
  Labels sizes(image_sizes);
  const auto count=static_cast<std::size_t>(poses.shape(0));
  std::vector<supermap_kernels::PinholeCamera> cameras;
  cameras.reserve(count);
  for (std::size_t c=0;c<count;++c) {
    const auto* intr=intrinsics.data()+4*c;
    const auto* size=sizes.data()+2*c;
    cameras.push_back(annotation_camera(poses.data()+16*c,intr[0],intr[1],intr[2],intr[3],size[0],size[1]));
  }
  std::vector<supermap_kernels::PackedCameraMasks> masks;
  if (!packed_masks.is_none()) {
    const auto sequence=py::cast<py::sequence>(packed_masks);
    if (static_cast<std::size_t>(sequence.size())!=count) throw std::invalid_argument("expected one mask layout per camera");
    masks.resize(count);
    for (std::size_t c=0;c<count;++c) {
      const py::object entry=sequence[c];
      if (entry.is_none()) continue;
      const auto pair=py::cast<py::tuple>(entry);
      if (pair.size()!=2) throw std::invalid_argument("expected (runs,offsets) packed mask tuple");
      const auto runs=py::cast<py::array>(pair[0]), offsets=py::cast<py::array>(pair[1]);
      if (runs.ndim()!=2 || runs.shape(1)!=2 || offsets.ndim()!=1 || offsets.size()<1 || offsets.size()>65 ||
          !runs.dtype().is(py::dtype::of<std::uint32_t>()) || !offsets.dtype().is(py::dtype::of<std::uint32_t>()))
        throw std::invalid_argument("expected uint32 Rx2 runs and D+1 offsets (D<=64)");
      using Packed=py::array_t<std::uint32_t,py::array::c_style | py::array::forcecast>;
      const Packed r(runs),o(offsets);
      if (r.size()) masks[c].runs.assign(r.data(),r.data()+r.size());
      masks[c].offsets.assign(o.data(),o.data()+o.size());
    }
  }
  const auto n=static_cast<std::size_t>(xyz.shape(0));
  const auto* points=xyz.data();
  const auto* map=input_map.data();
  std::vector<supermap_kernels::CameraProjection> projected;
  {
    py::gil_scoped_release release;
    projected=workspace.project_with_masks(points,map,n,cameras.data(),count,radius,max_px,tolerance,gap,
                                           masks.empty() ? nullptr : masks.data());
  }
  py::list result;
  for (auto& camera : projected) {
    if (packed_masks.is_none()) result.append(compact_projection_tuple(std::move(camera)));
    else {
      py::object bits=py::none();
      if (camera.has_mask_bits) bits=vector_array(std::move(camera.mask_bits));
      auto compact=compact_projection_tuple(std::move(camera));
      py::tuple masked(7);
      for (int i=0;i<6;++i) masked[i]=compact[i];
      masked[6]=bits;
      result.append(masked);
    }
  }
  return result;
}
#endif

py::tuple reduce_voxel_evidence(Indices map, Labels labels,
    py::array_t<float,py::array::c_style | py::array::forcecast> scores, py::ssize_t voxels) {
  if (map.ndim()!=1 || labels.ndim()!=1 || scores.ndim()!=1 || map.size()!=labels.size() ||
      map.size()!=scores.size() || voxels<0) throw std::invalid_argument("expected matching point-evidence arrays");
  supermap_kernels::VoxelEvidence result;
  const auto* m=map.data(); const auto* l=labels.data(); const auto* s=scores.data();
  const auto n=static_cast<std::size_t>(map.size());
  { py::gil_scoped_release release; result=supermap_kernels::reduce_voxel_evidence(m,l,s,n,voxels); }
  return py::make_tuple(vector_array(std::move(result.voxel)),vector_array(std::move(result.label)),
                        vector_array(std::move(result.confidence)));
}

py::tuple vote_camera_labels_cpu(Labels labels,
                                 py::array_t<float, py::array::c_style | py::array::forcecast> weights,
                                 std::int32_t unknown) {
  if (labels.ndim() != 2 || weights.ndim() != 2 || labels.shape(0) != weights.shape(0) ||
      labels.shape(1) != weights.shape(1) || labels.shape(0) > 4) {
    throw std::invalid_argument("expected matching camera-by-point arrays (at most four cameras)");
  }
  const auto n = labels.shape(1);
  py::array_t<std::int32_t> winner(n);
  py::array_t<float> best(n);
  py::array_t<std::uint32_t> sources(n);
  const auto* ids = labels.data();
  const auto* weight = weights.data();
  auto* won = winner.mutable_data(); auto* score = best.mutable_data(); auto* source = sources.mutable_data();
  const auto k = static_cast<std::size_t>(labels.shape(0));
  {
    py::gil_scoped_release release;
    supermap_kernels::vote_camera_labels_cpu(ids, weight, k, static_cast<std::size_t>(n), unknown, won, score, source);
  }
  return py::make_tuple(winner,best,sources);
}

template<class Project>
py::tuple project_pinhole_batch(Points xyz, Points poses, Points intrinsics, const py::array& image_sizes, Project project) {
  if (xyz.ndim() != 2 || xyz.shape(1) != 3 || poses.ndim() != 3 ||
      poses.shape(1) != 4 || poses.shape(2) != 4 || intrinsics.ndim() != 2 ||
      intrinsics.shape(1) != 4 || intrinsics.shape(0) != poses.shape(0) ||
      image_sizes.ndim() != 2 || image_sizes.shape(0) != poses.shape(0) || image_sizes.shape(1) != 2 ||
      !image_sizes.dtype().is(py::dtype::of<std::int32_t>()) || poses.shape(0) > 32) {
    throw std::invalid_argument("expected Nx3 points, Cx4x4 poses, Cx4 intrinsics and Cx2 int32 image sizes (C<=32)");
  }
  const py::ssize_t n = xyz.shape(0), c = poses.shape(0);
  if (c && n > std::numeric_limits<py::ssize_t>::max()/c/static_cast<py::ssize_t>(sizeof(double))) {
    throw std::invalid_argument("projection output size overflow");
  }
  Labels sizes(image_sizes);
  const auto* transforms = poses.data();
  const auto* calibration = intrinsics.data();
  const auto* resolutions = sizes.data();
  std::vector<supermap_kernels::PinholeCamera> cameras(static_cast<std::size_t>(c));
  for (py::ssize_t i = 0; i < c; ++i) {
    auto& camera = cameras[i];
    const auto* t = transforms+16*i;
    for (int j = 0; j < 4; ++j) {
      if (t[12+j] != (j==3 ? 1. : 0.)) throw std::invalid_argument("invalid homogeneous camera pose");
    }
    for (int row = 0; row < 3; ++row) {
      for (int col = 0; col < 3; ++col) camera.rotation[3*row+col] = t[4*row+col];
      camera.translation[row] = t[4*row+3];
    }
    camera.fx = calibration[4*i]; camera.fy = calibration[4*i+1];
    camera.cx = calibration[4*i+2]; camera.cy = calibration[4*i+3];
    camera.width = resolutions[2*i]; camera.height = resolutions[2*i+1];
  }
  std::vector<py::ssize_t> shape{c,n};
  py::array_t<std::int32_t> u(shape), v(shape);
  py::array_t<double> depth(shape);
  const auto* points = xyz.data();
  auto* us = u.mutable_data(); auto* vs = v.mutable_data(); auto* depths = depth.mutable_data();
  {
    py::gil_scoped_release release;
    project(points, static_cast<std::size_t>(n), cameras.data(), static_cast<std::size_t>(c), us, vs, depths);
  }
  return py::make_tuple(u,v,depth);
}

}  // namespace

void bind_pose_graph(py::module_& m);

PYBIND11_MODULE(_native, m) {
  bind_pose_graph(m);
  m.doc() = "Compiled kernels for semantic_mapping; the NumPy/SciPy implementations are the reference.";
  m.def("decode_mask_spans", &decode_mask_spans, py::arg("runs"), py::arg("size"), py::arg("width") = 0,
        "Decode int64 mask spans to (flat bool mask, half-open xyxy bounds).");
  m.def("decode_object_cloud",&decode_object_cloud,py::arg("data"),py::arg("width"),py::arg("height"),
    py::arg("point_step"),py::arg("row_step"),py::arg("offsets"),py::arg("types"),py::arg("big_endian"),py::arg("homogeneous")=false);
  py::class_<supermap_kernels::ObjectDepthRasterizer>(m,"ObjectDepthRasterizer")
    .def("rasterize",&raster_object_depth,py::arg("hx"),py::arg("hy"),py::arg("z"),py::arg("width"),
      py::arg("height"),py::arg("focal"),py::arg("radius_m"),py::arg("max_px"),py::arg("gap_m"),py::arg("grid_px"))
    .def_property_readonly("last_timing",&object_depth_timing);
  py::class_<supermap_kernels::CpuObjectDepthWorkspace,supermap_kernels::ObjectDepthRasterizer>(m,"CpuObjectDepthWorkspace")
    .def(py::init<>());
#ifdef SUPERMAP_HAS_CUDA
  py::class_<supermap_kernels::CudaObjectDepthWorkspace,supermap_kernels::ObjectDepthRasterizer>(m,"CudaObjectDepthWorkspace")
    .def(py::init<int>(),py::arg("device")=0);
#endif
  py::class_<RecordState,RecordPtr>(m,"ObjectRecordState")
    .def_static("adopt",&adopt_object_records)
    .def_static("spawn",[](Points points,std::int64_t capture,bool track_support){
      const auto n=rows_of(points,"object points");py::gil_scoped_release release;
      return RecordState::spawn(points.data(),n,capture,track_support);
    })
    .def_property_readonly("size",&RecordState::size)
    .def_property_readonly("existing_count",&RecordState::existing_count)
    .def_property_readonly("storage_bytes",&RecordState::storage_bytes)
    .def("arrays",&record_arrays,py::arg("previous")=nullptr,py::arg("prior")=py::tuple())
    .def("shares",[](const RecordState& state,const RecordState& previous){
      const auto s=state.shares(previous);return py::make_tuple(s[0],s[1],s[2],s[3],s[4]);
    })
    .def("copy",[](const RecordState& state){py::gil_scoped_release release;return state.copy();})
    .def("clear_captures",[](const RecordState& state){py::gil_scoped_release release;return state.clear_captures();})
    .def("replace_points",[](const RecordState& state,Points points){
      const auto n=rows_of(points,"object points");py::gil_scoped_release release;return state.replace_points(points.data(),n);
    })
    .def("subset",[](const RecordState& state,Indices indices,bool track_support){
      if(indices.ndim()!=1)throw std::invalid_argument("object indices must be one-dimensional");
      py::gil_scoped_release release;return state.subset(indices.data(),indices.size(),track_support);
    })
    .def("fuse",[](const RecordState& state,Points points,double voxel_size,std::int64_t capture,bool track_support){
      const auto n=rows_of(points,"incoming object points");py::gil_scoped_release release;
      return state.fuse(points.data(),n,voxel_size,capture,track_support);
    })
    .def("merge",[](const RecordState& state,const RecordState& other,double size,bool track_support){
      py::gil_scoped_release release;return state.merge(other,size,track_support);
    })
    .def("evidence",&record_evidence,py::arg("states"),py::arg("pixels"),py::arg("inside"),
      py::arg("hit"),py::arg("miss"),py::arg("unknown"),py::arg("log_min"),py::arg("log_max"),
      py::arg("inside_step"),py::arg("outside_step"),py::arg("clamp"),py::arg("prune_odds"),py::arg("prune_membership"),
      py::arg("preserve_body"),py::arg("track_support"))
    .def("reinforce",&record_reinforce);
  m.def("collect_object_depth",&collect_object_depth,py::arg("depth"),py::arg("mask"),py::arg("origin_u"),
    py::arg("origin_v"),py::arg("mad_factor"),py::arg("min_tolerance"));
  m.def("lift_object_depth",&lift_object_depth);
  m.def("object_voxel_indices",&object_voxel_indices);
  m.def("object_has_distinct_voxels",&object_has_distinct_voxels);
  m.def("object_dominant_component",&object_dominant_component);
  m.def("object_bounds",&object_bounds);
  m.def("object_radius_hits",&object_radius_hits);
  m.def("fuse_object_records",&fuse_object_records);
  m.def("classify_object_projection",&classify_object_projection);
  m.def("object_box_iou_matrix",&object_box_iou_matrix);
  m.def("object_3d_candidates",&object_3d_candidates);
  m.def("gravity_obb_bounds",[](Points points,double voxel,double trim,double yaw){
    const auto n=rows_of(points,"object points");
    std::array<double,6> bounds;
    {py::gil_scoped_release release;bounds=supermap_kernels::gravity_obb_bounds(points.data(),n,voxel,trim,yaw);}
    auto center=py::array_t<double>(3),dimensions=py::array_t<double>(3);
    std::copy_n(bounds.begin(),3,center.mutable_data());
    std::copy_n(bounds.begin()+3,3,dimensions.mutable_data());
    return py::make_tuple(center,dimensions);
  });
  m.def("object_surface_normals",&object_surface_normals,py::arg("points"),py::arg("radius"),
    py::arg("max_neighbors"),py::arg("min_neighbors"),py::arg("min_planarity"));
  m.def("fit_gravity_object_box",&fit_gravity_object_box,py::arg("points"),py::arg("normals"),py::arg("reliable"),
    py::arg("planarity"),py::arg("weights"),py::arg("voxel_size"),py::arg("trim_percentile"),py::arg("patch_size"),
    py::arg("patch_vote_cap"),py::arg("min_horizontal"),py::arg("angular_tolerance"),py::arg("min_consensus"),
    py::arg("min_inlier_fraction"),py::arg("min_normals"),py::arg("min_patches"),
    py::arg("previous_yaw")=std::numeric_limits<double>::quiet_NaN());
  m.def("object_3d_candidate_pairs",&object_3d_candidate_pairs);
  m.def("summarize_regions",&summarize_regions,py::arg("points"),py::arg("regions"),py::arg("labels"));
  m.attr("PERSISTENT_GEOMETRY_ACCELERATOR")=true;
  py::class_<supermap_kernels::PersistentGraphAccelerator>(m,"PersistentGraphAccelerator");
  py::class_<supermap_kernels::PersistentSurfaceSnapshot,std::shared_ptr<supermap_kernels::PersistentSurfaceSnapshot>>(m,"PersistentSurfaceSnapshot")
    .def("arrays",[](const std::shared_ptr<supermap_kernels::PersistentSurfaceSnapshot>& state){
      const auto n=static_cast<py::ssize_t>(state->size()),e=static_cast<py::ssize_t>(state->rows.size());
      return py::make_tuple(persistent_view(state,state->points.data(),{n,3}),persistent_view(state,state->normals.data(),{n,3}),
        persistent_view(state,state->reliable.get(),{n}),persistent_view(state,state->rows.data(),{e}),persistent_view(state,state->cols.data(),{e}),
        persistent_view(state,state->components.data(),{n}));
    });
  m.def("update_persistent_surface",&update_persistent_surface,py::arg("previous"),py::arg("points"),py::arg("old_index"),py::arg("new_index"),
    py::arg("normal_radius"),py::arg("neighbor_radius"),py::arg("max_neighbors"),py::arg("cosine"),py::arg("plane_tolerance"),
    py::arg("min_region_voxels"),py::arg("workers"),py::arg("max_dirty_fraction")=.5,py::arg("reuse_state")=true,py::arg("accelerator")=nullptr,py::arg("compact_edges")=true);
  py::class_<supermap_kernels::PersistentMapState,std::shared_ptr<supermap_kernels::PersistentMapState>>(m,"PersistentMapState")
    .def_property_readonly("graph",[](const supermap_kernels::PersistentMapState& state){return state.graph;})
    .def_readonly("next_region",&supermap_kernels::PersistentMapState::next_region)
    .def_readonly("stamp",&supermap_kernels::PersistentMapState::stamp)
    .def_property_readonly("storage_bytes",&supermap_kernels::PersistentMapState::storage_bytes)
    .def("arrays",[](const std::shared_ptr<supermap_kernels::PersistentMapState>& state){
      const auto n=static_cast<py::ssize_t>(state->size()),m=static_cast<py::ssize_t>(state->input_map.size());
      return py::make_tuple(persistent_view(state,state->cells.data(),{n,3}),persistent_view(state,state->captures.data(),{n}),
        persistent_view(state,state->regions.data(),{n}),persistent_view(state,state->semantic.data(),{n},true),
        persistent_view(state,state->confidence.data(),{n},true),persistent_view(state,state->label_stamp.data(),{n},true),
        persistent_view(state,state->input_map.data(),{m}));
    });
  m.def("advance_persistent_map",&advance_persistent_map,py::arg("previous"),py::arg("world"),py::arg("voxel_size"),
    py::arg("capacity"),py::arg("normal_radius"),py::arg("neighbor_radius"),py::arg("max_neighbors"),py::arg("cosine"),
    py::arg("plane_tolerance"),py::arg("min_region_voxels"),py::arg("workers"),py::arg("incremental"),
    py::arg("capture_id"),py::arg("stamp"),py::arg("ttl"),py::arg("next_region"),py::arg("accelerator")=nullptr,py::arg("compact_edges")=true);
  m.def("adopt_persistent_map",&adopt_persistent_map,py::arg("graph"),py::arg("cells"),py::arg("captures"),py::arg("regions"),
    py::arg("semantic"),py::arg("confidence"),py::arg("label_stamp"),py::arg("input_map"),py::arg("next_region"),py::arg("stamp"));
  m.def("assign_stable_regions",&assign_stable_regions,py::arg("components"),py::arg("old_regions"),py::arg("next_region"));
  m.def("remap_voxel_metadata",&remap_voxel_metadata,py::arg("size"),py::arg("old_index"),py::arg("new_index"),py::arg("current_map"),
    py::arg("captures"),py::arg("regions"),py::arg("semantic"),py::arg("confidence"),py::arg("label_stamp"),py::arg("capture_id"),py::arg("stamp"),py::arg("ttl"));
  m.def("prepare_voxel_scan",&prepare_voxel_scan,py::arg("world"),py::arg("old_cells"),py::arg("old_points"),
        py::arg("voxel_size"),py::arg("accumulate"),py::arg("capacity"),"Deterministic voxel quantization, first-return representatives and sorted merge.");
  m.def("match_voxel_cells",&match_voxel_cells,py::arg("old"),py::arg("current"),"Linear match of sorted unique voxel cells.");
  m.def("encode_mask_spans",&encode_mask_spans,py::arg("mask"),"Encode boolean image to canonical uint32 foreground spans.");
  m.def("canonical_mask_spans",&canonical_mask_spans,py::arg("runs"),py::arg("size"),
        "Validate and union arbitrary int64 runs into canonical uint32 spans.");
  m.def("project_annotation_cpu", &project_annotation_cpu, py::arg("points"), py::arg("input_map"),
        py::arg("world_from_camera"), py::arg("fx"), py::arg("fy"), py::arg("cx"), py::arg("cy"),
        py::arg("width"), py::arg("height"), py::arg("radius_m"), py::arg("max_px"),
        py::arg("tolerance"), py::arg("gap_m"),
        "Compact indexed projection, nearest pixel depth and footprint visibility in original scan order.");
  m.def("reduce_voxel_evidence",&reduce_voxel_evidence,py::arg("map_index"),py::arg("labels"),
        py::arg("scores"),py::arg("voxel_count"),"Reject ambiguous voxels and reduce agreeing semantic scores.");
  m.def("vote_camera_labels_cpu", &vote_camera_labels_cpu, py::arg("labels"), py::arg("weights"), py::arg("unknown") = 0,
        "Deterministic camera-order float32 voting for up to four cameras.");
  m.def("project_pinhole_cpu", [](Points xyz, Points poses, Points intrinsics, const py::array& image_sizes) {
    return project_pinhole_batch(xyz, poses, intrinsics, image_sizes, supermap_kernels::project_pinhole_cpu);
  }, py::arg("points"), py::arg("world_from_camera"), py::arg("intrinsics"), py::arg("image_sizes"),
  "Batched pinhole projection: (u,v,depth) in camera-major point order, invalid pixels -1.");
#ifdef SUPERMAP_HAS_CUDA
  m.def("cuda_projection_available", &supermap_kernels::cuda_projection_available);
  py::class_<supermap_kernels::CudaProjectionWorkspace>(m, "CudaProjectionWorkspace")
      .def(py::init<int>(), py::arg("device") = 0)
      .def("project", [](supermap_kernels::CudaProjectionWorkspace& workspace, Points xyz, Points poses,
                          Points intrinsics, const py::array& image_sizes) {
        return project_pinhole_batch(xyz, poses, intrinsics, image_sizes,
            [&workspace](const double* points, std::size_t n, const supermap_kernels::PinholeCamera* cams,
                         std::size_t c, std::int32_t* u, std::int32_t* v, double* depth) {
              workspace.project(points, n, cams, c, u, v, depth);
            });
      })
      .def_property_readonly("last_timing", [](const supermap_kernels::CudaProjectionWorkspace& workspace) {
        const auto t = workspace.last_timing();
        py::dict result;
        result["upload_ms"] = t.upload_ms; result["kernel_ms"] = t.kernel_ms; result["download_ms"] = t.download_ms;
        return result;
      });
  py::class_<supermap_kernels::CudaAnnotationWorkspace>(m,"CudaAnnotationWorkspace")
      .def(py::init<int>(),py::arg("device")=0)
      .def("project",&project_annotation_cuda,py::arg("points"),py::arg("input_map"),
           py::arg("world_from_camera"),py::arg("intrinsics"),py::arg("image_sizes"),
           py::arg("radius_m"),py::arg("max_px"),py::arg("tolerance"),py::arg("gap_m"),
           py::arg("packed_masks")=py::none())
      .def_property_readonly("last_timing",[](const supermap_kernels::CudaAnnotationWorkspace& workspace) {
        const auto t=workspace.last_timing();
        py::dict result;
        result["wall_ms"]=t.wall_ms; result["upload_ms"]=t.upload_ms; result["kernel_ms"]=t.kernel_ms;
        result["count_readback_ms"]=t.count_readback_ms; result["download_ms"]=t.download_ms;
        result["host_unpack_ms"]=t.host_unpack_ms; result["upload_bytes"]=t.upload_bytes;
        result["download_bytes"]=t.download_bytes; result["device_capacity_bytes"]=t.device_capacity_bytes;
        result["projected_points"]=t.projected_points;
        result["mask_upload_bytes"]=t.mask_upload_bytes; result["mask_download_bytes"]=t.mask_download_bytes;
        result["masks"]=t.masks;
        return result;
      });
  py::class_<supermap_kernels::CudaPersistentWorkspace,supermap_kernels::PersistentGraphAccelerator>(m,"CudaPersistentWorkspace")
    .def(py::init<int,bool>(),py::arg("device")=0,py::arg("gpu_halo")=true);
  py::class_<supermap_kernels::CudaSurfaceWorkspace>(m,"CudaSurfaceWorkspace")
    .def(py::init<int>(),py::arg("device")=0)
    .def("graph",[](supermap_kernels::CudaSurfaceWorkspace& workspace,Points points,double normal_radius,
                     double neighbor_radius,int max_neighbors,double cosine,double tolerance){
      const auto n=rows_of(points,"points");const auto* p=points.data();supermap_kernels::CudaSurfaceGraph r;
      {py::gil_scoped_release release;r=workspace.graph(p,n,normal_radius,neighbor_radius,max_neighbors,cosine,tolerance);}
      auto normals=vector_array(std::move(r.normals));py::array_t<bool> reliable(n);
      if(n)std::copy(r.reliable.begin(),r.reliable.end(),reliable.mutable_data());
      return py::make_tuple(normals.reshape({n,static_cast<Index>(3)}),reliable,vector_array(std::move(r.rows)),vector_array(std::move(r.cols)));
    },py::arg("points"),py::arg("normal_radius"),py::arg("neighbor_radius"),py::arg("max_neighbors"),py::arg("cosine"),py::arg("plane_tolerance"))
    .def_property_readonly("last_timing",[](const supermap_kernels::CudaSurfaceWorkspace& workspace){
      const auto t=workspace.last_timing();py::dict d;
      d["wall_ms"]=t.wall_ms;d["grid_ms"]=t.grid_ms;d["upload_ms"]=t.upload_ms;d["group_neighbors_ms"]=t.group_neighbors_ms;d["neighbors_ms"]=t.neighbors_ms;
      d["normals_ms"]=t.normals_ms;d["edges_ms"]=t.edges_ms;d["compact_ms"]=t.compact_ms;d["count_readback_ms"]=t.count_readback_ms;
      d["download_ms"]=t.download_ms;d["unpack_ms"]=t.unpack_ms;d["upload_bytes"]=t.upload_bytes;d["download_bytes"]=t.download_bytes;
      d["device_capacity_bytes"]=t.device_capacity_bytes;return d;
    });
  m.attr("CUDA_COMPILED") = true;
#else
  m.def("cuda_projection_available", []() { return false; });
  m.attr("CUDA_COMPILED") = false;
#endif
  m.def("surface_normals", &surface_normals, py::arg("points"), py::arg("index"), py::arg("radius"),
        py::arg("max_neighbors"), py::arg("workers") = -1,
        "PCA normals and planarity flags of points[index] (semantic_mapping.dense_cloud._surface_normals).");
  m.def("surface_edges", &surface_edges, py::arg("points"), py::arg("normals"), py::arg("reliable"), py::arg("index"),
        py::arg("radius"), py::arg("max_neighbors"), py::arg("cos_angle"), py::arg("plane_tolerance"),
        py::arg("workers") = -1,
        "Kept smooth-surface edges from points[index] (semantic_mapping.dense_cloud._surface_edges).");
  m.def("surface_graph", &surface_graph, py::arg("points"), py::arg("normal_index"), py::arg("edge_index"),
        py::arg("normal_radius"), py::arg("neighbor_radius"), py::arg("max_neighbors"), py::arg("cos_angle"),
        py::arg("plane_tolerance"), py::arg("normals"), py::arg("reliable"), py::arg("workers") = -1,
        py::arg("reuse_grid") = false, py::arg("profile") = false,
        "Normals of points[normal_index] and edges from points[edge_index] from one neighbour search: "
        "(normals, reliable, rows, cols).");
  m.def("remap_edges", &remap_edges, py::arg("rows"), py::arg("cols"), py::arg("old_to_new"), py::arg("dirty"),
        py::arg("fresh_rows"), py::arg("fresh_cols"), py::arg("workers") = -1,
        "Edges renumbered through old_to_new, without removed endpoints or dirty rows, in order, then the fresh "
        "edges (semantic_mapping.dense_cloud.update_surface_graph).");
  m.def("connected_components", &connected_components, py::arg("n"), py::arg("rows"), py::arg("cols"),
        "Undirected component label per node, numbered by smallest node (scipy.sparse.csgraph.connected_components).");
  m.def("within", &within, py::arg("points"), py::arg("seeds"), py::arg("radius"), py::arg("workers") = -1,
        "Whether each point has a seed closer than radius (semantic_mapping.dense_cloud._within).");
  m.def("fit_ground_plane", &fit_ground_plane, py::arg("points"), py::arg("tolerance_m"), py::arg("max_slope"),
        py::arg("cell_m"), py::arg("iterations"),
        "Local ground plane under world points (semantic_mapping.geometry_utils.fit_ground_plane): (plane, fitted).");
  m.def("occlusion_visible", &occlusion_visible, py::arg("us"), py::arg("vs"), py::arg("z"), py::arg("focal"),
        py::arg("width"), py::arg("height"), py::arg("radius_m"), py::arg("max_px"), py::arg("gap_m"),
        py::arg("grid_px"), py::arg("keep_dense_surfaces"),
        "Points no nearer footprint hides (semantic_mapping.geometry_utils.occlusion_visible).");
  m.def("depth_image", &depth_image, py::arg("us"), py::arg("vs"), py::arg("z"), py::arg("width"), py::arg("height"),
        "(H, W) nearest depth per pixel, 0 where none (semantic_mapping.geometry_utils.rasterize_depth).");
  m.def("fill_sparse_depth", &fill_sparse_depth, py::arg("depth"), py::arg("radius_px"), py::arg("workers") = -1,
        "Empty pixels take the minimum reading within radius_px (semantic_mapping.geometry_utils.fill_sparse_depth).");
  m.def("splat_depth_buffer", &splat_depth_buffer, py::arg("us"), py::arg("vs"), py::arg("z"), py::arg("focal"),
        py::arg("width"), py::arg("height"), py::arg("radius_m"), py::arg("max_px"),
        "Per-pixel nearest depth of square point footprints (semantic_mapping.geometry_utils.splat_depth_buffer).");
  m.attr("__version__") = "0.1.0";
  // Bumped whenever a signature or a result changes (semantic_mapping/native.py checks it).
  m.attr("SURFACE_GRID_REUSE") = true;
  m.attr("API_VERSION") = 1;
}
