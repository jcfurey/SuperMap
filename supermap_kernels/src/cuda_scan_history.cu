#include "supermap_kernels/scan_history.hpp"
#include "cuda_workspace.hpp"
#include "point_math.hpp"
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>
#include <cstring>

namespace supermap_kernels {
namespace {
using cuda_detail::check;
using Key = std::uint64_t;
using Row = std::uint32_t;
constexpr Key invalid_key=~Key{0};
constexpr int block_size=256;

// Temporary allocations live only during a correction. The previous
// persistent surface generation is never used as staging storage.
template<class T> struct Buffer : cuda_detail::DeviceBuffer<T> {
  explicit Buffer(std::size_t n) {this->ensure(n);}
  ~Buffer() {this->release();}
  Buffer(const Buffer&)=delete;
  Buffer& operator=(const Buffer&)=delete;
};

struct Pose {
  double t[12];
  Row start, count;
};

template<DotMode mode>
__global__ void project(const Pose* poses, const double* xyz, double size,
                        Key* keys, Row* rows, Row* tags, int* wide) {
  const Row k=blockIdx.x;
  const auto& scan=poses[k];
  const auto* t=scan.t;
  for (Row j=threadIdx.x;j<scan.count;j+=blockDim.x) {
    const Row i=scan.start+j;
    const auto* p=xyz+static_cast<std::size_t>(i)*3;
    const double x=p[0], y=p[1], z=p[2];
    rows[i]=i;
    tags[i]=k;
    if (!isfinite(x) || !isfinite(y) || !isfinite(z)) {
      keys[i]=invalid_key;
      continue;
    }
    const auto a=floor((detail::dot3<mode>(t,x,y,z)+t[3])/size);
    const auto b=floor((detail::dot3<mode>(t+4,x,y,z)+t[7])/size);
    const auto c=floor((detail::dot3<mode>(t+8,x,y,z)+t[11])/size);
    constexpr double offset=1048576.;
    if (!(a>=-offset && a<offset && b>=-offset && b<offset && c>=-offset && c<offset)) {
      atomicExch(wide,1);
      continue;
    }
    keys[i]=(Key(a+offset)<<42) | (Key(b+offset)<<21) | Key(c+offset);
  }
}

__global__ void mark_labels(Row* tags, const HistoryLabel* evidence, Row n) {
  const Row i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i<n) tags[evidence[i].row]=measured_bit|i;
}
}  // namespace

bool cuda_select_history(const std::vector<HistoryScan>& scans, const std::vector<HistoryLabel>& labels,
                         std::size_t count, double size, DotMode mode, std::size_t capacity,
                         std::vector<Row>& winners) {
  const int n=static_cast<int>(count);
  if (!n) return true;
  Buffer<Key> keys(count), sorted_keys(count);
  Buffer<Row> rows(count), sorted_rows(count), tags(count);
  Buffer<int> status(1);
  {
    // Keep incoming bytes identical to the CPU projection, including
    // the order of the FP64 products before signed floor quantization.
    std::vector<Pose> poses(scans.size());
    Buffer<double> xyz(3*count);
    Row start=0;
    for (std::size_t k=0;k<scans.size();++k) {
      const auto& scan=scans[k];
      auto& pose=poses[k];
      std::memcpy(pose.t,scan.pose.data(),sizeof(pose.t));
      pose.start=start;
      pose.count=static_cast<Row>(scan.count);
      if (scan.count)
        check(cudaMemcpy(xyz.data+3ull*start,scan.xyz,scan.count*3*sizeof(double),cudaMemcpyHostToDevice),
              "upload archived cloud");
      start+=pose.count;
    }
    Buffer<Pose> device_poses(poses.size());
    check(cudaMemcpy(device_poses.data,poses.data(),poses.size()*sizeof(Pose),cudaMemcpyHostToDevice),
          "upload corrected cloud poses");
    check(cudaMemset(status.data,0,sizeof(int)),"clear history bounds flag");
    if (mode==DotMode::Fused)
      project<DotMode::Fused><<<poses.size(),block_size>>>(
          device_poses.data,xyz.data,size,keys.data,rows.data,tags.data,status.data);
    else
      project<DotMode::Separate><<<poses.size(),block_size>>>(
          device_poses.data,xyz.data,size,keys.data,rows.data,tags.data,status.data);
    check(cudaGetLastError(),"project archived scans");
    int wide;
    check(cudaMemcpy(&wide,status.data,sizeof(int),cudaMemcpyDeviceToHost),"read history bounds flag");
    if (wide) return false;
  }
  Buffer<HistoryLabel> evidence(labels.size());
  if (!labels.empty()) {
    check(cudaMemcpy(evidence.data,labels.data(),labels.size()*sizeof(HistoryLabel),cudaMemcpyHostToDevice),
          "upload direct history evidence");
    mark_labels<<<(labels.size()+block_size-1)/block_size,block_size>>>(tags.data,evidence.data,labels.size());
    check(cudaGetLastError(),"index direct history evidence");
  }
  auto sort=[&](void* tmp,std::size_t& bytes) {
    return cub::DeviceRadixSort::SortPairs(tmp,bytes,keys.data,sorted_keys.data,rows.data,sorted_rows.data,n);
  };
  auto reduce=[&](void* tmp,std::size_t& bytes) {
    return cub::DeviceReduce::ReduceByKey(tmp,bytes,sorted_keys.data,keys.data,sorted_rows.data,rows.data,
                                           status.data,HistoryWinner{tags.data,evidence.data,static_cast<Row>(n)},n);
  };
  std::size_t a=0,b=0;
  check(sort(nullptr,a),"size history radix sort");
  check(reduce(nullptr,b),"size history voxel reduction");
  Buffer<unsigned char> scratch(std::max(a,b));
  check(sort(scratch.data,a),"sort history voxel keys");
  check(reduce(scratch.data,b),"reduce history voxel winners");
  int result;
  check(cudaMemcpy(&result,status.data,sizeof(int),cudaMemcpyDeviceToHost),"read corrected voxel count");
  Key last;
  check(cudaMemcpy(&last,keys.data+result-1,sizeof(Key),cudaMemcpyDeviceToHost),"read last history key");
  if (last==invalid_key) --result;
  if (static_cast<std::size_t>(result)>capacity)
    throw std::invalid_argument("map needs "+std::to_string(result)+" voxels; max_map_voxels="+std::to_string(capacity));
  winners.resize(result);
  if (result)
    check(cudaMemcpy(winners.data(),rows.data,result*sizeof(Row),cudaMemcpyDeviceToHost),
          "download corrected voxel winners");
  return true;
}
}  // namespace supermap_kernels
