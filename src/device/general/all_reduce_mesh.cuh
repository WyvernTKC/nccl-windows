/*************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 *
 * One-hop AllReduce for GPUs that all have a direct link to each other
 * (peer pointer table mode only). Same bytes per link as the Ring, but two
 * dependent steps per round instead of 2*(nRanks-1), and no block barriers:
 * every warp is a stream of its own, with its own flags and staging.
 *************************************************************************/

#ifndef NCCL_DEVICE_GENERAL_ALL_REDUCE_MESH_H_
#define NCCL_DEVICE_GENERAL_ALL_REDUCE_MESH_H_

#include "genk.cuh"
#include "flow_reduce.cuh"

constexpr int ncclGenkMeshPieceBytes = 32 << 10; // largest piece a warp reduces per round
constexpr int ncclGenkMeshMinPieceBytes = 2 << 10; // pieces are multiples of this: what a warp copies per iteration

namespace {
// Round i of a warp on rank r:
//   A(i) push the piece of my input that rank q reduces into q's staging slot i%2, for every q; signal rs = i+1
//   B(i) wait for rs >= i+1 from every peer; reduce the piece I own; store it to my output and to every peer; signal ag = i+1
//   C(i) wait for ag >= i+1 from every peer; copy the results that had to be staged
// executed as A(0), then A(i+1) B(i) C(i). Two slots need no credits:
//   A(i+1) reuses the input slots of round i-1, which every peer finished reading before its signal ag = i, seen in C(i-1);
//   B(i) reuses the result slots of round i-2, which every peer copied in its C(i-2), before its A(i), whose signal B(i) awaits.
// Round numbers continue across launches, so this also holds between operations.
//
// Results go straight into a peer's output buffer if that peer published its address, else through staging. In place this
// cannot overwrite input that is still needed: what B(i) stores at a peer is exactly the piece that peer pushed in A(i).
template <int N, template <typename> typename Red, typename T>
__device__ __forceinline__ void ncclGenkRun_AllReduce_Mesh(ncclGenkDevWorkArgs const* args) {
  ncclGenkArgsHandler handler{args};
  ncclGenkDevComm const& g = args->kcomm;
  int const rank = g.devComm.rank;
  int const nWarps = min((int)blockDim.x / WARP_SIZE, ncclGenkMeshWarps);
  int const warp = threadIdx.x / WARP_SIZE, lane = threadIdx.x % WARP_SIZE;
  if (warp >= nWarps) return;
  int const stream = blockIdx.x * ncclGenkMeshWarps + warp;
  constexpr int maxPieceElts = ncclGenkMeshPieceBytes / sizeof(T);
  constexpr int maxPeers = N - 1;
  static_assert((size_t)4 * N * ncclGenkMeshPieceBytes * ncclGenkMeshWarps <= ncclGenkMeshChannelSize, "staging size");

  // peer k of this warp; the start is rotated over the warps so that the links share the load at any moment
  int peer[maxPeers];
  ncclGenkMeshState* peerState[maxPeers];
  char* peerStage[maxPeers];
  auto const stateOf = [&](int q) {
    return (ncclGenkMeshState*)((char*)g.devComm.genkPeerBase[q] + (size_t)g.meshState * 128) + stream;
  };
  auto const stageOf = [&](int q) {
    return (char*)g.devComm.genkPeerBase[q] + (size_t)g.meshBuffer * 128 + (size_t)stream * 4 * N * ncclGenkMeshPieceBytes;
  };
  NVCC_PRAGMA_UNROLL_AUTO
  for (int k = 0; k < maxPeers; k++) {
    peer[k] = (rank + 1 + (k + warp + blockIdx.x) % maxPeers) % N;
    peerState[k] = stateOf(peer[k]);
    peerStage[k] = stageOf(peer[k]);
  }
  ncclGenkMeshState* const self = stateOf(rank);
  char* const stage = stageOf(rank);
  uint32_t volatile* const abortFlag = g.devComm.abortFlag;
  auto const slot = [](int kind, uint64_t round, int sender) { // kind 0: input pieces, 1: results
    return (size_t)((kind * 2 + (int)(round & 1)) * N + sender) * ncclGenkMeshPieceBytes;
  };
  auto const waitAll = [&](uint64_t volatile* flags, uint64_t value) {
    if (lane < maxPeers) {
      uint64_t volatile* f = flags + (rank + 1 + lane) % N;
      for (int spins = 0; *f < value;) {
        if (++spins == 4096) {
          if (*abortFlag) break;
          spins = 0;
        }
      }
    }
    __syncwarp();
  };
  auto const signalAll = [&](int kind, uint64_t value) {
    __syncwarp();
    if (lane == 0) {
      __threadfence_system();
      NVCC_PRAGMA_UNROLL_AUTO
      for (int k = 0; k < maxPeers; k++) {
        *(uint64_t volatile*)(kind ? &peerState[k]->ag[rank] : &peerState[k]->rs[rank]) = value;
      }
    }
  };
  uint64_t round = self->round;

  handler.forEachWork<T>([&] __device__(int block, int nBlocks, size_t nElts, size_t, ncclSymPtr<T> input,
                                        ncclSymPtr<T> output, uint64_t redOpArg) {
    T* const in = (T*)input.localPtr();
    T* const out = (T*)output.localPtr();
    if (nElts == 0) return;
    bool const direct = args->outputPeerAccessible;
    size_t const nStreams = (size_t)nBlocks * nWarps;
    size_t const share = divUp(nElts, nStreams * N);
    size_t const nRounds = divUp(share, (size_t)maxPieceElts);
    int piece = (int)alignUp(divUp(share, nRounds), (size_t)(ncclGenkMeshMinPieceBytes / sizeof(T)));
    piece = min(piece, maxPieceElts);
    size_t const stride = (size_t)piece * N * nStreams;
    size_t const first = (size_t)(block * nWarps + warp) * piece * N;
    if (first >= nElts) return;
    if (lane < maxPeers) *(void* volatile*)&peerState[lane]->out[rank] = direct ? out : nullptr; // published by the first signal
    auto const elts = [&](size_t offset) -> int { return offset >= nElts ? 0 : (int)min((size_t)piece, nElts - offset); };

    auto const push = [&](size_t base, uint64_t r) {
      // Whole pieces on 16-byte aligned buffers: load for all peers at once instead of one round trip per peer.
      if (base + (size_t)N * piece <= nElts && ((uintptr_t)in & 15) == 0) {
        constexpr int U = 4;
        BytePack<16>*src[maxPeers], *dst[maxPeers];
        NVCC_PRAGMA_UNROLL_AUTO
        for (int k = 0; k < maxPeers; k++) {
          src[k] = (BytePack<16>*)(in + base + (size_t)peer[k] * piece) + lane;
          dst[k] = (BytePack<16>*)(peerStage[k] + slot(0, r, rank)) + lane;
        }
        int const nPacks = (int)((size_t)piece * sizeof(T) / 16);
        for (int i = 0; i < nPacks; i += U * WARP_SIZE) {
          BytePack<16> v[maxPeers][U];
          NVCC_PRAGMA_UNROLL_AUTO
          for (int k = 0; k < maxPeers; k++) {
            NVCC_PRAGMA_UNROLL_AUTO
            for (int u = 0; u < U; u++) v[k][u] = ld_volatile_global<16>((uintptr_t)(src[k] + i + u * WARP_SIZE));
          }
          NVCC_PRAGMA_UNROLL_AUTO
          for (int k = 0; k < maxPeers; k++) {
            NVCC_PRAGMA_UNROLL_AUTO
            for (int u = 0; u < U; u++) st_global<16>((uintptr_t)(dst[k] + i + u * WARP_SIZE), v[k][u]);
          }
        }
        signalAll(0, r + 1);
        return;
      }
      NVCC_PRAGMA_UNROLL_AUTO
      for (int k = 0; k < maxPeers; k++) {
        size_t const o = base + (size_t)peer[k] * piece;
        T* src = in + o;
        T* dst = (T*)(peerStage[k] + slot(0, r, rank));
        ::reduceCopy<ncclCollUnroll(), Red<T>, T, 0, 1, 1, 0, 1, 1, 0>(
          lane, WARP_SIZE, redOpArg, false, 1, [=] __device__(int) -> T* { return src; }, 1,
          [=] __device__(int) -> T* { return dst; }, elts(o));
      }
      signalAll(0, r + 1);
    };
    push(first, round);
    for (size_t base = first; base < nElts; base += stride, round++) {
      if (base + stride < nElts) push(base + stride, round + 1);
      waitAll(self->rs, round + 1);
      size_t const o = base + (size_t)rank * piece;
      T* dsts[N];
      dsts[0] = out + o;
      uintptr_t misaligned = ((uintptr_t)in | (uintptr_t)out) & 15; // each rank may have its own alignment
      NVCC_PRAGMA_UNROLL_AUTO
      for (int k = 0; k < maxPeers; k++) {
        T* peerOut = (T*)*(void* volatile*)&self->out[peer[k]];
        dsts[1 + k] = peerOut ? peerOut + o : (T*)(peerStage[k] + slot(1, round, rank));
        misaligned |= (uintptr_t)peerOut & 15;
      }
      // Only its owner adds a piece, so all ranks end up with the same bits.
      if (base + (size_t)N * piece <= nElts && misaligned == 0) {
        constexpr int U = 4;
        Red<T> red(redOpArg);
        BytePack<16>*srcs[N], *ds[N];
        srcs[0] = (BytePack<16>*)(in + o) + lane;
        NVCC_PRAGMA_UNROLL_AUTO
        for (int q = 1; q < N; q++) srcs[q] = (BytePack<16>*)(stage + slot(0, round, (rank + q) % N)) + lane;
        NVCC_PRAGMA_UNROLL_AUTO
        for (int i = 0; i < N; i++) ds[i] = (BytePack<16>*)dsts[i] + lane;
        int const nPacks = (int)((size_t)piece * sizeof(T) / 16);
        for (int i = 0; i < nPacks; i += U * WARP_SIZE) {
          BytePack<16> v[N][U];
          NVCC_PRAGMA_UNROLL_AUTO
          for (int q = 0; q < N; q++) {
            NVCC_PRAGMA_UNROLL_AUTO
            for (int u = 0; u < U; u++) v[q][u] = ld_volatile_global<16>((uintptr_t)(srcs[q] + i + u * WARP_SIZE));
          }
          NVCC_PRAGMA_UNROLL_AUTO
          for (int q = 1; q < N; q++) {
            NVCC_PRAGMA_UNROLL_AUTO
            for (int u = 0; u < U; u++) v[0][u] = applyReduce(red, v[0][u], v[q][u]);
          }
          NVCC_PRAGMA_UNROLL_AUTO
          for (int d = 0; d < N; d++) {
            NVCC_PRAGMA_UNROLL_AUTO
            for (int u = 0; u < U; u++) st_global<16>((uintptr_t)(ds[d] + i + u * WARP_SIZE), v[0][u]);
          }
        }
      } else {
        ::reduceCopy<ncclCollUnroll(), Red<T>, T, 0, N, N, 0, N, N, 0>(
          lane, WARP_SIZE, redOpArg, false, N,
          [&] __device__(int q) -> T* { return q == 0 ? in + o : (T*)(stage + slot(0, round, (rank + q) % N)); }, N,
          [&] __device__(int i) -> T* { return dsts[i]; }, elts(o));
      }
      signalAll(1, round + 1);
      waitAll(self->ag, round + 1);
      if (!direct) {
        for (int k = 0; k < maxPeers; k++) {
          size_t const p = base + (size_t)peer[k] * piece;
          T* src = (T*)(stage + slot(1, round, peer[k]));
          T* dst = out + p;
          ::reduceCopy<ncclCollUnroll(), Red<T>, T, 0, 1, 1, 0, 1, 1, 0>(
            lane, WARP_SIZE, redOpArg, false, 1, [=] __device__(int) -> T* { return src; }, 1,
            [=] __device__(int) -> T* { return dst; }, elts(p));
        }
        __syncwarp();
      }
    }
  });
  if (lane == 0) self->round = round;
}
} // namespace

#endif
