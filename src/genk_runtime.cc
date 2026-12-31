/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "sym_kernels.h"
#include "alloc.h"
#include "bootstrap.h"
#include "comm.h"
#include "device.h"
#include "transport.h"
#include "param.h"
#include "nccl_device/core.h"
#include "nccl_device/utility.h"
#include <algorithm>
#include <mutex>
#include <new>

static ncclResult_t ncclGenkInitRingTopology(struct ncclComm* comm) {
  int const nChannels = comm->symkState.genkComm.nRingChannels;
  struct ncclGenkRing rings[MAXCHANNELS] = {};
  for (int c = 0; c < nChannels; c++) {
    struct ncclRing const& ring = comm->channels[c].ring;
    struct ncclGenkRing& genkRing = rings[c];
    genkRing.prev = ring.prev;
    genkRing.next = ring.next;
    genkRing.index = ring.index;
    genkRing.userRanks = comm->channels[c].devRingUserRanks;
  }
  if (comm->symkState.genkComm.rings == nullptr) {
    NCCLCHECK(ncclCudaCalloc(&comm->symkState.genkComm.rings, nChannels, comm->memManager));
    ncclCommPushCudaFree(comm, comm->symkState.genkComm.rings);
  }
  NCCLCHECK(ncclCudaMemcpy(comm->symkState.genkComm.rings, rings, nChannels));
  return ncclSuccess;
}

// Called after ncclDevrInitOnce(), when the LSA peer reachability used by flow processors is final.
static ncclResult_t ncclGenkInitTreeTopology(struct ncclComm* comm) {
  int const nChannels = comm->symkState.genkComm.nTreeChannels;
  struct ncclGenkTree trees[MAXCHANNELS] = {};

  for (int c = 0; c < nChannels; c++) {
    struct ncclTree const& tree = comm->channels[c].tree;
    struct ncclGenkTree& genkTree = trees[c];
    genkTree.upLsa = -1;
    genkTree.upGin = -1;
    genkTree.upIndex = -1;
    genkTree.downLsa = -1;
    genkTree.downLsaIndex = -1;
    genkTree.downGin[0] = -1;
    genkTree.downGin[1] = -1;
    genkTree.downGinIndices[0] = -1;
    genkTree.downGinIndices[1] = -1;

    if (tree.up != -1) {
      genkTree.upIndex = tree.upIndex;
      if (comm->rankToNode[tree.up] == comm->node) genkTree.upLsa = tree.up;
      else genkTree.upGin = tree.up;
    }

    int nDownGin = 0;
    for (int i = 0; i < NCCL_MAX_TREE_ARITY; i++) {
      int const peer = tree.down[i];
      if (peer == -1) continue;
      if (comm->rankToNode[peer] == comm->node) {
        if (genkTree.downLsa != -1) {
          WARN("Symmetric tree channel %d has more than one LSA child", c);
          return ncclInternalError;
        }
        genkTree.downLsa = peer;
        genkTree.downLsaIndex = tree.downIndices[i];
      } else {
        if (nDownGin == 2) {
          WARN("Symmetric tree channel %d has more than two GIN children", c);
          return ncclInternalError;
        }
        genkTree.downGin[nDownGin] = peer;
        genkTree.downGinIndices[nDownGin++] = tree.downIndices[i];
      }
    }
  }
  if (comm->symkState.genkComm.trees == nullptr) {
    NCCLCHECK(ncclCudaCalloc(&comm->symkState.genkComm.trees, nChannels, comm->memManager));
    ncclCommPushCudaFree(comm, comm->symkState.genkComm.trees);
  }
  NCCLCHECK(ncclCudaMemcpy(comm->symkState.genkComm.trees, trees, nChannels));
  return ncclSuccess;
}

static bool ncclGenkPeerNeedsGin(struct ncclComm* comm, int peer) {
  return peer != -1 && comm->rankToNode[peer] != comm->node;
}

static bool ncclGenkRingChannelSendsGin(struct ncclComm* comm, int channelId) {
  int const nChannels = comm->symkState.genkComm.nRingChannels;
  if (nChannels == 0) return false;
  return ncclGenkPeerNeedsGin(comm, comm->channels[channelId % nChannels].ring.next);
}

static bool ncclGenkTreeChannelSendsGin(struct ncclComm* comm, int channelId) {
  int const nChannels = comm->symkState.genkComm.nTreeChannels;
  if (nChannels == 0) return false;
  struct ncclTree const& tree = comm->channels[channelId % nChannels].tree;
  if (ncclGenkPeerNeedsGin(comm, tree.up)) return true;
  for (int i = 0; i < NCCL_MAX_TREE_ARITY; i++) {
    if (ncclGenkPeerNeedsGin(comm, tree.down[i])) return true;
  }
  return false;
}

static void ncclGenkAddGinPeer(struct ncclComm* comm, int peer, int* peers, int* nPeers) {
  if (!ncclGenkPeerNeedsGin(comm, peer)) return;
  for (int i = 0; i < *nPeers; i++) {
    if (peers[i] == peer) return;
  }
  peers[(*nPeers)++] = peer;
}

static void ncclGenkGinPeers(struct ncclComm* comm, int* peers, int* nPeers) {
  struct ncclGenkDevComm const* genk = &comm->symkState.genkComm;
  *nPeers = 0;
  for (int c = 0; c < genk->nRingChannels; c++) {
    struct ncclRing const& ring = comm->channels[c].ring;
    ncclGenkAddGinPeer(comm, ring.next, peers, nPeers);
    ncclGenkAddGinPeer(comm, ring.prev, peers, nPeers);
  }
  for (int c = 0; c < genk->nTreeChannels; c++) {
    struct ncclTree const& tree = comm->channels[c].tree;
    ncclGenkAddGinPeer(comm, tree.up, peers, nPeers);
    for (int i = 0; i < NCCL_MAX_TREE_ARITY; i++) {
      ncclGenkAddGinPeer(comm, tree.down[i], peers, nPeers);
    }
  }
}

static ncclResult_t ncclGenkInitDevComm(struct ncclComm* comm, bool enableGin, bool* needGenkDevComm) {
  struct ncclGenkDevComm* genk = &comm->symkState.genkComm;
  // Per-call CTA limits may reduce a launch, but cannot exceed this communicator-wide bound.
  int const nChannels = std::min(comm->nChannels, comm->config.maxCTAs);
  int const nTreePairs = ncclGenkTreePairCount(nChannels, genk->nTreeChannels, genk->nTreeSearchChannels);
  genk->nResourceChannels = nChannels;
  struct ncclDevCommRequirements reqs = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  reqs.ginStrongSignalsRequired = enableGin;
  reqs.ginVaSignalsRequired = false;
  int* ginCustomArray = nullptr;
#if !defined(NCCL_OS_WINDOWS)
  int nRingGinBuffers = 0;
  genk->ringGinChannelMask = genk->treeGinPairMask = 0;
  if (enableGin) {
    for (int c = 0; c < nChannels; c++) {
      if (ncclGenkRingChannelSendsGin(comm, c)) {
        genk->ringGinChannelMask |= 1UL << c;
        nRingGinBuffers++;
      }
      if (ncclGenkTreeChannelSendsGin(comm, c)) {
        int const pair = ncclGenkTreePairChannel(c, genk->nTreeChannels, genk->nTreeSearchChannels);
        genk->treeGinPairMask |= 1UL << pair;
      }
    }
  }

  size_t const ringGinChannelStride = alignUp(ncclGenkRingSimpleChannelSize, (size_t)128);
  size_t const treeGinPairStride = alignUp(ncclGenkTreeSimplePairSize, (size_t)128);
  size_t const ginFlowBufferSize = (size_t)nRingGinBuffers * ringGinChannelStride +
                                   (size_t)__builtin_popcountll(genk->treeGinPairMask) * treeGinPairStride;
  struct ncclDevResourceRequirements ginFlowReq = {};
  genk->ginSignal0 = 0;
  if (enableGin) {
    ginFlowReq.bufferSize = alignUp(ginFlowBufferSize, (size_t)128);
    ginFlowReq.bufferAlign = 128;
    ginFlowReq.outBufferHandle = &comm->symkState.genkGinFlow.bufHandle;
    ginFlowReq.ginSignalCount = 2 * (nChannels * ncclGenkRingConnections + nTreePairs * ncclGenkTreeConnectionsPerPair);
    ginFlowReq.outGinSignalStart = &comm->symkState.genkGinFlow.signal0;

    int nGinPeers;
    NCCLCHECK(ncclCalloc(&ginCustomArray, comm->nRanks));
    ncclGenkGinPeers(comm, ginCustomArray, &nGinPeers);
    // Fixed LSA-visible resources are prepended below, leaving this
    // rank-dependent local staging at the end of the window.
    ginFlowReq.next = reqs.resourceRequirementsList;
    reqs.resourceRequirementsList = &ginFlowReq;
    // Give each expanded Tree topology group its own context.
    reqs.ginContextCount = DIVUP(genk->nTreeChannels, genk->nTreeSearchChannels);
    reqs.ginConnectionType = NCCL_GIN_CONNECTION_CUSTOM_ARRAY;
    reqs.ginType = NCCL_GIN_TYPE_PROXY;
    reqs.ginCustomArray = ginCustomArray;
    reqs.ginCustomArrayCount = nGinPeers;
  }
#else
  (void)enableGin;
#endif

  struct ncclDevResourceRequirements ringBufferReq = {};
  ringBufferReq.bufferSize = (size_t)nChannels * ncclGenkRingSimpleChannelSize;
  ringBufferReq.bufferAlign = 128;
  ringBufferReq.outBufferHandle = &genk->ringBuffer;
  ringBufferReq.next = reqs.resourceRequirementsList;
  reqs.resourceRequirementsList = &ringBufferReq;

  struct ncclDevResourceRequirements treeBufferReq = {};
  treeBufferReq.bufferSize = (size_t)nTreePairs * ncclGenkTreeSimplePairSize;
  treeBufferReq.bufferAlign = 128;
  treeBufferReq.outBufferHandle = &genk->treeBuffer;
  treeBufferReq.next = reqs.resourceRequirementsList;
  reqs.resourceRequirementsList = &treeBufferReq;

  struct ncclDevResourceRequirements ringLLBufferReq = {};
  ringLLBufferReq.bufferSize = (size_t)nChannels * ncclGenkRingLLChannelWireBytes;
  ringLLBufferReq.bufferAlign = alignof(ncclLLFifoLine);
  ringLLBufferReq.outBufferHandle = &genk->ringLLBuffer;
  ringLLBufferReq.next = reqs.resourceRequirementsList;
  reqs.resourceRequirementsList = &ringLLBufferReq;

  struct ncclDevResourceRequirements treeLLBufferReq = {};
  treeLLBufferReq.bufferSize = (size_t)nTreePairs * ncclGenkTreeLLPairWireBytes;
  treeLLBufferReq.bufferAlign = alignof(ncclLLFifoLine);
  treeLLBufferReq.outBufferHandle = &genk->treeLLBuffer;
  treeLLBufferReq.next = reqs.resourceRequirementsList;
  reqs.resourceRequirementsList = &treeLLBufferReq;

  struct ncclDevResourceRequirements ringLL128BufferReq = {};
  ringLL128BufferReq.bufferSize = (size_t)nChannels * ncclGenkRingLL128ChannelWireBytes;
  ringLL128BufferReq.bufferAlign = NCCL_LL128_LINESIZE;
  ringLL128BufferReq.outBufferHandle = &genk->ringLL128Buffer;
  ringLL128BufferReq.next = reqs.resourceRequirementsList;
  reqs.resourceRequirementsList = &ringLL128BufferReq;

  struct ncclDevResourceRequirements treeLL128BufferReq = {};
  treeLL128BufferReq.bufferSize = (size_t)nTreePairs * ncclGenkTreeLL128PairWireBytes;
  treeLL128BufferReq.bufferAlign = NCCL_LL128_LINESIZE;
  treeLL128BufferReq.outBufferHandle = &genk->treeLL128Buffer;
  treeLL128BufferReq.next = reqs.resourceRequirementsList;
  reqs.resourceRequirementsList = &treeLL128BufferReq;

  struct ncclDevResourceRequirements connStateReq = {};
  connStateReq.bufferSize =
    (size_t)(nChannels * ncclGenkRingConnections + nTreePairs * ncclGenkTreeConnectionsPerPair) *
    sizeof(ncclFlowConnState);
  connStateReq.bufferAlign = alignof(ncclFlowConnState);
  connStateReq.outBufferHandle = &genk->connState;
  connStateReq.next = reqs.resourceRequirementsList;
  reqs.resourceRequirementsList = &connStateReq;

  ncclResult_t ret = ncclSuccess;
  if (needGenkDevComm) {
    // Schedule asynchronous creation of the genk devComm. Only the legacy group launch defers it,
    // also for a communicator on the new enqueue path.
    NCCLCHECKGOTO(ncclDevrCommCreateAsync(comm, &reqs, &genk->devComm, /*isInternal=*/true,
                                          /*deviceCodeVersion=*/NCCL_VERSION_CODE, /*enqueueRearch=*/false),
                  ret, exit);
    *needGenkDevComm = true;
  } else {
    // genk devComm can be created immediately.
    NCCLCHECKGOTO(ncclDevrCommCreateInternal(comm, &reqs, &genk->devComm, /*isInternal=*/true,
                                             /*deviceCodeVersion=*/NCCL_VERSION_CODE),
                  ret, exit);
  }
exit:
  free(ginCustomArray);
  return ret;
}

int64_t ncclParamSymGenkEnable();

// One-hop AllReduce for large messages in peer pointer table mode, instead of Ring/Simple.
// 0: off, 1: on, and to test the path for outputs that peers cannot store to: 2: stage all results, 3: on odd ranks only.
NCCL_PARAM(GenkMesh, "GENK_MESH", 1);

bool ncclGenkPeerTableSupported(struct ncclComm* comm) {
#if defined(GENK_PEER_TABLE)
  if (ncclParamSymGenkEnable() == 0 || ncclCuMemEnable()) return false;
  if (comm->nNodes != 1 || comm->nRanks < 2 || comm->nRanks > NCCL_GENK_PEER_TABLE_MAX) return false;
  if (comm->minCompCap < 70 || !comm->isAllDirectP2p) return false;
  struct ncclPeerInfo const* self = comm->peerInfo + comm->rank;
  for (int r = 0; r < comm->nRanks; r++) {
    struct ncclPeerInfo const* peer = comm->peerInfo + r;
    if (peer->hostHash != self->hostHash || peer->pidHash != self->pidHash) return false;
    for (int q = 0; q < r; q++) {
      if (comm->peerInfo[q].cudaDev == peer->cudaDev) return false;
    }
  }
  return true;
#else
  (void)comm;
  return false;
#endif
}

bool ncclGenkMeshSupported(struct ncclComm* comm) {
  return comm->genkPeerTable && comm->nRanks == ncclGenkMeshRanks && ncclParamGenkMesh() != 0;
}

// Every rank of a communicator in peer pointer table mode belongs to this process. The first one about to use GenK sets it
// up for all of them, so that all get it or none does and they keep choosing the same kernels.
struct ncclGenkPeerShared {
  std::mutex mutex;
  bool tried;
  bool ready;
  char* base[NCCL_GENK_PEER_TABLE_MAX]; // one allocation on each rank's GPU
};

ncclResult_t ncclGenkPeerSharedCreate(struct ncclComm* comm) {
  comm->genkPeerShared = new (std::nothrow) ncclGenkPeerShared();
  return comm->genkPeerShared != nullptr ? ncclSuccess : ncclSystemError;
}

static void genkPeerSharedFreeBuffers(struct ncclGenkPeerShared* shared) {
  for (char*& base : shared->base) {
    if (base != nullptr && cudaFree(base) != cudaSuccess) (void)cudaGetLastError();
    base = nullptr;
  }
}

void ncclGenkPeerSharedFree(struct ncclComm* comm) {
  if (comm->genkPeerShared == nullptr) return;
  genkPeerSharedFreeBuffers(comm->genkPeerShared);
  delete comm->genkPeerShared;
  comm->genkPeerShared = nullptr;
}

#if defined(GENK_PEER_TABLE)
// Places the buffers that peers access and returns their size, which has to be the same on all ranks.
static size_t genkPeerTableLayout(struct ncclComm* comm, int* nTreePairs) {
  struct ncclGenkDevComm* genk = &comm->symkState.genkComm;
  int const nChannels = std::min(comm->nChannels, comm->config.maxCTAs);
  // Tree buffers only if a Tree kernel can be chosen: they are about six times those of the Rings.
  ncclSymkKernelMask const treeMask = 1ull << ncclSymkKernelId_AllReduce_Tree_Simple |
                                      1ull << ncclSymkKernelId_AllReduce_Tree_LL |
                                      1ull << ncclSymkKernelId_AllReduce_Tree_LL128;
  *nTreePairs = (ncclGenkEnabledMask(comm) & treeMask) != 0 ?
                  ncclGenkTreePairCount(nChannels, genk->nTreeChannels, genk->nTreeSearchChannels) :
                  0;
  genk->nResourceChannels = nChannels;

  size_t bytes = 0;
  auto add = [&](size_t size) {
    size_t const offset = bytes;
    bytes = alignUp(offset + size, (size_t)4096);
    return (ncclDevResourceHandle)(offset / 128); // as ncclGetResourceBufferOffset()
  };
  genk->connState = add((size_t)(nChannels * ncclGenkRingConnections + *nTreePairs * ncclGenkTreeConnectionsPerPair) *
                        sizeof(ncclFlowConnState));
  genk->ringBuffer = add((size_t)nChannels * ncclGenkRingSimpleChannelSize);
  genk->ringLLBuffer = add((size_t)nChannels * ncclGenkRingLLChannelWireBytes);
  genk->ringLL128Buffer = add((size_t)nChannels * ncclGenkRingLL128ChannelWireBytes);
  genk->meshState = genk->meshBuffer = 0; // offset 0 is connState
  if (ncclGenkMeshSupported(comm)) {
    genk->meshState = add((size_t)nChannels * ncclGenkMeshWarps * sizeof(struct ncclGenkMeshState));
    genk->meshBuffer = add((size_t)nChannels * ncclGenkMeshChannelSize);
  }
  genk->treeBuffer = add((size_t)*nTreePairs * ncclGenkTreeSimplePairSize);
  genk->treeLLBuffer = add((size_t)*nTreePairs * ncclGenkTreeLLPairWireBytes);
  genk->treeLL128Buffer = add((size_t)*nTreePairs * ncclGenkTreeLL128PairWireBytes);
  return bytes;
}

// What only the rank itself reads. It shares the allocation of the buffers, so that nothing is left to allocate later.
struct genkPeerTableLocal {
  struct ncclWindow_vidmem window;
  int peerDelta4G[NCCL_GENK_PEER_TABLE_MAX];
  struct ncclGenkRing rings[MAXCHANNELS];
  struct ncclGenkTree trees[MAXCHANNELS];
};

static cudaError_t genkPeerTableAlloc(struct ncclComm* comm, size_t bytes, char** base) {
  cudaError_t err = cudaSetDevice(comm->cudaDev);
  if (err != cudaSuccess) return err;
  for (int r = 0; r < comm->nRanks; r++) {
    if (r == comm->rank) continue;
    err = cudaDeviceEnablePeerAccess(comm->peerInfo[r].cudaDev, 0);
    if (err == cudaErrorPeerAccessAlreadyEnabled) (void)cudaGetLastError();
    else if (err != cudaSuccess) return err;
  }

  // A side stream, so as not to interfere with graph capture.
  cudaStream_t stream;
  if ((err = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)) != cudaSuccess) return err;
  err = cudaMalloc((void**)base, bytes + sizeof(genkPeerTableLocal));
  if (err == cudaSuccess) {
    // The window only serves as the tag of a resource pointer and to tell that every peer is reachable.
    struct genkPeerTableLocal* local = (struct genkPeerTableLocal*)(*base + bytes);
    struct ncclWindow_vidmem window = {};
    window.lsaRank = window.worldRank = comm->rank;
    window.lsaPeerDelta4G = local->peerDelta4G;
    err = cudaMemsetAsync(*base, 0, bytes + sizeof(*local), stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(&local->window, &window, sizeof(window), cudaMemcpyHostToDevice, stream);
    cudaError_t const syncErr = cudaStreamSynchronize(stream);
    if (err == cudaSuccess) err = syncErr;
  } else {
    *base = nullptr;
  }
  cudaError_t const destroyErr = cudaStreamDestroy(stream);
  return err != cudaSuccess ? err : destroyErr;
}

static bool genkPeerTableSetUp(struct ncclComm* comm0, struct ncclGenkPeerShared* shared) {
  int nTreePairs = 0;
  size_t const bytes = genkPeerTableLayout(comm0, &nTreePairs);
  for (struct ncclComm* comm = comm0->intraNext; comm != nullptr; comm = comm->intraNext) {
    if (genkPeerTableLayout(comm, &nTreePairs) != bytes) {
      INFO(NCCL_INIT, "GenK: ranks %d and %d need buffers of different size, using the other kernels", comm0->rank,
           comm->rank);
      return false;
    }
  }

  for (struct ncclComm* comm = comm0; comm != nullptr; comm = comm->intraNext) {
    cudaError_t const err = genkPeerTableAlloc(comm, bytes, &shared->base[comm->rank]);
    if (err != cudaSuccess) {
      (void)cudaGetLastError();
      ATTN("GenK: no %zu MiB of buffers on GPU %d (%s), all ranks of this communicator use the other kernels",
           (bytes >> 20) + 1, comm->cudaDev, cudaGetErrorString(err));
      genkPeerSharedFreeBuffers(shared);
      return false;
    }
  }

  // The buffers of all ranks are zeroed: publish them.
  for (struct ncclComm* comm = comm0; comm != nullptr; comm = comm->intraNext) {
    struct ncclGenkDevComm* genk = &comm->symkState.genkComm;
    struct genkPeerTableLocal* local = (struct genkPeerTableLocal*)(shared->base[comm->rank] + bytes);
    genk->rings = local->rings;
    genk->trees = local->trees;
    struct ncclDevComm* dev = &genk->devComm;
    *dev = {};
    dev->rank = dev->lsaRank = comm->rank;
    dev->nRanks = dev->lsaSize = comm->nRanks;
    dev->nRanks_rcp32 = dev->lsaSize_rcp32 = nccl::utility::idivRcp32((uint32_t)comm->nRanks);
    dev->resourceWindow = &local->window;
    dev->abortFlag = comm->abortFlagDev;
    for (int r = 0; r < comm->nRanks; r++) dev->genkPeerBase[r] = shared->base[r];
    INFO(NCCL_INIT, "GenK: rank %d: %d channels, %d tree pairs, %zu MiB of buffers, peer pointer table%s", comm->rank,
         genk->nResourceChannels, nTreePairs, bytes >> 20, genk->meshBuffer != 0 ? ", one-hop AllReduce" : "");
  }
  return true;
}
#endif

NCCL_PARAM(GenkWarmUp, "GENK_WARM_UP", 1);

// Runs one of our kernels without any work. If all GPUs of a process are full before the first one runs, its launch fails
// with cudaErrorLaunchOutOfResources, whichever kernel that is. This was seen on V100 with driver 573.96: about 270 MiB free
// on four GPUs together were too little and 512 MiB enough, although the launch takes no memory that CUDA reports. Launches
// of small kernels of other kinds do not help, but after one of ours all others work.
void ncclGenkWarmUp(struct ncclComm* comm) {
#if defined(GENK_PEER_TABLE)
  if (ncclParamGenkWarmUp() == 0) return;
  int const index = ncclGenkGetKernelIndex(ncclSymkKernelId_AllReduce_Ring_Simple, ncclDevSum, ncclFloat32);
  void* const kernel = index >= 0 ? ncclGenkKernelList[index] : nullptr;
  if (kernel == nullptr) return;
  ncclGenkDevWorkArgs4K* launchArgs = (ncclGenkDevWorkArgs4K*)calloc(1, sizeof(ncclGenkDevWorkArgs4K)); // 0 channels
  if (launchArgs == nullptr) return;
  void* args[1] = {launchArgs};
  cudaStream_t stream;
  cudaError_t err = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
  if (err == cudaSuccess) {
    err = cudaLaunchKernel(kernel, dim3(1, 1, 1), dim3(WARP_SIZE, 1, 1), args, 0, stream);
    cudaError_t const syncErr = cudaStreamSynchronize(stream);
    if (err == cudaSuccess) err = syncErr;
    (void)cudaStreamDestroy(stream);
  }
  free(launchArgs);
  if (err != cudaSuccess) {
    // Only a precaution: go on without it.
    (void)cudaGetLastError();
    INFO(NCCL_INIT, "GenK: warm-up launch on GPU %d failed: %s", comm->cudaDev, cudaGetErrorString(err));
  }
#else
  (void)comm;
#endif
}

bool ncclGenkPeerTableReady(struct ncclComm* comm) {
#if defined(GENK_PEER_TABLE)
  if (!comm->genkPeerTable) return false;
  struct ncclGenkPeerShared* shared = comm->intraComm0->genkPeerShared;
  bool ready = false;
  if (shared != nullptr) {
    std::lock_guard<std::mutex> lock(shared->mutex);
    if (!shared->tried) {
      shared->tried = true;
      int device = comm->cudaDev;
      if (cudaGetDevice(&device) != cudaSuccess) (void)cudaGetLastError();
      cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
      bool const modeSet = cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess;
      shared->ready = genkPeerTableSetUp(comm->intraComm0, shared);
      if (modeSet) (void)cudaThreadExchangeStreamCaptureMode(&mode);
      if (cudaSetDevice(device) != cudaSuccess) (void)cudaGetLastError();
    }
    ready = shared->ready;
  }
  if (!ready) {
    comm->genkPeerTable = false;
    comm->genkUnavailable = true;
  }
  return ready;
#else
  (void)comm;
  return false;
#endif
}

ncclResult_t ncclGenkInitStart(struct ncclComm* comm, bool* needGenkDevComm) {
  if (comm->genkPeerTable) {
    // Already set up: ncclTuningCompute() only returns a GenK kernel after ncclGenkPeerTableReady().
    if (!ncclGenkPeerTableReady(comm)) {
      WARN("GenK kernel chosen without buffers");
      return ncclInternalError;
    }
    comm->symkState.genkInitStarted = true;
    return ncclSuccess;
  }
  // Genk has its own device communicator and does not need Symk resources.
  NCCLCHECK(ncclDevrInitOnce(comm));

  struct ncclSymkState* symk = &comm->symkState;
  if (!symk->genkInitStarted) {
    NCCLCHECK(ncclGenkInitDevComm(comm, /*enableGin=*/comm->nNodes > 1, needGenkDevComm));
    symk->genkInitStarted = true;
  }
  return ncclSuccess;
}

ncclResult_t ncclGenkInitEnd(struct ncclComm* comm) {
  bool enableGin = (comm->nNodes > 1);

  struct ncclSymkState* symk = &comm->symkState;

  if (symk->genkInitStarted && !symk->genkInitialized) {
    struct ncclGenkDevComm* genk = &symk->genkComm;

    genk->workStarted = comm->profiler.symWorkStarted;
    genk->workCompleted = comm->profiler.symWorkCompleted;
    genk->workPhases = comm->profiler.symWorkPhases;

    genk->nRingChannels_rcp32 = genk->nRingChannels > 0 ? nccl::utility::idivRcp32((uint32_t)genk->nRingChannels) : 0;
    genk->nTreeChannels_rcp32 = genk->nTreeChannels > 0 ? nccl::utility::idivRcp32((uint32_t)genk->nTreeChannels) : 0;
    genk->nTreeSearchChannels_rcp32 =
      genk->nTreeSearchChannels > 0 ? nccl::utility::idivRcp32((uint32_t)genk->nTreeSearchChannels) : 0;
    genk->nRanks_rcp64 = genk->devComm.nRanks > 0 ? nccl::utility::idivRcp64((uint64_t)genk->devComm.nRanks) : 0;

    NCCLCHECK(ncclGenkInitRingTopology(comm));
    NCCLCHECK(ncclGenkInitTreeTopology(comm));

#if !defined(NCCL_OS_WINDOWS)
    if (enableGin) {
      genk->ginSignal0 = symk->genkGinFlow.signal0;
      genk->ginFlowBuffer = symk->genkGinFlow.bufHandle;
    }
#endif
    symk->genkInitialized = true;
  }
  return ncclSuccess;
}
