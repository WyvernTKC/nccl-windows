# NCCL

Optimized primitives for inter-GPU communication.

This repository is NVIDIA NCCL 2.33.2-1 from NVIDIA's `staging` branch (commit c444fc0a, not a tagged release) with patches for Windows and for V100 GPUs. It runs GenK, NCCL 2.33's generated kernels, on V100 and on Windows, and adds a faster AllReduce for four GPUs that are all linked to each other by NVLink. The earlier version, a smaller patch set on the released NCCL 2.32.3, is commit [48766867](https://github.com/WyvernTKC/nccl-windows/tree/48766867). See [Build on Windows](#build-on-windows).

## Introduction

NCCL (pronounced "Nickel") is a stand-alone library of standard communication routines for GPUs, implementing all-reduce, all-gather, reduce, broadcast, reduce-scatter, as well as any send/receive based communication pattern. It has been optimized to achieve high bandwidth on platforms using PCIe, NVLink, NVswitch, as well as networking using InfiniBand Verbs or TCP/IP sockets. NCCL supports an arbitrary number of GPUs installed in a single node or across multiple nodes, and can be used in either single- or multi-process (e.g., MPI) applications.

For more information on NCCL usage, please refer to the [NCCL documentation](https://docs.nvidia.com/deeplearning/nccl/user-guide/index.html).

## Build

Note: the official and tested builds of NCCL can be downloaded from: https://developer.nvidia.com/nccl. You can skip the following build steps if you choose to use the official builds.

To build the library :

```shell
$ cd nccl
$ make -j src.build
```

If CUDA is not installed in the default /usr/local/cuda path, you can define the CUDA path with :

```shell
$ make src.build CUDA_HOME=<path to cuda install>
```

NCCL will be compiled and installed in `build/` unless `BUILDDIR` is set.

By default, NCCL is compiled for all supported architectures. To accelerate the compilation and reduce the binary size, consider redefining `NVCC_GENCODE` (defined in `makefiles/common.mk`) to only include the architecture of the target platform :
```shell
$ make -j src.build NVCC_GENCODE="-gencode=arch=compute_90,code=sm_90"
```

## Build on Windows

Requirements:

- Visual Studio 2022 with the C++ x64 build tools (the free Build Tools edition is enough)
- CUDA Toolkit 12.x. Volta (V100) and older GPUs need 12.x, because CUDA 13 cannot target them.
- CMake 3.25 or newer, Ninja, and Python 3

From `cmd.exe`, in the repository root:

```bat
"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvarsall.bat" x64
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70 -DSYM_GENK=ON
cmake --build build --parallel 16
```

Change the `vcvarsall.bat` path to match your Visual Studio edition. Set `CMAKE_CUDA_ARCHITECTURES` to the compute capability of your GPUs, separated by semicolons (for example `70;86`). `SYM_GENK=ON` is needed: NVIDIA's default on Windows is off.

The build makes `build\bin\nccl64_2.dll` and `build\lib\nccl.lib`. In this version the DLL has this name. For an application that was built against an older NCCL and loads `nccl.dll`, copy it under that name. That was tested with an application built against 2.32.3.

### Changes from NVIDIA NCCL 2.33.2-1

- **GenK runs on V100 and on Windows.** NVIDIA enables it from Hopper on and needs symmetric memory, which Windows and V100 drivers in TCC mode do not offer. Here the GPUs exchange plain buffer addresses instead. This works when one process drives all the GPUs (2 to 8, each able to reach every other one). With one process per GPU, NCCL uses its older kernels as before.
- **One-hop AllReduce.** From 1.25 MiB up on exactly 4 GPUs, every GPU sends each peer the quarter that this peer adds up and gets the sums back: 2 dependent steps instead of the ring's 6.
- **Less CPU time per call.** The algorithm choice is remembered per request instead of running the cost model for every call (about 60 to 32 µs per 4-GPU AllReduce).
- **Full GPUs.** GenK needs 132 MiB per GPU at 12 channels and 198 MiB at 18, allocated at its first use. If a GPU does not have that much free, all GPUs use the older kernels for that communicator. NCCL also runs one empty kernel while it creates a communicator, because the first kernel launch of a process failed when all GPUs were nearly full.
- **Builds with CUDA 12.x.** Two `static_assert`s used a form that needs C++17.
- **No oversleeping on Windows.** NCCL's async job waits asked for a 1 µs sleep, which Windows rounds up to 1-16 ms. They now yield for the first 50 ms of a wait before falling back to sleeping.
- **Broadcast stays on LL128 for mid-size messages on Volta NVLink**, where it is faster than the Simple protocol up to about 128 MB.

AllReduce of 32-bit floats on 4x V100, in µs per call. The 2.32.3 column is our earlier version at its default of 12 channels, the other one is this version with 18:

| Size | 2.32.3 | this version |
|---|---|---|
| 1 MB | 50 | 31 |
| 2 MB | 75 | 43 |
| 4 MB | 101 | 71 |
| 8 MB | 151 | 118 |
| 16 MB | 268 | 213 |
| 32 MB | 473 | 401 |
| 64 MB | 874 | 779 |

### Settings

- `NCCL_MIN_NCHANNELS=18` and `NCCL_MAX_NCHANNELS=18`: 3 channels per NVLink instead of 2. Recommended on 4x V100; costs more GPU memory.
- `NCCL_SYM_GENK_ENABLE=0`: use the older kernels only.
- `NCCL_GENK_MESH=0`: use GenK's ring instead of the one-hop AllReduce.
- `NCCL_GENK_WARM_UP=0`: no empty kernel launch at start-up.

### Tested configuration

- Windows Server 2022, Visual Studio 2022 Build Tools, CUDA 12.9, driver 573.96
- 4x Tesla V100-SXM2 connected by NVLink (full mesh), in TCC mode. WDDM mode, other GPUs and Linux are untested.
- One process that drives all 4 GPUs, from one thread or one thread per GPU, 12 and 18 channels, 1 and 2 communicators: 8 configurations of 3980 collectives with every result checked.
- 72 runs with 4 to 210 MiB of free memory per GPU before the first collective.

### Windows notes

- Without an RDMA network adapter, NCCL logs `Failed to initialize NET plugin NetworkDirect` and falls back to TCP sockets. This is expected. GPUs in the same machine talk over NVLink or PCIe, not the network.
- Send and Recv allocate their buffers at first use and still fail on a full GPU.

## Install

To install NCCL on the system, create a package then install it as root.

Debian/Ubuntu :
```shell
$ # Install tools to create debian packages
$ sudo apt install build-essential devscripts debhelper fakeroot
$ # Build NCCL deb package
$ make pkg.debian.build
$ ls build/pkg/deb/
```

RedHat/CentOS :
```shell
$ # Install tools to create rpm packages
$ sudo yum install rpm-build rpmdevtools
$ # Build NCCL rpm package
$ make pkg.redhat.build
$ ls build/pkg/rpm/
```

OS-agnostic tarball :
```shell
$ make pkg.txz.build
$ ls build/pkg/txz/
```

Python wheel :
```shell
$ # Install uv to create the Python wheel (uv manages Python deps in a venv)
$ # See: https://docs.astral.sh/uv/getting-started/installation/
$ curl -LsSf https://astral.sh/uv/install.sh | sh
$ # Build NCCL Python wheel (this also builds the .txz archive as an intermediate)
$ make pkg.python_wheel.build
$ ls build/pkg/python_wheel/
```

## Tests

Tests for NCCL are maintained separately at https://github.com/nvidia/nccl-tests.

```shell
$ git clone https://github.com/NVIDIA/nccl-tests.git
$ cd nccl-tests
$ make
$ ./build/all_reduce_perf -b 8 -e 256M -f 2 -g <ngpus>
```

## Copyright

All source code and accompanying documentation is copyright (c) 2015-2026, NVIDIA CORPORATION. All rights reserved.
