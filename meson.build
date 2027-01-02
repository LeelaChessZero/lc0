# This file is part of Leela Chess Zero.
# Copyright (C) 2018-2022 The LCZero Authors
#
# Leela Chess is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# Leela Chess is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with Leela Chess.  If not, see <http://www.gnu.org/licenses/>.

project('lc0', 'cpp',
        default_options : ['cpp_std=c++20', 'b_ndebug=if-release', 'warning_level=3', 'b_lto=true', 'b_vscrt=mt'],
        meson_version: '>=0.61')

fs = import('fs')

cc = meson.get_compiler('cpp')

if cc.get_id() == 'clang'
  # Thread safety annotation
  add_project_arguments('-Wthread-safety', language : 'cpp')
endif
if cc.get_id() != 'msvc'
  if get_option('buildtype') == 'release'
     if get_option('native_arch')
       add_project_arguments(cc.get_supported_arguments(['-march=native']), language : 'cpp')
     endif
  endif
endif
if cc.get_id() == 'msvc'
  # Silence some zlib warnings.
  add_global_arguments('/wd4131', '/wd4267', '/wd4127', '/wd4244', '/wd4245', language : 'c')
endif
if host_machine.system() == 'windows'
  add_project_arguments('-DNOMINMAX', language : 'cpp')
  add_project_arguments(cc.get_supported_arguments(['/source-charset:utf-8']), language : 'cpp')
endif
if ['arm', 'aarch64'].contains(host_machine.cpu_family())
  if get_option('neon')
    add_project_arguments(cc.get_supported_arguments(['-mfpu=neon']), language : 'cpp')
    add_project_link_arguments(cc.get_supported_arguments(['-mfpu=neon']), language : 'cpp')
  endif
endif

# Files to compile.
deps = []
common_files = []
files = []
includes = []
has_backends = false

# Third party files.
includes += include_directories('third_party', is_system: true)

# Compiling protobufs.
compile_proto = find_program('scripts/compile_proto.py')
gen = generator(compile_proto, output: ['@BASENAME@.pb.h'],
  arguments : [
    '--proto_path=@CURRENT_SOURCE_DIR@',
    '--cpp_out=@BUILD_DIR@',
    '@INPUT@'])

pb_files = [
  'src/utils/protomessage.cc',
  gen.process('proto/net.proto', preserve_path_from : meson.current_source_dir())
]
common_files += pb_files

# Extract git short revision.
short_rev = 'unknown'
git = find_program('git', required: false)
if git.found()
  r = run_command(git, 'rev-parse', '--short', 'HEAD', check : false)
  if r.returncode() == 0
    # Now let's check if the working directory is clean.
    if run_command(git, 'diff-index', '--quiet', 'HEAD', check : false).returncode() == 0
      short_rev = r.stdout().strip()
      if run_command(git, 'describe', '--exact-match', '--tags', check : false).returncode() == 0
        short_rev = ''
      endif
    else
      short_rev = 'dirty'
      warning('Cannot extract valid git short revision from dirty working directory.')
    endif
  else
    warning('Failed to parse short revision. Use git clone instead of downloading the archive from GitHub.')
  endif
endif

# Construct build identifier.
build_identifier = ''
if short_rev != ''
  build_identifier = 'git.' + short_rev
  message('Using build identifier "' + build_identifier + '".')
endif

conf_data = configuration_data()
conf_data.set_quoted('BUILD_IDENTIFIER', build_identifier)
configure_file(output: 'build_id.h', configuration: conf_data)

# Some malloc libraries require to be linked first.
if get_option('malloc') == 'mimalloc' and cc.get_id() == 'msvc'
  if get_option('b_vscrt') != 'md' and get_option('b_vscrt') != 'mdd'
    error('You need -Db_vscrt=md (or mdd)')
  endif
  add_project_link_arguments('/INCLUDE:mi_version', language : 'cpp')
  deps += cc.find_library('mimalloc-override', dirs: get_option('mimalloc_libdir'), required: true)
elif get_option('malloc') != ''
  deps += cc.find_library(get_option('malloc'), required: true)
endif

# ONNX, HLO, and neural executable protobufs.
onnx_pb = gen.process('proto/onnx.proto',
  preserve_path_from : meson.current_source_dir())
files += onnx_pb

files += gen.process('proto/hlo.proto',
  preserve_path_from : meson.current_source_dir())

if get_option('lc0ex-runtime')
  files += gen.process('proto/lc0ex.proto',
    preserve_path_from : meson.current_source_dir())
  files += gen.process('proto/lc0ex_metadata.proto',
    preserve_path_from : meson.current_source_dir())

  cu_driver = cc.find_library('cuda', dirs: get_option('cudnn_libdirs'),
                              required: true)
  deps += cu_driver

  foreach d : get_option('cudnn_include')
    if fs.is_dir(d)
      includes += include_directories(d, is_system: true)
    endif
  endforeach

  files += 'src/neural/backends/lc0ex-cuda/runtime/lc0ex_cuda.cc'
  files += 'src/neural/backends/lc0ex-cuda/network_lc0ex_cuda.cc'
  has_backends = true
endif

#############################################################################
## Main files
#############################################################################
common_files += [
  'src/chess/board.cc',
  'src/chess/gamestate.cc',
  'src/chess/position.cc',
  'src/chess/uciloop.cc',
  'src/neural/backend.cc',
  'src/neural/batchsplit.cc',
  'src/neural/decoder.cc',
  'src/neural/encoder.cc',
  'src/neural/factory.cc',
  'src/neural/loader.cc',
  'src/neural/register.cc',
  'src/neural/shared_params.cc',
  'src/neural/wrapper.cc',
  'src/search/classic/node.cc',
  'src/syzygy/syzygy.cc',
  'src/trainingdata/reader.cc',
  'src/trainingdata/trainingdata.cc',
  'src/trainingdata/writer.cc',
  'src/utils/commandline.cc',
  'src/utils/configfile.cc',
  'src/utils/esc_codes.cc',
  'src/utils/files.cc',
  'src/utils/logging.cc',
  'src/utils/optionsdict.cc',
  'src/utils/optionsparser.cc',
  'src/utils/random.cc',
  'src/utils/string.cc',
  'src/version.cc',
]

files += [
  'src/engine_loop.cc',
  'src/engine.cc',
  'src/neural/backends/network_check.cc',
  'src/neural/backends/network_demux.cc',
  'src/neural/backends/network_mux.cc',
  'src/neural/backends/network_random.cc',
  'src/neural/backends/network_record.cc',
  'src/neural/backends/network_rr.cc',
  'src/neural/backends/network_trivial.cc',
  'src/neural/memcache.cc',
  'src/neural/network_legacy.cc',
  'src/neural/onnx/adapters.cc',
  'src/neural/onnx/builder.cc',
  'src/neural/onnx/converter.cc',
  'src/neural/xla/hlo_builder.cc',
  'src/neural/xla/onnx2hlo.cc',
  'src/neural/xla/print_hlo.cc',
  'src/neural/xla/xla_tensor.cc',
  'src/search/classic/params.cc',
  'src/search/classic/search.cc',
  'src/search/classic/stoppers/adaptive.cc',
  'src/search/classic/stoppers/alphazero.cc',
  'src/search/classic/stoppers/common.cc',
  'src/search/classic/stoppers/factory.cc',
  'src/search/classic/stoppers/legacy.cc',
  'src/search/classic/stoppers/simple.cc',
  'src/search/classic/stoppers/smooth.cc',
  'src/search/classic/stoppers/stoppers.cc',
  'src/search/classic/stoppers/timemgr.cc',
  'src/search/classic/wrapper.cc',
  'src/search/register.cc',
  'src/selfplay/game.cc',
  'src/selfplay/loop.cc',
  'src/selfplay/multigame.cc',
  'src/selfplay/tournament.cc',
  'src/tools/backendbench.cc',
  'src/tools/benchmark.cc',
  'src/tools/describenet.cc',
  'src/tools/leela2onnx.cc',
  'src/tools/onnx2leela.cc',
  'src/utils/histogram.cc',
  'src/utils/numa.cc',
  'src/utils/weights_adapter.cc',
]

files += [
  'src/search/instamove/instamove.cc',
]

includes += include_directories('src')

deps += dependency('absl_flat_hash_map', 'absl', modules:['absl::flat_hash_map'],
                   include_type: 'system', version: '>=20220623',
                   fallback: ['abseil-cpp', 'absl_container_dep'],
                   default_options : ['warning_level=0', 'cpp_std=c++20'])

deps += dependency('threads')

#############################################################################
## Platform specific files
############################################################################
if host_machine.system() == 'windows'
  common_files += 'src/utils/filesystem.win32.cc'
else
  common_files += 'src/utils/filesystem.posix.cc'
endif

#############################################################################
## DAG CLASSIC SEARCH
#############################################################################
if get_option('dag_classic')
  files += [
    'src/search/dag_classic/node.cc',
    'src/search/dag_classic/params.cc',
    'src/search/dag_classic/search.cc',
    'src/search/dag_classic/wrapper.cc',
  ]
endif

#############################################################################
## BACKENDS
#############################################################################

if get_option('build_backends')
  ## ~~~~~~~~~~
  ## Tensorflow
  ## ~~~~~~~~~~
  tf_dl_lib = cc.find_library('dl', required: false)
  # We had `is_system: true` to reduce warnings, but meson > 0.56.0 breaks.
  tf_tensorflow_cc_lib = dependency('tensorflow_cc', required: false)
  if get_option('tensorflow') and tf_dl_lib.found() and tf_tensorflow_cc_lib.found()
    deps += [tf_dl_lib, tf_tensorflow_cc_lib]
    files += 'src/neural/backends/network_tf_cc.cc'
    has_backends = true
  endif

  ## ~~~~~
  ## Blas
  ## ~~~~~

  shared_files = []

  accelerate_lib = dependency('Accelerate', required: false)

  mkl_libdirs = get_option('mkl_libdirs')
  mkl_lib = cc.find_library('mkl_rt', dirs: mkl_libdirs, required: false)
  if not mkl_lib.found()
    mkl_lib = cc.find_library('mklml', dirs: mkl_libdirs, required: false)
  endif

  dnnl_libdirs = [get_option('dnnl_dir') + '/lib64', get_option('dnnl_dir') + '/lib']
  dnnl_lib = cc.find_library('dnnl', dirs: dnnl_libdirs, required: false)

  openblas_libdirs = get_option('openblas_libdirs')
  openblas_lib = cc.find_library('openblas.dll', dirs: openblas_libdirs, required: false)
  if not openblas_lib.found()
    openblas_lib = cc.find_library('openblas', dirs: openblas_libdirs, required: false)
  endif

  if get_option('blas')
    if get_option('mkl') and mkl_lib.found()
      mkl_inc = get_option('mkl_include')
      if fs.is_dir(mkl_inc)
        includes += include_directories(mkl_inc)
      endif
      cc.has_header('mkl.h', required: true, include_directories: includes)
      add_project_arguments(['-DUSE_MKL', '-DUSE_BLAS'], language : 'cpp')
      deps += [ mkl_lib ]

    elif get_option('dnnl') and dnnl_lib.found()
      add_project_arguments(['-DUSE_DNNL', '-DUSE_BLAS'], language : 'cpp')
      includes += include_directories(get_option('dnnl_dir') + '/include')
      deps += [ dnnl_lib, dependency('openmp', required:true) ]

    elif get_option('accelerate') and accelerate_lib.found()
      deps += [ accelerate_lib ]
      add_project_arguments('-DUSE_BLAS', language : 'cpp')

    elif get_option('openblas') and openblas_lib.found()
      add_project_arguments(['-DUSE_OPENBLAS', '-DUSE_BLAS'], language : 'cpp')

      required_openblas_header = 'openblas_config.h'
      if not cc.has_header(required_openblas_header)
        openblas_headers_found = false

        # add the first valid include directory
        foreach d : get_option('openblas_include')
          if not openblas_headers_found and cc.has_header(required_openblas_header, args: '-I' + d)
            includes += include_directories(d)
            openblas_headers_found = true
          endif
        endforeach

        if not openblas_headers_found
          error('Failed to detect OpenBLAS headers. Did you install libopenblas-dev?')
        endif
      endif

      deps += [ openblas_lib ]

    endif

    eigen_dep = dependency('eigen3')
    # Check for needed header, bad dependency seen in the widl.
    if eigen_dep.found() and cc.has_header('Eigen/Core', dependencies: eigen_dep)
      deps += eigen_dep.as_system()
    else
      deps += subproject('eigen').get_variable('eigen_dep').as_system()
    endif

    ispc = find_program('ispc', required: false)
    ispc_arch = 'x86-64'
    ispc_extra_args = []
    if get_option('ispc') and ispc.found()
      ispc_native_only = get_option('ispc_native_only') and not meson.is_cross_build()  
      if host_machine.system() == 'windows'
        outputnames = [ '@BASENAME@.obj']
        if not ispc_native_only
          outputnames += ['@BASENAME@_sse2.obj', '@BASENAME@_sse4.obj',
                          '@BASENAME@_avx.obj', '@BASENAME@_avx2.obj',
                          '@BASENAME@_avx512skx.obj' ]
        endif
      else
        ispc_extra_args += ['--pic']
        outputnames = [ '@BASENAME@.o']
        if not ispc_native_only
          outputnames += ['@BASENAME@_sse2.o', '@BASENAME@_sse4.o',
                          '@BASENAME@_avx.o', '@BASENAME@_avx2.o',
                          '@BASENAME@_avx512skx.o' ]
        endif
      endif
      ispc_target = 'sse2-i32x8,sse4-i32x8,avx1-i32x8,avx2-i32x8,avx512skx-i32x16'

      if host_machine.system() == 'android'
        ispc_extra_args += ['--target-os=android']
      endif

      if ['arm', 'aarch64'].contains(host_machine.cpu_family())
        outputnames = [ '@BASENAME@.o']
        if host_machine.cpu_family() == 'aarch64'
          ispc_target = 'neon-i32x8'
          ispc_arch = 'aarch64'
        else
          ispc_target = 'neon-i32x4'
          ispc_arch = 'arm'
        endif
      endif

      if ispc_native_only
        ispc_target = 'host'
      endif

      iscp_gen = generator(ispc,
        output: [ '@BASENAME@_ispc.h', outputnames ],
        arguments: [ '-O2', '--wno-perf', '--arch=' + ispc_arch,
                     '--target=' + ispc_target,
                     '@INPUT@', '-o', '@OUTPUT1@' ,'-h', '@OUTPUT0@' ]
                     + ispc_extra_args
      )
    endif

    blas_files = [
    'src/neural/backends/blas/convolution1.cc',
    'src/neural/backends/blas/fully_connected_layer.cc',
    'src/neural/backends/blas/se_unit.cc',
    'src/neural/backends/blas/network_blas.cc',
    'src/neural/backends/blas/winograd_convolution3.cc'
    ]

    shared_files = [
    'src/neural/backends/shared/activation.cc',
    'src/neural/backends/shared/winograd_filter.cc',
    ]

    files += blas_files
    has_backends = true

    if get_option('ispc') and ispc.found()
      files += iscp_gen.process('src/neural/backends/blas/winograd_transform.ispc')
      files += iscp_gen.process('src/neural/backends/blas/layer_norm.ispc')
      files += iscp_gen.process('src/neural/backends/shared/activation.ispc')
      add_project_arguments('-DUSE_ISPC', language : 'cpp')
    endif

  endif


  ## ~~~~~
  ## OpenCL
  ## ~~~~~

  has_opencl = false

  opencl_libdirs = get_option('opencl_libdirs')
  opencl_lib=cc.find_library('OpenCL', dirs: opencl_libdirs, required: false)

  opencl_framework=dependency('OpenCL', method: 'extraframework', required: false)
  if opencl_framework.found()
      opencl_dep = [ opencl_framework ]
      has_opencl = true

  elif opencl_lib.found() and cc.has_header('CL/opencl.h', args: '-I' + get_option('opencl_include'))
      opencl_dep = [ opencl_lib ]
      has_opencl = true

  endif

  if get_option('opencl') and has_opencl

    opencl_files = [
      'src/neural/backends/opencl/network_opencl.cc',
      'src/neural/backends/opencl/OpenCL.cc',
      'src/neural/backends/opencl/OpenCLTuner.cc',
      'src/neural/backends/opencl/OpenCLBuffers.cc',
    ]

    shared_files = [
    'src/neural/backends/shared/activation.cc',
    'src/neural/backends/shared/winograd_filter.cc',
    ]

    if not opencl_framework.found()
      includes += include_directories(get_option('opencl_include'))
    endif
    deps += opencl_dep
    files += opencl_files
    has_backends = true

  endif

  files += shared_files

  ## ~~~~~
  ## cuDNN
  ## ~~~~~
  cudnn_libdirs = get_option('cudnn_libdirs')
  nvcc_paths = []
  foreach p : cudnn_libdirs
    nvcc_paths += fs.parent(p) + '/bin/nvcc'
  endforeach
  nvcc_paths += ['nvcc', '/usr/local/cuda/bin/nvcc', '/opt/cuda/bin/nvcc']
  message('Looking for nvcc in: ' + ', '.join(nvcc_paths))
  cu_blas = cc.find_library('cublas', dirs: cudnn_libdirs, required: false)
  cu_dnn = cc.find_library('cudnn', dirs: cudnn_libdirs, required: false)
  cu_dart = cc.find_library('cudart', dirs: cudnn_libdirs, required: false)
  nvcc = find_program(nvcc_paths,
                      required: false)
  nvcc_ok = false
  if get_option('nvcc') and nvcc.found()

    cuda_includes = []
    cuda_cxxargs = []
    foreach d : get_option('cudnn_include')
      if fs.is_dir(d)
        cuda_includes += include_directories(d, is_system: true)
      endif
    endforeach
    nvcc_io_arguments = ['-c', '@INPUT@', '-o', '@OUTPUT@']
    nvcc_arguments = ['-I', meson.current_source_dir() + '/src']
    nvcc_help = run_command(nvcc, '-h', check : false).stdout()
    if host_machine.system() == 'windows'
      if get_option('b_vscrt') == 'mt'
        nvcc_arguments += ['-Xcompiler', '-MT']
      elif get_option('b_vscrt') == 'mtd'
        nvcc_arguments += ['-Xcompiler', '-MTd']
      elif get_option('b_vscrt') == 'mdd' or (get_option('b_vscrt') == 'from_buildtype' and get_option('buildtype') == 'debug')
        nvcc_arguments += ['-Xcompiler', '-MDd']
      elif get_option('b_vscrt') != 'none'
        nvcc_arguments += ['-Xcompiler', '-MD']
      endif
    else
      nvcc_arguments += ['-Xcompiler', '-fPIC']
      if get_option('debug')
        nvcc_arguments += ['-g']
      endif
    endif
    if get_option('nvcc_ccbin') != ''
      nvcc_arguments += ['-ccbin=' + get_option('nvcc_ccbin')]
    endif
    cuda_cc = get_option('cc_cuda') # Unfortunately option cuda_cc is reserved.
    nvcc_extra_args = []
    if cuda_cc != ''
      nvcc_extra_args = ['-arch=compute_' + cuda_cc, '-code=sm_' + cuda_cc]
    elif get_option('native_cuda') and nvcc_help.contains('-arch=native')
      nvcc_extra_args = ['-arch=native']
    elif nvcc_help.contains('-arch=all-major')
      nvcc_extra_args = ['-arch=all-major', '-Wno-deprecated-gpu-targets']
    else
      nvcc_extra_args = ['-Wno-deprecated-gpu-targets']
      # Fallback for cuda versions without -arch=all-major.
      foreach x : ['35', '50', '60', '70', '80']
        if nvcc_help.contains('sm_' + x)
          nvcc_extra_args += '-gencode=arch=compute_' + x + ',code=sm_' + x
        endif
      endforeach
      # For forward compatibility.
      if nvcc_help.contains('sm_80') # Cuda 11+
        nvcc_extra_args += '-gencode=arch=compute_80,code=compute_80'
      elif nvcc_help.contains('sm_75') # Cuda 10+
        nvcc_extra_args += '-gencode=arch=compute_75,code=compute_75'
      endif
    endif
    foreach x : get_option('cudnn_include')
      nvcc_arguments += ['-I', x]
    endforeach
    if host_machine.system() == 'windows'
      outputname = '@BASENAME@.obj'
    else
      outputname = '@BASENAME@.o'
    endif
    nvcc_ok = true

    nvcc_stdversion_list = [20, 17, 14]
    flag_not_supported = 'flag is not supported with the configured host compiler'
    nvcc_stdversion = 14
    foreach v : nvcc_stdversion_list
      s = '--std=c++' + v.to_string()
      nvcc_status = run_command(nvcc, '--dryrun', s, nvcc_extra_args, nvcc_arguments, 'foo.cu', check : false)
      if host_machine.system() == 'windows'
        nvcc_dryrun = nvcc_status.stdout()
      else
        nvcc_dryrun = nvcc_status.stderr()
      endif
      if nvcc_status.returncode() != 0 or nvcc_dryrun.contains(flag_not_supported)
        continue
      endif
      nvcc_arguments += [s]
      nvcc_stdversion = v
      break
    endforeach
    message('Detected NVCC C++ standard support: ' + nvcc_stdversion.to_string())

    max_cuda = 0
    nvcc_status = run_command(nvcc, '--dryrun', nvcc_extra_args, nvcc_arguments, 'foo.cu', check : false)
    if host_machine.system() == 'windows'
      nvcc_dryrun = nvcc_status.stdout()
    else
      nvcc_dryrun = nvcc_status.stderr()
    endif
    foreach x : nvcc_dryrun.split()
      if x.contains('__CUDA_ARCH__=')
        arch = x.split('=')[1].to_int()
        if arch > max_cuda
          max_cuda = arch
        endif
      endif
    endforeach
    message('Detected maximum CUDA architecture: ' + max_cuda.to_string())
  endif
  if (get_option('cudnn') or get_option('plain_cuda')) and cu_dart.found() and cu_blas.found() and nvcc_ok
    cuda_deps = [cu_blas, cu_dart]
    cuda_files = ['src/neural/backends/cuda/layers.cc']
    if get_option('cudnn') and cu_dnn.found()
      cuda_deps += cu_dnn
      cuda_files += 'src/neural/backends/cuda/network_cudnn.cc'
      cuda_files += 'src/neural/backends/cuda/network_cuda.cc' # To support newer nets.
      cuda_cxxargs += '-DUSE_CUDNN'
    elif get_option('plain_cuda')
      cuda_files += 'src/neural/backends/cuda/network_cuda.cc'
    endif

    if get_option('cutlass') and max_cuda >= 800 and nvcc_stdversion >= 17
      message('Building with CUTLASS support')
      cuda_cxxargs += '-DUSE_CUTLASS'
      nvcc_arguments += ['-DUSE_CUTLASS']
      if get_option('cutlass_include') != ''
        nvcc_arguments += ['-I', get_option('cutlass_include')]
      else
        nvcc_arguments += ['-I', subproject('cutlass').get_variable('include_directory')]
      endif
      nvcc_arguments += ['-isystem=@CURRENT_SOURCE_DIR@/third_party']
      cuda_files += custom_target('cuda cutlass code',
        input : 'src/neural/backends/cuda/cutlass_kernels.cu',
        output : outputname,
        command : [nvcc, nvcc_extra_args, nvcc_arguments, nvcc_io_arguments]
      )
    endif

    cuda_files += custom_target('cuda fp32 code',
      input : 'src/neural/backends/cuda/common_kernels.cu',
      output : outputname,
      depend_files: ['src/neural/backends/cuda/winograd_helper.inc', 'src/neural/backends/cuda/bt6_board.cuh'],
      command : [nvcc, nvcc_extra_args, nvcc_arguments, nvcc_io_arguments]
    )

    cuda_files += custom_target('cuda fp16 code',
      input : 'src/neural/backends/cuda/fp16_kernels.cu',
      output : outputname,
      depend_files: ['src/neural/backends/cuda/winograd_helper.inc', 'src/neural/backends/cuda/bt6_board.cuh'],
      command : [nvcc, nvcc_extra_args, nvcc_arguments, nvcc_io_arguments]
    )

    # The kernels of int8=true need sm_75 and CUDA 12, the first with sm_90a. A
    # build for several targets has a list of its own for them: the major targets
    # can lack sm_75, and an RTX 4090 is 10% faster with sm_89 than sm_80 code.
    if max_cuda >= 750 and nvcc_stdversion >= 17 and nvcc_help.contains('sm_90a')
      message('Building with CUDA INT8 support')
      cuda_cxxargs += '-DUSE_CUDA_INT8'
      nvcc_int8_args = nvcc_extra_args
      if cuda_cc == '' and not nvcc_extra_args.contains('-arch=native')
        nvcc_int8_args = ['-Wno-deprecated-gpu-targets', '-gencode=arch=compute_80,code=compute_80']
        foreach x : ['75', '80', '86', '89', '90', '100', '120']
          if nvcc_help.contains('sm_' + x)
            nvcc_int8_args += '-gencode=arch=compute_' + x + ',code=sm_' + x
          endif
        endforeach
      endif
      cuda_files += ['src/neural/backends/cuda/int8_layers.cc', 'src/neural/backends/cuda/int8_bt6_layers.cc']
      int8_depend_files = []
      foreach f : ['int8.h', 'int8_attention.cuh', 'int8_gemm.cuh', 'int8_launch.cuh', 'int8_bt6.h', 'int8_bt6.cuh', 'int8_bt6_edge.cuh', 'int8_bt6_gemm.cuh', 'int8_bt6_math.cuh', 'fp4_bt6.h', 'fp4_file.h', 'fp4_math.cuh', 'fp16_tiles.cuh', 'bt6_board.cuh', 'bt6_inputs.h', 'bt6_outputs.h', 'winograd_helper.inc']
        int8_depend_files += 'src/neural/backends/cuda/' + f
      endforeach
      cuda_files += custom_target('cuda int8 bt6 code',
        input : 'src/neural/backends/cuda/int8_bt6_kernels.cu',
        output : outputname,
        depend_files: int8_depend_files,
        command : [nvcc, nvcc_int8_args, nvcc_arguments, nvcc_io_arguments]
      )
      cuda_files += custom_target('cuda int8 code',
        input : 'src/neural/backends/cuda/int8_kernels.cu',
        output : outputname,
        depend_files: int8_depend_files,
        command : [nvcc, nvcc_int8_args, nvcc_arguments, nvcc_io_arguments]
      )
      # nvfp4_file: BT6 with 4-bit products, for compute capability 12.0 alone.
      if nvcc_help.contains('sm_120a') and (cuda_cc == '' or cuda_cc.startswith('120'))
        cuda_cxxargs += '-DUSE_CUDA_NVFP4'
        cuda_files += ['src/neural/backends/cuda/network_bt6.cc', 'src/neural/backends/cuda/fp4_file.cc', 'src/neural/backends/cuda/bt6_inputs_layers.cc', 'src/neural/backends/cuda/bt6_blocks_layers.cc', 'src/neural/backends/cuda/bt6_outputs_layers.cc']
        foreach f : ['bt6_inputs', 'fp4_bt6_kernels', 'bt6_outputs']
          cuda_files += custom_target('cuda ' + f + ' code',
            input : 'src/neural/backends/cuda/' + f + '.cu',
            output : outputname,
            depend_files: int8_depend_files,
            command : [nvcc, '-gencode=arch=compute_120a,code=sm_120a', nvcc_arguments, nvcc_io_arguments]
          )
        endforeach
      endif
    endif
    has_backends = true
  endif

  ## ~~~~~~~~~~~~~~~~~
  ## CoreX (ivcore11)
  ## ~~~~~~~~~~~~~~~~~
  # Iluvatar CoreX ships no nvcc; its CUDA frontend is clang++ (-x ivcore).
  # A single fixed target needs no arch/std probing, so this block is
  # self-contained and independent of the nvcc logic above.
  if get_option('corex')
    if get_option('nvcc')
      error('The corex (Iluvatar CoreX) and nvcc CUDA backends are mutually ' +
            'exclusive; build the CoreX backend with -Dcorex=true -Dnvcc=false.')
    endif
    corex_root = get_option('corex_root')
    corex_clang = find_program(corex_root / 'bin' / 'clang++', required : true)
    corex_lib = corex_root / 'lib64'

    cx_blas = cc.find_library('cublas', dirs : corex_lib, required : true)
    cx_dart = cc.find_library('cudart', dirs : corex_lib, required : true)

    corex_args = ['-x', 'ivcore', '--cuda-path=' + corex_root,
                  '--cuda-gpu-arch=ivcore11', '-Wno-unknown-cuda-version',
                  '-fPIC', '-std=c++20',
                  '-I', meson.current_source_dir() / 'src',
                  '-I', corex_root / 'include']
    corex_cmd = [corex_clang, corex_args, '-c', '@INPUT@', '-o', '@OUTPUT@']

    deps += [cx_blas, cx_dart]
    includes += include_directories('src/neural/backends/cuda/')
    includes += include_directories(corex_root / 'include', is_system : true)
    files += ['src/neural/backends/cuda/layers.cc',
              'src/neural/backends/cuda/network_cuda.cc']

    files += custom_target('corex fp32 code',
      input : 'src/neural/backends/cuda/common_kernels.cu',
      output : '@BASENAME@.o',
      depend_files : 'src/neural/backends/cuda/winograd_helper.inc',
      command : corex_cmd)

    files += custom_target('corex fp16 code',
      input : 'src/neural/backends/cuda/fp16_kernels.cu',
      output : '@BASENAME@.o',
      depend_files : 'src/neural/backends/cuda/winograd_helper.inc',
      command : corex_cmd)

    has_backends = true
    message('CoreX (ivcore11): building CUDA backend with clang++ -x ivcore')
  endif

  ## ~~~~~
  ## ROCm / HIP
  ## ~~~~~
  # Compile lc0's own CUDA backend kernels (.cu, kept in CUDA spelling) with
  # hipcc behind src/neural/backends/cuda/hip_compat.h, mirroring the nvcc
  # custom_target path above. Reuses the same hipBLAS / amdhip64 / amd_gfx
  # discovery as -Dsycl=amd. cuDNN -> MIOpen and CUTLASS are out of scope, so
  # network_cudnn.cc and cutlass_kernels.cu are not built here.
  if get_option('hip')
    hipcc = find_program('hipcc', '/opt/rocm/bin/hipcc', required: true)

    hip_libdirs = get_option('hip_libdirs')
    hip_args = ['-D__HIP_PLATFORM_AMD__']
    hip_includes = []
    hip_deps = []
    foreach hip_include : get_option('hip_include')
      if fs.is_dir(hip_include)
        hip_includes += include_directories(hip_include, is_system: true)
        hip_args += '-I' + hip_include
      endif
    endforeach
    hip_deps = [cc.find_library('hipblas', dirs: hip_libdirs, required: true)]
    cc.has_header('hipblas/hipblas.h', required: true, args: hip_args)
    hip_deps += cc.find_library('amdhip64', dirs: hip_libdirs, required: true)
    cc.has_header('hip/hip_runtime.h', required: true, args: hip_args)

    hip_cxxargs = ['-DUSE_HIP', '-D__HIP_PLATFORM_AMD__']

    # Resolve the target architecture: explicit -Damd_gfx wins, else autodetect
    # via rocm_agent_enumerator. The same source builds any AMD GPU architecture
    # with only -Damd_gfx changed (no source edit).
    hip_gfx = get_option('amd_gfx')
    if hip_gfx == ''
      agent_enum = find_program('rocm_agent_enumerator', '/opt/rocm/bin/rocm_agent_enumerator',
                  required: false)
      if agent_enum.found() and meson.version().version_compare('>=1.2.0')
        agents = run_command(agent_enum, check : false).stdout()
        foreach agent : agents.splitlines()
          if hip_gfx == '' and agent.startswith('gfx') and agent != 'gfx000'
            hip_gfx = agent
          endif
        endforeach
      endif
      if hip_gfx == ''
        error('Could not autodetect an AMD GPU architecture. Set -Damd_gfx explicitly, e.g. -Damd_gfx=gfx90a.')
      endif
      message('HIP target architecture: ' + hip_gfx)
    endif

    hipcc_compat = meson.current_source_dir() + '/src/neural/backends/cuda/hip_compat.h'
    # -fPIC is invalid for x86_64-pc-windows-msvc (clang rejects it on Windows)
    hipcc_fpic = host_machine.system() != 'windows' ? ['-fPIC'] : []
    hipcc_args = ['--offload-arch=' + hip_gfx, '-x', 'hip', '-std=c++20'] + hipcc_fpic + [
                  '-O3', '-DUSE_HIP', '-D__HIP_PLATFORM_AMD__',
                  '-I', meson.current_source_dir() + '/src',
                  '-I', meson.current_source_dir() + '/third_party',
                  '-include', hipcc_compat]
    hipcc_args += hip_args
    # The hipcc custom_targets below build with an explicit command line, so they
    # do not inherit meson's automatic NDEBUG handling. Mirror it here so a
    # release build disables device-side asserts (e.g. the debug barrier guard in
    # winograd_helper.inc).
    if get_option('b_ndebug') == 'true' or (get_option('b_ndebug') == 'if-release' and get_option('buildtype') in ['release', 'minsize'])
      hipcc_args += '-DNDEBUG'
    endif
    hipcc_io_args = ['-c', '@INPUT@', '-o', '@OUTPUT@']

    hip_files = ['src/neural/backends/cuda/layers.cc',
                  'src/neural/backends/cuda/network_cuda.cc']

    hip_files += custom_target('hip fp32 code',
      input : 'src/neural/backends/cuda/common_kernels.cu',
      output : 'common_kernels.hip.o',
      depend_files: ['src/neural/backends/cuda/winograd_helper.inc', 'src/neural/backends/cuda/bt6_board.cuh'],
      command : [hipcc, hipcc_args, hipcc_io_args]
    )

    hip_files += custom_target('hip fp16 code',
      input : 'src/neural/backends/cuda/fp16_kernels.cu',
      output : 'fp16_kernels.hip.o',
      depend_files: ['src/neural/backends/cuda/winograd_helper.inc', 'src/neural/backends/cuda/bt6_board.cuh'],
      command : [hipcc, hipcc_args, hipcc_io_args]
    )

    has_backends = true
  endif

  ## ~~~~~~~~
  ## DirectX
  ## ~~~~~~~~

  # we should always be able to build DirectX12 backend on windows platform
  if host_machine.system() == 'windows' and get_option('dx')
    dx_d3d12 = cc.find_library('d3d12')
    dx_dxgi = cc.find_library('dxgi')

    dx_files = [
      'src/neural/backends/dx/network_dx.cc',
      'src/neural/backends/dx/shader_wrapper.cc',
      'src/neural/backends/dx/layers_dx.cc',
    ]
    files += dx_files
    deps += [dx_d3d12, dx_dxgi]

    subdir('src/neural/backends/dx/shaders')

    has_backends = true
  endif

  if get_option('onednn') and dnnl_lib.found()
    includes += include_directories(get_option('dnnl_dir') + '/include')
    deps += [ dnnl_lib, dependency('openmp', required:true) ]
    files += [
      'src/neural/backends/onednn/network_onednn.cc',
      'src/neural/backends/onednn/layers.cc',
    ]
    has_backends = true
  endif

  ## ~~~~~~~~~~
  ## ONNX
  ## ~~~~~~~~~~
  onnxruntime = cc.find_library('onnxruntime', dirs: get_option('onnx_libdir'),
                                required: false)
  if get_option('onnx') and onnxruntime.found()
    onnx_deps = [onnxruntime]
    onnx_inc_dir = get_option('onnx_include')
    if fs.is_dir(onnx_inc_dir + '/onnxruntime/core/session')
      # Top level of source dir.
      onnx_inc_dir += '/onnxruntime/core/session'
    elif fs.is_dir(onnx_inc_dir + '/onnxruntime')
      onnx_inc_dir += '/onnxruntime'
    endif
    onnx_includes = [include_directories(onnx_inc_dir, is_system: true)]
    cc.has_header('onnxruntime_cxx_api.h', required: true,
                  include_directories: onnx_includes)
    onnx_files = ['src/neural/backends/onnx/network_onnx.cc']
    onnx_conf = configuration_data()
    if cc.has_header('dml_provider_factory.h', required: false,
                     include_directories: onnx_includes)
      # The header is not actually needed, used here to detect DML onnxruntime.
      onnx_conf.set('USE_DML', true)
    endif
    if cc.find_library('onnxruntime_providers_rocm',
                       dirs: get_option('onnx_libdir'), required: false).found()
      onnx_conf.set('USE_ROCM', true)
    endif
    if cc.find_library('onnxruntime_providers_migraphx',
                       dirs: get_option('onnx_libdir'), required: false).found()
      onnx_conf.set('USE_MIGRAPHX', true)
    endif
    if cu_dart.found() and nvcc_ok
      onnx_conf.set('USE_ONNX_CUDART', true)
      onnx_deps += cu_dart
      onnx_includes += cuda_includes
      onnx_files += custom_target('cuda onnx code',
        input : 'src/neural/backends/onnx/onnx_kernels.cu',
        output : outputname,
        command : [nvcc, nvcc_extra_args, nvcc_arguments, nvcc_io_arguments]
        )
    else
      warning('No CUDA support available. Using compatibility implementation for onnx-trt and onnx-cuda.')
    endif
    configure_file(output : 'onnx_conf.h', configuration : onnx_conf)
    has_backends = true
  endif

  ## ~~~~~~~~
  ## Metal
  ## ~~~~~~~~
  # Metal backend only available on MacOS.
  # Check for required frameworks - Foundation, Metal and MPS.
  metal_frameworks = dependency('appleframeworks',
                                modules : ['Foundation', 'Metal', 'MetalPerformanceShaders', 'MetalPerformanceShadersGraph'],
                                required: get_option('metal'))

  if metal_frameworks.found() and add_languages('objc', 'objcpp', native: false)
    deps += metal_frameworks

    files += [
      'src/neural/backends/metal/network_metal.cc',
      'src/neural/backends/metal/mps/NetworkGraph.mm',
      'src/neural/backends/metal/mps/MetalNetworkBuilder.mm',
    ]

    has_backends = true
    add_project_arguments('-fobjc-arc', language : 'objc')
    add_project_arguments('-fobjc-arc', language : 'objcpp')

    # Minimum MacOS version = 12.6.1
    macos_min_version = '12.6'
    add_project_arguments(
      '-mmacosx-version-min=' + macos_min_version,
      language: ['c', 'cpp', 'objc', 'objcpp']
    )
  endif

  ## ~~~~~~~~
  ## XLA
  ## ~~~~~~~~
  if get_option('xla')
      files += [
        'src/neural/backends/xla/network_xla.cc',
        'src/neural/backends/xla/pjrt.cc',
        'src/neural/backends/xla/xla_runner.cc',
      ]
      deps += cc.find_library('dl', required: false)
      has_backends = true
  endif

  ## ~~~~
  ## Sycl
  ## ~~~~
  if get_option('sycl') != 'off'
      has_backends = true
      message('Building SYCL')
      add_project_arguments('-fsycl', language : 'cpp')
      add_project_link_arguments('-fsycl', language : 'cpp')

      files += 'src/neural/backends/sycl/layers.cc.dp.cpp'
      files += 'src/neural/backends/sycl/network_sycl.cc.dp.cpp'
      files += 'src/neural/backends/sycl/common_kernels.dp.cpp'
      files += 'src/neural/backends/sycl/fp16_kernels.dp.cpp'

      if get_option('sycl') == 'l0'
        message('Building SYCL for the L0 backend')
        # One device image per kernel: the GPU driver compiles an image the
        # first time one of its kernels runs, so it compiles only those used.
        add_project_link_arguments('-fsycl-device-code-split=per_kernel', language : 'cpp')
        add_project_arguments('-DMKL_ILP64', language : 'cpp')
        # oneapi/mkl.hpp is not always found in the default icx headers.
        mkl_include = get_option('mkl_include')
        if fs.is_dir(mkl_include)
          includes += include_directories(mkl_include)
        endif
        cc.has_header('oneapi/mkl.hpp', required: true, include_directories: includes)
        # Various sycl versions ship with different libraries.
        mkl_sycl_dep = cc.find_library('mkl_sycl_blas_dll', required: false)
        if not mkl_sycl_dep.found()
          mkl_sycl_dep = cc.find_library('mkl_sycl', required: false)
          if not mkl_sycl_dep.found()
            mkl_sycl_dep = cc.find_library('mkl_sycl_dll', required: true)
          endif
        endif
        deps += mkl_sycl_dep
        deps += cc.find_library('mkl_intel_ilp64', required: true)
        deps += cc.find_library('mkl_sequential', required: true)
        deps += cc.find_library('mkl_core', required: true)
        deps += cc.find_library('OpenCL', required: true)
      elif get_option('sycl') == 'amd'
        hip_libdirs = get_option('hip_libdirs')
        hip_args = ['-D__HIP_PLATFORM_AMD__']
        foreach hip_include : get_option('hip_include')
          if fs.is_dir(hip_include)
            includes += include_directories(hip_include, is_system: true)
            hip_args += '-I' + hip_include
          endif
        endforeach
        deps += cc.find_library('hipblas', dirs: hip_libdirs, required: true)
        cc.has_header('hipblas/hipblas.h', required: true, args: hip_args)
        deps += cc.find_library('amdhip64', dirs: hip_libdirs, required: true)
        cc.has_header('hip/hip_runtime.h', required: true, args: hip_args)
        add_project_arguments('-DUSE_HIPBLAS=ON', language : 'cpp')
        add_project_arguments('-D__HIP_PLATFORM_AMD__', language : 'cpp')
        amd_gfx = get_option('amd_gfx')
        if amd_gfx == ''
          amd_gfx = []
          agent_enum = find_program('rocm_agent_enumerator', '/opt/rocm/bin/rocm_agent_enumerator',
                      required: false)
          if not agent_enum.found()
            warning( '\'rocm_agent_enumerator\' not found. AMD GPU detection doesn\'t work. You can install rocminfo or set -Damd_gfx.')
          elif meson.version().version_compare('<1.2.0')
            warning( 'Automatic AMD GPU detection requires Meson 1.2.0')
          else
            agents = run_command(agent_enum, check : false).stdout()
            agent_list = agents.splitlines()
            foreach agent : agent_list
              if agent.startswith('gfx')
                amd_gfx += 'amd_gpu_' + agent
              else
                error( '\'' + agent_enum.full_path() + '\' unexpected output: ' + agent)
              endif
            endforeach
            if amd_gfx.length() == 0
              warning( '\'' + agent_enum.full_path() + '\' failed to detect any AMD GPUs in the system.')
            else
              message( 'Detected AMD GPU cores: ' + ','.join(amd_gfx))
            endif
          endif
        else
          amd_gfx = ['amd_gpu_' + amd_gfx]
        endif
        if amd_gfx.length() == 0
          error('-Dsycl=amd requires specifying -Damd_gfx architecture identifier (e.g. gfx90a, gfx1100 or similar)')
        endif
        add_project_arguments('-fsycl-targets=' + ','.join(amd_gfx), language : 'cpp')
        add_project_link_arguments('-fsycl-targets=' + ','.join(amd_gfx), language : 'cpp')
      else
        deps += cc.find_library('cublas', required: true)
        deps += cc.find_library('cudart', required: true)
        add_project_arguments('-DUSE_CUBLAS=ON', language : 'cpp')
        if get_option('cc_cuda') != ''
          sycl_nvidia_target = 'nvidia_gpu_sm_' + get_option('cc_cuda')
        else
          sycl_nvidia_target = 'nvptx64-nvidia-cuda'
        endif
        add_project_arguments('-fsycl-targets='+sycl_nvidia_target, language : 'cpp')
        add_project_link_arguments('-fsycl-targets='+sycl_nvidia_target, language : 'cpp')
      endif
      if host_machine.system() == 'windows'
        # For sycl under windows we need to link using icx to generate the device code.
        # This script edits build.ninja for this and for an icx dependency issue.
        meson.add_postconf_script('scripts/sycl_build_hack.py')
        add_project_link_arguments('-rtlib=compiler-rt', language : 'cpp')
      endif
  endif

endif # if get_option('build_backends')

if not has_backends and get_option('lc0') and get_option('build_backends')
  error('''

        No usable computation backends (cudnn/opencl/blas/etc) enabled.
        If you want to build with the random backend only, add
        -Dbuild_backends=false to the build command line.''')
endif


#############################################################################
## Dependencies
#############################################################################
  ## ~~~~
  ## zlib
  ## ~~~~
  # Pick latest from https://wrapdb.mesonbuild.com/zlib and put into
  # subprojects/zlib.wrap
  if host_machine.system() == 'windows'
    # In several cases where a zlib dependency was detected on windows, it
    # caused trouble (crashes or failed builds). Better safe than sorry.
    deps += subproject('zlib').get_variable('zlib_dep')
  else
    deps += dependency('zlib', fallback: ['zlib', 'zlib_dep'])
  endif

  trace_lib = get_option('trace_library')
  trace_config = configuration_data()

  common_files += 'src/utils/trace.cc'
  ## ~~~~~~~~
  ## perfetto
  ## ~~~~~~~~
  if trace_lib == 'perfetto'
    perfetto_dep = dependency('perfetto', required: true,
                             fallback: ['perfetto', 'dep_perfetto'])
    deps += perfetto_dep
    trace_config.set('USE_PERFETTO_TRACE', 1)
  endif

  ## ~~~~
  ## nvtx
  ## ~~~~
  if trace_lib == 'nvtx'
    nvtx_includes = get_option('cudnn_include')
    nvtx_header_found = false
    foreach d : nvtx_includes
      if fs.is_dir(d)
        if cc.has_header('nvtx3/nvtx3.hpp', args: '-I' + d)
          includes += include_directories(d)
          nvtx_header_found = true
          break
        endif
      endif
    endforeach
    if not nvtx_header_found
      error('nvtx3/nvtx3.hpp header not found in cudnn_include paths')
    endif
    # This could support other tracing apis like systemtap.
    trace_config.set('USE_NVTX_TRACE', 1)
  endif
  configure_file(output : 'trace_config.h',
                 configuration : trace_config)

  ## ~~~~~~~~
  ## Profiler
  ## ~~~~~~~~
  if get_option('buildtype') != 'release'
    deps += cc.find_library('profiler',
      dirs: ['/usr/local/lib'], required: false)
  endif

  deps += cc.find_library('atomic', required: false)

#############################################################################
## Main Executable
#############################################################################

if not get_option('popcnt')
  add_project_arguments('-DNO_POPCNT', language : 'cpp')
endif

if not get_option('f16c')
  add_project_arguments('-DNO_F16C', language : 'cpp')
endif

# icx on Windows can emit unresolved __truncdfhf2 calls for _Float16.
if cc.get_id() != 'intel-llvm-cl' and cc.has_type('_Float16')
  add_project_arguments('-DHAS_FLOAT16', language : 'cpp')
endif

if not get_option('pext')
  add_project_arguments('-DNO_PEXT', language : 'cpp')
endif

if get_option('embed')
  add_project_arguments('-DEMBED', language : 'cpp')
endif

default_search_h = configuration_data()
if get_option('default_search') != ''
  default_search_h.set_quoted('DEFAULT_SEARCH', get_option('default_search'))
endif
configure_file(output : 'default_search.h',
               configuration : default_search_h)

default_backend_h = configuration_data()
if get_option('default_backend') != ''
  default_backend_h.set_quoted('DEFAULT_BACKEND', get_option('default_backend'))
endif
configure_file(output : 'default_backend.h',
               configuration : default_backend_h)


backend_objects = []

if is_variable('cuda_files')
  cudasl = static_library('cuda_backend', cuda_files + pb_files,
                          cpp_args: cuda_cxxargs,
                          include_directories: cuda_includes + includes,
                          dependencies: cuda_deps, install: false,
                          build_by_default: false)
  backend_objects += cudasl.extract_objects(cuda_files)
  deps += cuda_deps
endif

if is_variable('hip_files')
  hipsl = static_library('hip_backend', hip_files + pb_files,
                         cpp_args: hip_cxxargs,
                         include_directories: hip_includes + includes,
                         dependencies: hip_deps, install: false,
                         build_by_default: false)
  backend_objects += hipsl.extract_objects(hip_files)
  deps += hip_deps
endif

if is_variable('onnx_files')
  onnxsl = static_library('onnx_backend', onnx_files + pb_files + onnx_pb,
                          include_directories: onnx_includes + includes,
                          dependencies: onnx_deps, install: false,
                          build_by_default: false)
  backend_objects += onnxsl.extract_objects(onnx_files)
  deps += onnx_deps
endif

if get_option('lc0')
  files += common_files
  executable('lc0', 'src/main.cc',
       files, include_directories: includes, dependencies: deps, install: true,
       objects: backend_objects)
endif

#############################################################################
## Rescorer Executable
#############################################################################

if get_option('rescorer')
  gaviota_dep = subproject('gaviotatb').get_variable('gaviotatb_dep')
  executable('rescorer', 'src/rescorer_main.cc',
       [common_files, 'src/trainingdata/rescorer.cc'],
       include_directories: includes, dependencies: [deps, gaviota_dep], install: true)
endif

#############################################################################
## Tests
#############################################################################

if get_option('gtest')
  gtest = dependency('gtest', fallback: ['gtest', 'gtest_dep'])
  gmock = dependency('gmock', fallback: ['gtest', 'gmock_dep'])
  lc0_lib = library('lc0_lib', common_files, include_directories: includes, dependencies: deps)

  test('ChessBoard',
    executable('chessboard_test', 'src/chess/board_test.cc',
    include_directories: includes, link_with: lc0_lib, dependencies: gtest
  ), args: '--gtest_output=xml:chessboard.xml', timeout: 90)

  test('FP16',
    executable('fp16_test', 'src/utils/fp16_utils_test.cc',
    include_directories: includes, link_with: lc0_lib, dependencies: gtest
  ), args: '--gtest_output=xml:fp16.xml', timeout: 90)

  test('Fp4File',
    executable('fp4_file_test', 'src/neural/backends/cuda/fp4_file_test.cc',
               'src/neural/backends/cuda/fp4_file.cc',
    include_directories: includes, link_with: lc0_lib, dependencies: gtest
  ), args: '--gtest_output=xml:fp4_file.xml', timeout: 90)

  test('HashCat',
    executable('hashcat_test', 'src/utils/hashcat_test.cc',
    include_directories: includes, link_with: lc0_lib, dependencies: gtest
  ), args: '--gtest_output=xml:hashcat.xml', timeout: 90)

  test('PositionTest',
    executable('position_test', 'src/chess/position_test.cc',
    include_directories: includes, link_with: lc0_lib, dependencies: gtest
  ), args: '--gtest_output=xml:position.xml', timeout: 90)

  test('OptionsParserTest',
    executable('optionsparser_test', 'src/utils/optionsparser_test.cc',
    include_directories: includes, link_with: lc0_lib, dependencies: gtest
  ), args: '--gtest_output=xml:optionsparser.xml', timeout: 90)

  test('SyzygyTest',
    executable('syzygy_test', 'src/syzygy/syzygy_test.cc',
    include_directories: includes, link_with: lc0_lib, dependencies: gtest
  ), args: '--gtest_output=xml:syzygy.xml', timeout: 90)

  test('EncodePositionForNN',
    executable('encoder_test', 'src/neural/encoder_test.cc', pb_files,
    include_directories: includes, link_with: lc0_lib,
    dependencies: [gtest]
  ), args: '--gtest_output=xml:encoder.xml', timeout: 90)

  test('DemuxTest',
    executable('network_demux_test',
               'src/neural/backends/network_demux_test.cc',
               'src/neural/backends/network_demux.cc', pb_files,
    include_directories: includes, link_with: lc0_lib, dependencies: gtest),
    args: '--gtest_output=xml:network_demux.xml', timeout: 90)

  test('EngineTest',
    executable('engine_test', 'src/engine_test.cc', 'src/engine.cc',
               'src/neural/memcache.cc', pb_files,
    include_directories: includes, link_with: lc0_lib, dependencies: [gtest, gmock]),
    args: '--gtest_output=xml:engine_test.xml', timeout: 90)

  test('InstamoveTest',
    executable('instamove_test', 'src/search/instamove/instamove_test.cc',
               'src/search/instamove/instamove.cc', 'src/search/register.cc',
               pb_files,
    include_directories: includes, link_with: lc0_lib, dependencies: gtest),
    args: '--gtest_output=xml:instamove_test.xml', timeout: 90)
endif


#############################################################################
## Python bindings
#############################################################################

if get_option('python_bindings')
  pymod = import('python')
  python = pymod.find_installation('python3')
  if not python.language_version().version_compare('>3.7')
    error('You need python 3.7 or newer')
  endif

  pybind11_dep = dependency('pybind11', required: false)
  if not pybind11_dep.found()
    pybind11_inc = run_command(python,
      ['-c', 'import pybind11; print(pybind11.get_include())'],
      check: true).stdout().strip()
    pybind11_dep = declare_dependency(
      include_directories: include_directories(pybind11_inc))
  endif

  cpython = dependency('python3')
  python.extension_module('backends',
    [
      'src/python/bindings.cc',
      'src/python/python_chess.cc'
    ] + files,
    include_directories: [includes],
    dependencies: [cpython, pybind11_dep] + deps,
    objects: backend_objects,
    cpp_args: ['-fvisibility=hidden'],
    subdir: 'lczero',
    install: true)
endif
