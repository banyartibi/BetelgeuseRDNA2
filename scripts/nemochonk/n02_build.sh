#!/usr/bin/env bash
# Build the standalone N02 probes after configuring build-nemo with CUDA and ccache.
set -eu
cd "$(dirname "$0")/../.."
b=build-nemo
t=$b/nemo-tools
s=scripts/nemochonk
mkdir -p "$t"
flags=(-O3 -std=c++17 -Iggml/include)
libs=(-L"$b/bin" -Wl,-rpath,"$PWD/$b/bin" -lggml-base)
ccache g++ "${flags[@]}" -march=native -fPIC -c "$s/n02-hist.cpp" -o "$t/n02-hist.o"
ccache g++ -shared "$t/n02-hist.o" -o "$t/n02-hist.so"
ccache g++ "${flags[@]}" -march=native -c "$s/n02-codec.cpp" -o "$t/n02-codec.o"
ccache g++ "$t/n02-codec.o" -lzstd -o "$t/n02-codec"
ccache g++ "${flags[@]}" -Isrc -c "$s/n02-class.cpp" -o "$t/n02-class.o"
ccache g++ "$t/n02-class.o" "${libs[@]}" -o "$t/n02-class"
for tool in n02-dense n02-mma; do
    ccache nvcc -arch=sm_86 "${flags[@]}" -c "$s/$tool.cu" -o "$t/$tool.o"
    ccache g++ "$t/$tool.o" "${libs[@]}" -lggml -lggml-cuda -L/opt/cuda/lib64 -lcudart -o "$t/$tool"
done
ccache g++ "${flags[@]}" -DGGML_USE_CUDA -Isrc -march=native -c "$s/test_bf16win.cpp" -o "$t/test_bf16win.o"
ccache g++ "${flags[@]}" -Isrc -march=native -c src/nemochonk-bf16win.cpp -o "$t/nemochonk-bf16win.o"
ccache g++ "$t/test_bf16win.o" "$t/nemochonk-bf16win.o" "${libs[@]}" -lggml -lggml-cuda -o "$t/test_bf16win"
ccache g++ "${flags[@]}" -Isrc -march=native -c "$s/n03-replay.cpp" -o "$t/n03-replay.o"
ccache g++ "$t/n03-replay.o" "${libs[@]}" -o "$t/n03-replay"
