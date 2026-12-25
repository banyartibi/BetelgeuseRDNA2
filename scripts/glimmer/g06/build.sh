#!/bin/bash
set -eu
out=${OUT:-/tmp/g06}
bin=${BUILD_DIR:-build-glimmer}/bin
mkdir -p "$out"
basin=${BASINKV:-$HOME/basinkv}/integrations/llamacpp
if [ ! -f "$out/basin.o" ]; then
    cp /tmp/g05/basin.o "$out/basin.o" 2>/dev/null || ccache nvcc -O3 -std=c++17 -arch=sm_86 -c "$basin/oasiskv_ggml_cuda.cu" -o "$out/basin.o"
fi
ccache nvcc -I"$basin" "$out/basin.o" -std=c++17 -O3 -arch=sm_86 -DG02E_TBITS=12 -DG02E_WARPS=8 \
    -Iggml/include -Iggml/src -Iinclude -L"$bin" \
    -Xlinker -rpath -Xlinker "$(realpath "$bin")" scripts/glimmer/g06/run.cu -o "$out/run" \
    -lllama -lggml -lggml-base -lggml-cuda -lggml-cpu -lcublas
