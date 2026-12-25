#!/bin/bash
set -eu
cd "$(dirname "$0")"
D=$1
mkdir -p "$D"
compile() {
    ccache g++ -O3 -march=native -std=c++17 -Wall -Wextra -c "$1" -o "$D/$2.o" "${@:3}"
}
compile ../Q04/q04-codec.cpp q
ccache g++ "$D/q.o" -lzstd -o "$D/q"
compile ../../../scripts/nemochonk/n04-codec.cpp n
ccache g++ "$D/n.o" -lzstd -o "$D/n"
blas=$(python -c 'import numpy, pathlib; print(next((pathlib.Path(numpy.__file__).resolve().parents[1]/"numpy.libs").glob("libscipy_openblas64_*.so"), ""))')
if [[ -n "$blas" ]]; then
    compile gram.cpp gram -DNUMPY_BLAS
    ccache g++ "$D/gram.o" -lzstd "$blas" -Wl,--disable-new-dtags,-rpath,"$(dirname "$blas")" -o "$D/gram"
else
    compile gram.cpp gram
    ccache g++ "$D/gram.o" -lzstd -lcblas -lblas -o "$D/gram"
fi
