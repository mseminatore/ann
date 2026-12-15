#!/bin/bash
# Build libann (unmodified sources) + libc shim to a standalone wasm32 module. No Emscripten needed.
set -e
cd "$(dirname "$0")/.."
SRC=..          # the library (this folder lives in its repo as workbench/)
OUT=${1:-build/libann.wasm}
FLAGS="--target=wasm32 -O3 -ffreestanding -nostdlib -nostdlibinc -fno-builtin-printf -isystem wasm/shim -I$SRC -mbulk-memory -msimd128 -fvisibility=default -DNDEBUG -DANN_NO_THREADS -w"
rm -rf build/obj; mkdir -p build/obj
LIBSRC=$(grep -v '^#' wasm/sources.txt | sed "s|^|$SRC/|")
for f in $LIBSRC wasm/libc.c wasm/showcase.c; do
  clang $FLAGS -c "$f" -o build/obj/$(basename "$f" .c).o
done
wasm-ld --no-entry --export-all --allow-undefined --gc-sections \
  --initial-memory=33554432 --max-memory=536870912 -z stack-size=1048576 \
  build/obj/*.o -o "$OUT"
ls -l "$OUT"
