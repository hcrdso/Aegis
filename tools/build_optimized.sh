#!/bin/bash
# Compiles, runs the benchmark, and compiles again with the profile.
# AEGIS_ARCH=x86-64-v3 makes a build that also runs on other AVX2 processors.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
out="${1:?usage: tools/build_optimized.sh <output folder>}"
sources="board endgame evaluate neural_features nnue search search_history transposition uci bench selftest main"
flags="-std=c++20 -O3 -march=${AEGIS_ARCH:-native} -flto=auto"

mkdir -p "$out"
out="$(cd "$out" && pwd)"
work="$(mktemp -d "$out/.profile-XXXXXXXX")"
trap 'rm -rf -- "$work"' EXIT
cp "$root/networks/aegis.nnue" "$work/"

build() {
    printf '%s\n' $sources | xargs -P 6 -I{} g++ $flags $1 -c "$root/src/{}.cpp" -o "$work/{}.o"
    g++ $flags $1 -static "$work"/*.o -o "$work/$2"
}
build "-fprofile-generate -fprofile-update=single" aegis-profile.exe
(cd "$work" && ./aegis-profile.exe bench 11 > /dev/null)
build "-fprofile-use -fprofile-correction -Wno-missing-profile" aegis.exe
(cd "$work" && ./aegis.exe selftest | tail -1)
mv -f "$work/aegis.nnue" "$out/aegis.nnue"
mv -f "$work/aegis.exe" "$out/aegis.exe"
