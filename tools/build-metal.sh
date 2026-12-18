#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
work=$(realpath -m "${DIRECT_BUILD:-/root/ace6-direct26/k90}")
cc=${CC_IOS:-/opt/unixnu-linux/llvm/bin/clang}
sdk=${DARWIN_SDK:-/root/hakios26-sdk/iPhoneOS26.5.sdk}
ld=${DARWIN_DYLIB_LD:-/root/hakios26-tools/darwin-tools-v2.4.0/linux/iphone/bin/ld}
src=$root/userland/src/metal
out=$work/lib
mkdir -p "$out/AnnibaleMetal.bundle"
cp "$root/userland/src/gfx/metal_plugin.plist" "$out/AnnibaleMetal.bundle/Info.plist"
cd "$src"

definitions=()
if [[ ${ACE6_PRIVATE_AIR_CACHE:-0} == 1 ]]; then
    definitions+=(-DACE6_PRIVATE_AIR_CACHE)
fi
if [[ ${ACE6_PRIVATE_PIPELINE_CACHE:-0} == 1 ]]; then
    definitions+=(-DACE6_PRIVATE_PIPELINE_CACHE)
fi
if [[ ${ACE6_PIPELINE_REPLAY_LOG:-0} == 1 ]]; then
    [[ ${ACE6_PRIVATE_PIPELINE_CACHE:-0} == 1 ]]
    definitions+=(-DACE6_PIPELINE_REPLAY_LOG)
fi
flags=(-target arm64e-apple-ios26.0 -isysroot "$sdk" -fuse-ld="$ld" -fno-objc-arc -fblocks -Werror=unsequenced -Wl,-adhoc_codesign -framework Foundation -framework IOKit -framework Metal -lobjc)
metal=(-O1 annibalemetal.m annibaledrawable.m)
"$cc" "${flags[@]}" "${definitions[@]}" "${metal[@]}" -dynamiclib -install_name /hakios/lib/libannibalemetal.dylib -o "$out/libannibalemetal.dylib"
"$cc" "${flags[@]}" "${definitions[@]}" "${metal[@]}" -bundle -o "$out/AnnibaleMetal.bundle/AnnibaleMetal"
"$cc" "${flags[@]}" -Os -framework UIKit sb_metal_experiment.m -dynamiclib -install_name /hakios/lib/libannibale-sbmetal-experiment.dylib -o "$out/libannibale-sbmetal-experiment.dylib"
file "$out"/*.dylib "$out/AnnibaleMetal.bundle/AnnibaleMetal"
