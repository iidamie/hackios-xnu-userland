#!/usr/bin/env bash
# Build the AIR compiler and the Mesa driver for the arm64e iOS 26 userland.
set -euo pipefail
export LC_ALL=C PYTHONHASHSEED=0
here=$(cd "$(dirname "$0")" && pwd)
sources=$here/mesa
work=$(realpath -m "${DIRECT_BUILD:-/root/ace6-direct26/k90}")
export PATH="${AIR_VENV:-/root/ace6-turnip26-venv/bin}:$PATH"
mkdir -p "$work"
cd "$work"
pkg=mesa-26.2.5
sha=794b3d1729075dae7ebd47c7283b7ca0cdb5dec668f7f11cc0a5d82f6138a0a5
[[ -f $pkg.tar.xz ]] || curl -fSL --retry 3 -o "$pkg.tar.xz" "https://archive.mesa3d.org/$pkg.tar.xz"
echo "$sha  $pkg.tar.xz" | sha256sum -c
patches=("$sources"/*.patch "$sources"/rebase-26/*.patch)
hash=$(cat "${patches[@]}" | sha256sum | cut -d' ' -f1)
if [[ ! -d $pkg ]]; then
    staging=$(mktemp -d "$work/.mesa.XXXXXX")
    trap 'rm -rf -- "$staging"' EXIT
    tar -xJf "$pkg.tar.xz" -C "$staging"
    for patch in "${patches[@]}"; do
        patch --fuzz=0 --batch --no-backup-if-mismatch -s -d "$staging/$pkg" -p1 < "$patch"
    done
    sed -i 's|/annibale/lib/libannibaleair|/hakios/lib/libannibaleair|g' "$staging/$pkg/src/gallium/drivers/freedreno/meson.build"
    echo "$hash" > "$staging/$pkg/.annibale-patches"
    mv "$staging/$pkg" "$pkg"
fi
if [[ $(cat "$pkg/.annibale-patches") != "$hash" ]]; then
    echo "Mesa build inputs changed. Use a new DIRECT_BUILD directory." >&2
    exit 1
fi
cp -r "$sources/air"/. "$pkg/src/compiler/air/"
cp -r "$sources/annibale-drm"/. "$pkg/src/annibale-drm/"
cp "${AIR_CROSS:-$sources/ios26.cross}" direct.cross
mesa_options=(
    --wrap-mode=nofallback
    --prefix=/annibale
    --libdir=lib
    --buildtype=release
    -Db_ndebug=true
    -Dplatforms=
    -Dgallium-drivers=softpipe,freedreno
    -Dfreedreno-kmds=msm
    -Dvulkan-drivers=
    -Dglx=disabled
    -Degl=disabled
    -Dgbm=disabled
    -Dosmesa=true
    -Dllvm=disabled
    -Dshared-glapi=enabled
    -Dgles1=disabled
    -Dgles2=enabled
    -Dopengl=true
    -Dzstd=disabled
    -Dxmlconfig=disabled
    -Dexpat=disabled
    -Dshader-cache=enabled
    -Dvalgrind=disabled
    -Dlibunwind=disabled
    -Dglvnd=disabled
    -Dvideo-codecs=
    -Dtools=
    -Dgallium-va=disabled
    -Dlmsensors=disabled
    -Dbuild-tests=false
)

if [[ ! -f build/build.ninja ]]; then
    meson setup build "$pkg" --cross-file direct.cross "${mesa_options[@]}"
fi
ninja -j "${JOBS:-6}" -C build src/gallium/drivers/freedreno/libannibaleair.dylib
mkdir -p lib
cp build/src/gallium/drivers/freedreno/libannibaleair.dylib lib/
