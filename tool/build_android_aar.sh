#!/usr/bin/env bash
#
# Build an Android AAR containing libllama.so + the ggml shared libraries
# (CPU backend built with GGML_CPU_ALL_VARIANTS: per-feature dotprod/i8mm
# variants with KleidiAI kernels, dispatched at runtime) + libmtmd.so for
# arm64-v8a. CPU + mtmd; no Hexagon (that needs the Hexagon SDK +
# Snapdragon Docker toolchain — see plan.md M8.5).
#
# Output: build/android/llama-cpp-dart.aar
#
# Usage: tool/build_android_aar.sh [--ndk PATH] [--abi arm64-v8a]
#                                  [--cpu-arm-arch ARCH] [--clean]
#
# Defaults:
#   --ndk           $ANDROID_NDK_ROOT or /Users/adel/Library/Android/sdk/ndk/<latest>
#   --abi           arm64-v8a (the only one that ships)
#   --cpu-arm-arch  empty: GGML_CPU_ARM_ARCH is not passed, so ggml targets the
#                   toolchain's baseline armv8-a. Example of an opt-in for newer
#                   cores: armv8.6-a+dotprod+i8mm (drops support for older CPUs).

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_SRC="$PROJECT_ROOT/src/llama.cpp"
OUT_ROOT="$PROJECT_ROOT/build/android"
AAR_OUT="$OUT_ROOT/llama-cpp-dart.aar"

NDK="${ANDROID_NDK_ROOT:-}"
ABI="arm64-v8a"
CLEAN=0
CPU_ARM_ARCH=""
ANDROID_PLATFORM=26 # Android 8.0 (Oreo). Common floor for modern apps.

while [[ $# -gt 0 ]]; do
  case "$1" in
    --ndk) NDK="$2"; shift 2 ;;
    --abi) ABI="$2"; shift 2 ;;
    --cpu-arm-arch) CPU_ARM_ARCH="$2"; shift 2 ;;
    --clean) CLEAN=1; shift ;;
    -h|--help)
      grep -E '^# ' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

# Auto-discover NDK if not specified.
if [[ -z "$NDK" ]]; then
  CANDIDATE="/Users/adel/Library/Android/sdk/ndk"
  if [[ -d "$CANDIDATE" ]]; then
    # Pick the lexicographically-largest version (safe enough for our SDKs).
    NDK="$CANDIDATE/$(ls -1 "$CANDIDATE" | sort -V | tail -1)"
  fi
fi
if [[ ! -d "$NDK" ]]; then
  echo "error: Android NDK not found. Pass --ndk PATH or set ANDROID_NDK_ROOT." >&2
  exit 2
fi
echo "using NDK: $NDK"

if ! command -v cmake >/dev/null; then
  echo "error: cmake not found (brew install cmake)" >&2
  exit 2
fi
if ! command -v ninja >/dev/null; then
  echo "error: ninja not found (brew install ninja)" >&2
  exit 2
fi
if ! command -v zip >/dev/null; then
  echo "error: zip not found" >&2
  exit 2
fi

BUILD_DIR="$OUT_ROOT/build-$ABI"
INSTALL_DIR="$OUT_ROOT/install-$ABI"
STAGE_DIR="$OUT_ROOT/aar-stage"

if [[ "$CLEAN" -eq 1 ]]; then
  rm -rf "$BUILD_DIR" "$INSTALL_DIR" "$STAGE_DIR" "$AAR_OUT"
fi
mkdir -p "$BUILD_DIR"

EXTRA_CMAKE_ARGS=()
if [[ -n "$CPU_ARM_ARCH" ]]; then
  EXTRA_CMAKE_ARGS+=("-DGGML_CPU_ARM_ARCH=$CPU_ARM_ARCH")
fi

echo "==== configuring llama.cpp for Android $ABI (platform $ANDROID_PLATFORM, cpu arch: ${CPU_ARM_ARCH:-baseline})"
cmake -G Ninja -B "$BUILD_DIR" -S "$LLAMA_SRC" \
  -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI="$ABI" \
  -DANDROID_PLATFORM="android-$ANDROID_PLATFORM" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$INSTALL_DIR" \
  -DBUILD_SHARED_LIBS=ON \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_SERVER=OFF \
  -DLLAMA_BUILD_APP=OFF \
  -DLLAMA_CURL=OFF \
  -DLLAMA_BUILD_TOOLS=ON \
  -DMTMD_VIDEO=OFF \
  -DGGML_OPENMP=OFF \
  -DGGML_LLAMAFILE=OFF \
  -DGGML_NATIVE=OFF \
  -DGGML_BACKEND_DL=ON \
  -DGGML_CPU_ALL_VARIANTS=ON \
  -DGGML_CPU_KLEIDIAI=ON \
  -DCMAKE_C_FLAGS="-O3" \
  -DCMAKE_CXX_FLAGS="-O3" \
  ${EXTRA_CMAKE_ARGS[@]+"${EXTRA_CMAKE_ARGS[@]}"}

echo "==== building"
cmake --build "$BUILD_DIR" --parallel
cmake --install "$BUILD_DIR"

# Collect runtime .so files. cmake --install drops them under
# $INSTALL_DIR/lib/, except the per-feature CPU backend variants
# (libggml-cpu-*.so), which with GGML_BACKEND_DL install to
# $INSTALL_DIR/bin/. Ship them all: the runtime picks the best variant at
# load time.
RUNTIME_SOS=()
while IFS= read -r so; do
  RUNTIME_SOS+=("$so")
done < <(find "$INSTALL_DIR/lib" "$INSTALL_DIR/bin" -maxdepth 1 -type f \
  \( -name 'libllama.so' -o -name 'libggml*.so' -o -name 'libmtmd.so' \) \
  2>/dev/null | sort)
if [[ ${#RUNTIME_SOS[@]} -eq 0 ]]; then
  # Some configs lay them under build/; fall back to find.
  while IFS= read -r so; do
    RUNTIME_SOS+=("$so")
  done < <(find "$BUILD_DIR" -type f \
    \( -name 'libllama.so' -o -name 'libggml*.so' -o -name 'libmtmd.so' \) \
    2>/dev/null | sort)
fi
if [[ ${#RUNTIME_SOS[@]} -eq 0 ]]; then
  echo "error: no .so files found to package" >&2
  exit 1
fi

echo
echo "==== staging AAR"
rm -rf "$STAGE_DIR"
mkdir -p "$STAGE_DIR/jni/$ABI"

for so in "${RUNTIME_SOS[@]}"; do
  cp "$so" "$STAGE_DIR/jni/$ABI/"
done

# Strip debug info to shrink the .so files.
STRIP="$NDK/toolchains/llvm/prebuilt/$(ls "$NDK/toolchains/llvm/prebuilt/" | head -1)/bin/llvm-strip"
if [[ -x "$STRIP" ]]; then
  for so in "$STAGE_DIR/jni/$ABI"/*.so; do
    "$STRIP" --strip-unneeded "$so"
  done
  echo "stripped debug info"
fi

cat >"$STAGE_DIR/AndroidManifest.xml" <<EOF
<?xml version="1.0" encoding="utf-8"?>
<manifest xmlns:android="http://schemas.android.com/apk/res/android"
    package="dev.netdur.llama_cpp_dart">
    <uses-sdk android:minSdkVersion="$ANDROID_PLATFORM" />
</manifest>
EOF

# AAR requires a (possibly empty) classes.jar. Empty jar = empty zip.
# The placeholder is created and named relative to $STAGE_DIR: `zip` stores the
# path it is given (minus any leading `/`), so an absolute path would bake the
# host directory into the entry name — and then `zip -d` on the bare basename
# would not match it, leaving that path in the shipped AAR.
cd "$STAGE_DIR"
: > .classes_jar_placeholder
zip -q classes.jar .classes_jar_placeholder
rm .classes_jar_placeholder
zip -q -d classes.jar .classes_jar_placeholder

# R.txt is also expected; empty is fine.
: > R.txt

# Pack the AAR.
mkdir -p "$(dirname "$AAR_OUT")"
zip -qr "$AAR_OUT" \
  AndroidManifest.xml \
  classes.jar \
  R.txt \
  jni

cd - >/dev/null

echo
echo "==== built $AAR_OUT"
unzip -l "$AAR_OUT"
echo
echo "size: $(du -h "$AAR_OUT" | awk '{print $1}')"
