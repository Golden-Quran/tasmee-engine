#!/bin/bash
# Move the two apps to this engine version:
#   Android: the version in <android-app>/gradle/libs.versions.toml (Maven Central) and the
#            host libtasmee.dylib for its JVM tests
#   iOS:     <ios-app>/GoldenQuranSwift/Packages/TasmeeEngine (the Swift package, as source)
# Usage: tools/ship_to_apps.sh <android-app-checkout> <ios-app-checkout>
# Either path may be "-" to skip that app. Review and commit the changes in each app.
set -euo pipefail
cd "$(dirname "$0")/.."
ANDROID=${1:?android app checkout, or -}
IOS=${2:?ios app checkout, or -}
VERSION=$(sed -n 's/^version = .*orElse("\([^"]*\)").*/\1/p' android/tasmee/build.gradle.kts)

if [ "$ANDROID" != - ]; then
    # The library comes from Maven Central (publish this version first): set the version and
    # rebuild the host library its JVM unit tests load.
    sed -i '' "s|^tasmeeEngine = \".*\"|tasmeeEngine = \"$VERSION\"|" "$ANDROID/gradle/libs.versions.toml"
    cmake -S android/tasmee/src/main/cpp -B build-jni -DCMAKE_BUILD_TYPE=Release "-DCMAKE_OSX_ARCHITECTURES=arm64;x86_64" >/dev/null
    cmake --build build-jni >/dev/null
    cp build-jni/libtasmee.dylib "$ANDROID/app/src/test/jniLibs/"
    rm -rf build-jni
    echo "Android: tasmeeEngine = $VERSION (Maven Central), test dylib rebuilt"
fi

if [ "$IOS" != - ]; then
    DEST="$IOS/GoldenQuranSwift/Packages/TasmeeEngine"
    rm -rf "$DEST"
    mkdir -p "$DEST/c"
    cp -R c/include c/src "$DEST/c/"
    cp -R Sources "$DEST/"
    cp LICENSE MODEL_LICENSE.md NOTICE "$DEST/"
    # The package without its tests and the C build files it does not carry.
    sed -e "/exclude: \[\"CMakeLists.txt\"/d" \
        -e '/\.testTarget(/,/^        ),$/d' Package.swift > "$DEST/Package.swift"
    echo "$VERSION" > "$DEST/VERSION"
    # The version in code too: the app sends it with shared Tasmee clips.
    printf '// Written by tools/ship_to_apps.sh.\npublic extension TasmeeEngine { static let version = "%s" }\n' "$VERSION" \
        > "$DEST/Sources/TasmeeEngine/TasmeeVersion.swift"
    echo "iOS: GoldenQuranSwift/Packages/TasmeeEngine ($VERSION)"
fi
