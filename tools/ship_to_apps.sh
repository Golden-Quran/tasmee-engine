#!/bin/bash
# Copy this engine into the two apps, which keep it in their own repos:
#   Android: <android-app>/app/libs/tasmee-engine-<version>.aar (the built library)
#   iOS:     <ios-app>/GoldenQuranSwift/Packages/TasmeeEngine (the Swift package, as source)
# Usage: tools/ship_to_apps.sh <android-app-checkout> <ios-app-checkout>
# Either path may be "-" to skip that app. Review and commit the changes in each app.
set -euo pipefail
cd "$(dirname "$0")/.."
ANDROID=${1:?android app checkout, or -}
IOS=${2:?ios app checkout, or -}
VERSION=$(sed -n 's/.*orElse("\([^"]*\)").*/\1/p' android/tasmee/build.gradle.kts)

if [ "$ANDROID" != - ]; then
    ./gradlew -q :tasmee:assembleRelease
    rm -f "$ANDROID"/app/libs/tasmee-engine-*.aar
    cp android/tasmee/build/outputs/aar/tasmee-release.aar "$ANDROID/app/libs/tasmee-engine-$VERSION.aar"
    sed -i '' "s|libs/tasmee-engine-[^\"]*\.aar|libs/tasmee-engine-$VERSION.aar|" "$ANDROID/app/build.gradle.kts"
    echo "Android: app/libs/tasmee-engine-$VERSION.aar"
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
