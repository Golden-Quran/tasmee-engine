// The recognition model alone (assets/tasmee/model.int8.onnx, 26 MB), apart from the code so
// an app can deliver it another way: an install-time asset pack, or its own download.
plugins {
    id("com.android.library")
    `maven-publish`
}

group = "com.github.Golden-Quran.tasmee-engine"
version = providers.environmentVariable("VERSION").orElse("0.1.0").get()

android {
    namespace = "org.goldenquran.tasmee.model"
    compileSdk = 37
    defaultConfig { minSdk = 24 }
    sourceSets["main"].assets.srcDir("../../Sources/TasmeeEngine/Model")
    publishing { singleVariant("release") }
}

publishing {
    publications {
        register<MavenPublication>("release") {
            groupId = project.group.toString()
            artifactId = "tasmee-model"
            version = project.version.toString()
            afterEvaluate { from(components["release"]) }
        }
    }
}
