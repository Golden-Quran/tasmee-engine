plugins {
    id("com.android.library")
    `maven-publish`
}

group = "com.github.Golden-Quran.tasmee-engine"
version = providers.environmentVariable("VERSION").orElse("0.1.0").get()

android {
    namespace = "org.goldenquran.tasmee"
    compileSdk = 37

    defaultConfig {
        minSdk = 24
        consumerProguardFiles("consumer-rules.pro")
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    // One copy of the token list and span table for both platforms: the Swift package's
    // resources. The model is the :tasmee-model artifact.
    sourceSets["main"].assets.srcDir("../../Sources/TasmeeEngine/Resources")
    testOptions {
        unitTests.isReturnDefaultValues = true
    }
    publishing {
        singleVariant("release") {
            withSourcesJar()
        }
    }
}

dependencies {
    // sherpa-onnx (Apache-2.0) is not on Maven: its Kotlin API jar ships here, its native
    // libraries in src/main/jniLibs (static-link build 1.13.8, onnxruntime inside).
    api(files("libs/sherpa-onnx-1.13.8.jar"))
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.11.0")
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.json:json:20250517")
}

publishing {
    publications {
        register<MavenPublication>("release") {
            groupId = project.group.toString()
            artifactId = "tasmee"
            version = project.version.toString()
            afterEvaluate { from(components["release"]) }
        }
    }
}
