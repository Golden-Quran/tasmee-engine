plugins {
    id("com.android.library")
    `maven-publish`
}

group = "com.github.Golden-Quran.tasmee-engine"
version = providers.environmentVariable("VERSION").orElse("0.3.0").get()

android {
    namespace = "org.goldenquran.tasmee"
    compileSdk = 37

    ndkVersion = "30.0.16248370"

    defaultConfig {
        minSdk = 24
        consumerProguardFiles("consumer-rules.pro")
        ndk { abiFilters += listOf("arm64-v8a", "armeabi-v7a", "x86_64") }
    }
    // The C engine (../../c) and its JNI layer, as libtasmee.so.
    externalNativeBuild {
        cmake { path = file("src/main/cpp/CMakeLists.txt") }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    // One copy of the data for both platforms, from the Swift package: the token list and
    // span table, and the model (assets/tasmee/model.tsm).
    sourceSets["main"].assets.srcDir("../../Sources/TasmeeEngine/Resources")
    sourceSets["main"].assets.srcDir("../../Sources/TasmeeEngine/Model")
    testOptions {
        unitTests.isReturnDefaultValues = true
    }
    publishing {
        singleVariant("release") {
            withSourcesJar()
        }
    }
}

// The same C code for the build machine, so the JVM unit tests run through the real JNI layer.
// Needs cmake and a C compiler on the PATH.
val hostJniDir = layout.buildDirectory.dir("host-jni")
val buildHostJni = tasks.register<Exec>("buildHostJni") {
    val out = hostJniDir.get().asFile
    inputs.dir("../../c/src")
    inputs.dir("../../c/include")
    inputs.dir("src/main/cpp")
    outputs.dir(out)
    environment("JAVA_HOME", System.getProperty("java.home"))
    commandLine(
        "sh", "-c",
        "cmake -S src/main/cpp -B '${out.absolutePath}' -DCMAKE_BUILD_TYPE=Release && cmake --build '${out.absolutePath}' -j 4",
    )
}
tasks.withType<Test>().configureEach {
    dependsOn(buildHostJni)
    // The tests run again when the C code does.
    inputs.files(buildHostJni)
    systemProperty("java.library.path", hostJniDir.get().asFile.absolutePath)
    // The engine test reads the shipped model.
    systemProperty("tasmee.model", rootProject.file("Sources/TasmeeEngine/Model/tasmee/model.tsm").absolutePath)
}

dependencies {
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.11.0")
    testImplementation("junit:junit:4.13.2")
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
