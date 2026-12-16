plugins {
    id("com.android.library")
    id("com.vanniktech.maven.publish")
}

// Maven Central: org.goldenquran. JitPack sets GROUP to its own (com.github.Golden-Quran).
group = providers.environmentVariable("GROUP").orElse("org.goldenquran").get()
version = providers.environmentVariable("VERSION").orElse("0.4.6").get()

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

// Maven Central: `./gradlew :tasmee:publishToMavenCentral` from the Mac, with
// mavenCentralUsername / mavenCentralPassword (a Central Portal user token) and
// signing.gnupg.keyName / signing.gnupg.passphrase in ~/.gradle/gradle.properties.
// JitPack runs publishToMavenLocal, which needs neither.
mavenPublishing {
    publishToMavenCentral()
    if (providers.gradleProperty("signing.gnupg.keyName").isPresent) signAllPublications()
    coordinates(group.toString(), "tasmee-engine", version.toString())
    pom {
        name.set("Tasmee engine")
        description.set("Hear a Quran recitation and mark its mistakes word by word, offline, on the device.")
        inceptionYear.set("2026")
        url.set("https://github.com/Golden-Quran/tasmee-engine")
        licenses {
            license {
                name.set("The Unlicense (code)")
                url.set("https://unlicense.org/")
            }
            license {
                name.set("CC BY-SA 4.0 (model, MODEL_LICENSE.md)")
                url.set("https://creativecommons.org/licenses/by-sa/4.0/")
            }
        }
        developers {
            developer {
                id.set("golden-quran")
                name.set("Golden Quran")
                url.set("https://goldenquran.org")
            }
        }
        scm {
            url.set("https://github.com/Golden-Quran/tasmee-engine")
            connection.set("scm:git:https://github.com/Golden-Quran/tasmee-engine.git")
            developerConnection.set("scm:git:ssh://git@github.com/Golden-Quran/tasmee-engine.git")
        }
    }
}
if (providers.gradleProperty("signing.gnupg.keyName").isPresent) {
    plugins.withId("signing") { extensions.getByType<org.gradle.plugins.signing.SigningExtension>().useGpgCmd() }
}
