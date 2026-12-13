pluginManagement {
    repositories {
        google()
        mavenCentral()
        gradlePluginPortal()
    }
}
dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {
        google()
        mavenCentral()
    }
}
rootProject.name = "tasmee-engine"
include(":tasmee")
project(":tasmee").projectDir = file("android/tasmee")
include(":tasmee-model")
project(":tasmee-model").projectDir = file("android/tasmee-model")
