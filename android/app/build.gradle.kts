import java.util.Properties

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

val includeSpectralLuts = providers.gradleProperty("includeSpectralLuts")
    .map { it.toBoolean() }
    .orElse(true)
val skipRustBuild = providers.gradleProperty("skipRustBuild")
    .map { it.toBoolean() }
    .orElse(false)

val localProps = Properties().apply {
    val f = rootProject.file("local.properties")
    if (f.exists()) f.inputStream().use { load(it) }
}

val ksPath = (System.getenv("RAWSTOCK_KEYSTORE_PATH")
    ?: localProps.getProperty("rawstock.keystore.path")
    ?: "").trim()
val ksPass = (System.getenv("RAWSTOCK_KEYSTORE_PASS")
    ?: localProps.getProperty("rawstock.keystore.pass")
    ?: "").trim()
val keyAliasName = (System.getenv("RAWSTOCK_KEY_ALIAS")
    ?: localProps.getProperty("rawstock.key.alias")
    ?: "").trim()
val keyPass = (System.getenv("RAWSTOCK_KEY_PASS")
    ?: localProps.getProperty("rawstock.key.pass")
    ?: "").trim()

val hasReleaseSigning = ksPath.isNotEmpty() &&
    file(ksPath).isFile &&
    ksPass.isNotEmpty() &&
    keyAliasName.isNotEmpty() &&
    keyPass.isNotEmpty()

android {
    namespace = "dev.rawstock.cam"
    compileSdk = 35

    defaultConfig {
        applicationId = "dev.rawstock.cam"
        minSdk = 29
        targetSdk = 35
        versionCode = 1
        versionName = "0.1.0"
        ndk {
            abiFilters += listOf("arm64-v8a")
        }
    }

    if (hasReleaseSigning) {
        signingConfigs {
            create("release") {
                storeFile = file(ksPath)
                storePassword = ksPass
                keyAlias = keyAliasName
                keyPassword = keyPass
                enableV1Signing = false
                enableV2Signing = true
                enableV3Signing = true
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
            signingConfig = if (hasReleaseSigning) signingConfigs.getByName("release") else null
        }
    }

    packaging {
        jniLibs {
            useLegacyPackaging = false
        }
    }

    sourceSets {
        getByName("main") {
            assets.srcDirs("src/main/assets")
        }
    }

    androidResources {
        if (!includeSpectralLuts.get()) {
            ignoreAssetsPattern = "!.svn:!.git:!.ds_store:!*.scc:.*:!CVS:!thumbs.db:!picasa.ini:!*~:spectral"
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
}

val buildRustArm64 by tasks.registering {
    val workspaceDir = rootProject.projectDir.parentFile
    val outSo = file("src/main/jniLibs/arm64-v8a/librawstock.so")
    doLast {
        val home = System.getProperty("user.home")
        val cargoBin = file("$home/.cargo/bin/cargo").takeIf { it.isFile }?.absolutePath ?: "cargo"
        val sdkRoot = (System.getenv("ANDROID_SDK_ROOT")
            ?: System.getenv("ANDROID_HOME")
            ?: localProps.getProperty("sdk.dir")
            ?: "").trim()
        require(sdkRoot.isNotEmpty() && file(sdkRoot).isDirectory) {
            "ANDROID_SDK_ROOT, ANDROID_HOME, or local.properties sdk.dir must be set to build librawstock.so (or pass -PskipRustBuild=true)"
        }
        val ndkDir = System.getenv("ANDROID_NDK_HOME")?.trim()?.takeIf { it.isNotEmpty() }?.let { file(it) }
            ?: file("$sdkRoot/ndk").listFiles()?.filter { it.isDirectory }?.maxByOrNull { it.name }
            ?: error("Android NDK not found under $sdkRoot/ndk; set ANDROID_NDK_HOME")
        val prebuiltDir = file("${ndkDir.absolutePath}/toolchains/llvm/prebuilt")
            .listFiles()?.firstOrNull { it.isDirectory && file("${it.absolutePath}/bin").isDirectory }
            ?: error("LLVM prebuilt toolchain not found under ${ndkDir.absolutePath}/toolchains/llvm/prebuilt")
        val binDir = "${prebuiltDir.absolutePath}/bin"
        val clang = "$binDir/aarch64-linux-android29-clang"
        val ar = "$binDir/llvm-ar"
        require(file(clang).isFile) { "Missing NDK clang compiler: $clang" }

        exec {
            workingDir = workspaceDir
            environment("PATH", "$home/.cargo/bin:$binDir:" + (System.getenv("PATH") ?: ""))
            environment("CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER", clang)
            environment("CC_aarch64_linux_android", clang)
            environment("AR_aarch64_linux_android", ar)
            environment("RUSTFLAGS", "-C link-arg=-Wl,-z,max-page-size=16384")
            commandLine(
                cargoBin, "build", "--release",
                "--target", "aarch64-linux-android",
                "-p", "cam-android-jni"
            )
        }
        val builtSo = file("${workspaceDir.absolutePath}/target/aarch64-linux-android/release/librawstock.so")
        require(builtSo.isFile) { "Expected compiled JNI library at ${builtSo.absolutePath}" }
        outSo.parentFile.mkdirs()
        builtSo.copyTo(outSo, overwrite = true)
    }
}

tasks.named("preBuild") {
    if (!skipRustBuild.get()) {
        dependsOn(buildRustArm64)
    }
}

// ZERO Compose, ZERO Material3, ZERO AndroidX dependencies!
dependencies {
}
