#!/usr/bin/env python3
"""Host-side zero-ADB release gate for Rawstock.

Prevents the exact regression classes observed in v21-v25:
1. SettingsSheetController missing/renamed build() or stripped by R8 (v22 launch crash).
2. Kotlin DevelopRecipe JSON drifting from Rust cam-core::recipe::DevelopRecipe (v24 AutoTune failure).
3. AutoTune silently defaulting recommended_f16=true or mischecking missing `"ok"` field (v24/v25 audits).
4. HeicHwEncoder multiplying KEY_STRIDE (bytes) by bytesPerSample on P010 codecs.
5. JNI symbol drift (exact GLOBAL DEFAULT symbol match + APK .so hash match), 16KB align, v3 signing.
"""
import argparse
import hashlib
import os
import pathlib
import re
import subprocess
import sys
import zipfile


def fail(msg: str) -> None:
    print(f"[FAIL] {msg}", file=sys.stderr)
    sys.exit(1)


def ok(msg: str) -> None:
    print(f"[ OK ] {msg}")


def strip_kotlin_comments(src: str) -> str:
    return re.sub(
        r'"(?:\\.|[^"\\])*"|/\*.*?\*/|//[^\n]*',
        lambda m: m.group(0) if m.group(0).startswith('"') else "",
        src,
        flags=re.S,
    )


def check_source_contracts(repo: pathlib.Path) -> None:
    main_kt = strip_kotlin_comments((repo / "android/app/src/main/java/dev/rawstock/cam/MainActivity.kt").read_text())
    sheet_kt = strip_kotlin_comments((repo / "android/app/src/main/java/dev/rawstock/cam/SettingsSheetController.kt").read_text())
    autotune_kt = strip_kotlin_comments((repo / "android/app/src/main/java/dev/rawstock/cam/AutoTuneEngine.kt").read_text())
    heic_kt = strip_kotlin_comments((repo / "android/app/src/main/java/dev/rawstock/cam/HeicHwEncoder.kt").read_text())
    recipe_rs = (repo / "crates/cam-core/src/recipe.rs").read_text()
    context_rs_path = repo / "crates/cam-gpu/src/context.rs"
    pipeline_rs = (
        context_rs_path.read_text()
        if context_rs_path.exists()
        else (repo / "crates/cam-gpu/src/pipeline.rs").read_text()
    )

    # 1. SettingsSheetController.build() must exist and be called from MainActivity
    if "fun build(" not in sheet_kt:
        fail("SettingsSheetController.kt no longer defines fun build() — update gate or verify init invariant!")
    if "settingsSheet.build()" not in main_kt:
        fail("MainActivity.kt does not call settingsSheet.build() — deterministic launch crash!")
    ok("SettingsSheetController.build() exists and is called from MainActivity.kt")

    # 2. Per-field attribute parsing for Rust DevelopRecipe (no cross-field lookback bleed!)
    m = re.search(r"pub struct DevelopRecipe \{(.*?)\n\}", recipe_rs, re.S)
    if not m:
        fail("Could not locate pub struct DevelopRecipe in recipe.rs")
    required_fields = []
    has_default = False
    rename_override = None
    for raw in m.group(1).splitlines():
        line = raw.strip()
        if not line or line.startswith("//"):
            continue
        if line.startswith("#["):
            if "serde(" in line and "default" in line:
                has_default = True
            rm = re.search(r'rename\s*=\s*"([^"]+)"', line)
            if rm:
                rename_override = rm.group(1)
            continue
        fm = re.match(r"pub ([a-z0-9_]+)\s*:", line)
        if fm:
            if not has_default:
                required_fields.append(rename_override or fm.group(1))
            has_default = False
            rename_override = None
    if not required_fields:
        fail("DevelopRecipe parser extracted 0 required fields!")

    hm = re.search(r"private fun buildDevelopRecipeJson\b.*?\n    \}", main_kt, re.S)
    if not hm:
        fail("MainActivity.kt missing shared buildDevelopRecipeJson helper")
    helper_body = hm.group(0)
    missing = [f for f in required_fields if not re.search(rf'\bput\(\s*"{re.escape(f)}"\s*,', helper_body)]
    if missing:
        fail(f"buildDevelopRecipeJson missing required Rust DevelopRecipe fields: {missing}")

    # Verify both onRunAutoTune and capture path call buildDevelopRecipeJson(
    auto_block = re.search(r"fun onRunAutoTune\b.*?\n    \}", main_kt, re.S)
    if not auto_block or "buildDevelopRecipeJson(" not in auto_block.group(0):
        fail("onRunAutoTune does not call shared buildDevelopRecipeJson()")
    non_def_calls = len(re.findall(r"buildDevelopRecipeJson\(", main_kt)) - 1
    if non_def_calls < 2:
        fail(f"Expected >=2 call sites of buildDevelopRecipeJson(, found {non_def_calls}")
    ok(f"DevelopRecipe contract matches ({len(required_fields)} required fields, {non_def_calls} call sites)")

    # 3. AutoTune FP16 safety & schema alignment with Rust F16BenchmarkReport
    if re.search(r'optBoolean\("recommended_f16",\s*true\)', autotune_kt):
        fail('AutoTuneEngine.kt still defaults optBoolean("recommended_f16", true)!')
    if re.search(r"\brecF16\s*=\s*true\b", autotune_kt):
        fail("AutoTuneEngine.kt sets recF16 = true!")
    f16_rep_m = re.search(r"pub struct F16BenchmarkReport \{(.*?)\n\}", pipeline_rs, re.S)
    if not f16_rep_m:
        fail("Could not locate pub struct F16BenchmarkReport in pipeline.rs")
    has_ok_in_rust = bool(re.search(r"\bpub ok\s*:", f16_rep_m.group(1)))
    if not has_ok_in_rust and re.search(r'optBoolean\("ok",\s*false\)', autotune_kt):
        fail('AutoTuneEngine.kt uses optBoolean("ok", false) while F16BenchmarkReport omits "ok"!')
    if 'has("f16_supported")' not in autotune_kt or 'optBoolean("f16_supported", false)' not in autotune_kt:
        fail("AutoTuneEngine.kt must gate FP16 on f16_supported presence & true value!")
    ok("AutoTuneEngine.kt matches F16BenchmarkReport schema and fails closed to FP32")

    # 4. HeicHwEncoder Kotlin resolveStrideBytes check (note: structural check; JVM test recommended when Gradle JUnit added)
    rm = re.search(r"internal fun resolveStrideBytes\(.*?\n    \}", heic_kt, re.S)
    if not rm:
        fail("HeicHwEncoder.kt missing internal fun resolveStrideBytes()")
    rs_body = rm.group(0)
    if "rawStride >= rowBytes -> rawStride" not in rs_body or "rawStride >= w -> rawStride * bytesPerSample" not in rs_body:
        fail("HeicHwEncoder.resolveStrideBytes() missing expected bytes-vs-samples branch logic!")
    ok("HeicHwEncoder.resolveStrideBytes() Kotlin branch contract verified (bytes >= rowBytes, samples >= w)")

    # 5. Cross-language colorimetry single-source-of-truth parity gate (`cam-colorimetry` -> WGSL/Kotlin/Python)
    cargo_bin = os.path.expanduser("~/.cargo/bin/cargo")
    if not pathlib.Path(cargo_bin).exists():
        cargo_bin = "cargo"
    parity = subprocess.run(
        [cargo_bin, "run", "-p", "cam-colorimetry", "--bin", "emit_colorimetry", "--", "--check"],
        cwd=str(repo),
        capture_output=True,
        text=True,
    )
    if parity.returncode != 0:
        fail(f"cam-colorimetry generated parity check FAILED:\n{parity.stdout}\n{parity.stderr}")
    ok("cam-colorimetry cross-language parity check passed (WGSL / Kotlin / Python in sync)")

    # 6. Cargo.toml vs Android build.gradle.kts version parity
    cargo_toml = (repo / "Cargo.toml").read_text()
    gradle_kts = (repo / "android/app/build.gradle.kts").read_text()
    cm = re.search(r'^version\s*=\s*"([^"]+)"', cargo_toml, re.M)
    gm = re.search(r'versionName\s*=\s*"([^"]+)"', gradle_kts)
    if not cm or not gm:
        fail("Could not extract version from Cargo.toml or android/app/build.gradle.kts")
    if cm.group(1) != gm.group(1):
        fail(f"Version drift: Cargo.toml={cm.group(1)} vs build.gradle.kts={gm.group(1)}")
    ok(f"Workspace version parity verified ({cm.group(1)})")

    # 7. Clean-room repo hygiene: zero tracked proprietary/binary artifacts & mandatory .gitignore patterns
    gitignore_lines = {l.strip() for l in (repo / ".gitignore").read_text().splitlines() if l.strip()}
    for pat in ("*.cube", "*.dcp", "*.icm", "*.icc", "*.xmp", "*.costyle", "*.so", "*.apk", "*.jks", "android/app/src/main/assets/luts/spectral/", "__pycache__/"):
        if pat not in gitignore_lines:
            fail(f".gitignore missing global clean-room pattern: {pat}")
    tracked = subprocess.check_output(["git", "ls-files"], cwd=str(repo), text=True).splitlines()
    forbidden_ext = (".cube", ".dcp", ".icm", ".icc", ".xmp", ".costyle", ".so", ".apk", ".jks", ".keystore", ".pyc")
    leaked = [p for p in tracked if p.lower().endswith(forbidden_ext) or "__pycache__" in p]
    if leaked:
        fail(f"Clean-room violation — tracked forbidden files in git: {leaked}")
    ok("Clean-room git hygiene verified (0 forbidden tracked files, global .gitignore guards active)")

    # 8. Adreno 840 QGLC shader compiler safety gate (prevents v1.5.0-v1.5.2 sr2x SIGSEGV at 0x2d0)
    shader_dir = repo / "crates/cam-gpu/shaders"
    wgsl_files = sorted(shader_dir.glob("*.wgsl"))
    if len(wgsl_files) < 12:
        fail(f"Expected >= 12 WGSL shaders in {shader_dir}, found {len(wgsl_files)}")
    for wf in wgsl_files:
        wtxt = wf.read_text(encoding="utf-8")
        is_pass1 = wf.name.startswith("pass1_")
        if re.search(r"^\s*var<workgroup>\s+[A-Za-z0-9_]+\s*:\s*array<u32\s*,", wtxt, re.M):
            fail(f"Adreno QGLC hazard: scalar array<u32, N> WGSM scratch alias in {wf.name}")
        if not is_pass1:
            for li, raw_l in enumerate(wtxt.splitlines(), 1):
                code = raw_l.split("//", 1)[0]
                if "bitcast<" in code:
                    fail(f"Adreno QGLC hazard: bitcast aliasing at {wf.name}:{li}")
        if wf.name.startswith("sr2x_") or wf.name.startswith("burst_merge_"):
            if re.search(r"^\s*var\s+[A-Za-z0-9_]+\s*=\s*array<", wtxt, re.M):
                fail(f"Adreno QGLC hazard: function-local array var in {wf.name}")
        # Forbid workgroupBarrier() inside any for/while loop in all shaders
        loop_depth = 0
        brace_depth = 0
        loop_stack = []
        for li, raw_l in enumerate(wtxt.splitlines(), 1):
            code = raw_l.split("//", 1)[0]
            st = code.strip()
            if re.match(r"^(for|while)\s*\(|^loop\b", st):
                loop_depth += 1
                loop_stack.append(brace_depth)
            if loop_depth > 0 and "workgroupBarrier()" in st:
                fail(f"Adreno QGLC hazard: workgroupBarrier() inside loop at {wf.name}:{li}")
            for ch in code:
                if ch == "{":
                    brace_depth += 1
                elif ch == "}":
                    brace_depth -= 1
                    while loop_stack and loop_stack[-1] == brace_depth:
                        loop_stack.pop()
                        loop_depth -= 1
    ok(f"Adreno QGLC shader safety gate passed ({len(wgsl_files)} WGSL shaders: 0 scratch aliases, 0 loop barriers, 0 SR2x/merge local arrays)")

    # 9. CAM-04 viewfinder-to-still color/tone sync contract (blocks 33ms hard-drop regression)
    cap_seq_kt = strip_kotlin_comments((repo / "android/app/src/main/java/dev/rawstock/cam/CaptureSequencer.kt").read_text())
    gl_prev_kt = strip_kotlin_comments((repo / "android/app/src/main/java/dev/rawstock/cam/GlZeroCopyPreview.kt").read_text())
    for m_delta in re.finditer(r"maxDeltaNs\s*=\s*([0-9_]+)L", cap_seq_kt):
        val_ns = int(m_delta.group(1).replace("_", ""))
        if val_ns < 250_000_000:
            fail(f"CAM-04 VF sync regression: CaptureSequencer.kt sets maxDeltaNs={val_ns} (< 250 ms; SM8850 still delta is ~210-220 ms)!")
    if "capturePreLutToneSnapshot(" not in gl_prev_kt or "freshestMonoAge" not in gl_prev_kt:
        fail("CAM-04 VF sync regression: GlZeroCopyPreview.selectBestVfToneSnapshot missing mono-time/on-demand fallback!")
    if cap_seq_kt.count("colorAssist.onCaptureStarted()") < 2:
        fail("CAM-04 VF sync regression: CaptureSequencer.kt must pre-enqueue VF snapshot before submission AND on onCaptureStarted!")
    ok("CAM-04 viewfinder-to-still color/tone sync contract verified (maxDeltaNs >= 250 ms + pre-submit + fallback)")

    # 10. Burst base-first anchoring & incremental align-wait integrity gate
    dev_exec_kt = strip_kotlin_comments((repo / "android/app/src/main/java/dev/rawstock/cam/StillDevelopExecutor.kt").read_text())
    if "tag?.isBase != false" not in cap_seq_kt or "deferredAlignPairs" not in cap_seq_kt:
        fail("Burst integrity regression: CaptureSequencer.kt must guard baseAnchorResult & frameIndex=0 against out-of-order short frames!")
    if "pushed < expectedPushed" not in dev_exec_kt or "alignBarrierFuture?.get(15_000L" not in dev_exec_kt:
        fail("Burst integrity regression: StillDevelopExecutor.kt must fail-closed on interrupted/incomplete BurstAlignSession waits!")
    ok("Burst base-first anchoring & incremental align-wait integrity verified")

    # 11. VendorKeyTrialController crash-blacklist recovery & isolation gate
    vk_kt = strip_kotlin_comments((repo / "android/app/src/main/java/dev/rawstock/cam/VendorKeyTrialController.kt").read_text())
    if "KEY_APP_VER_CODE" not in vk_kt or "wasLastBootEngineCrash" not in vk_kt:
        fail("VendorKeyTrialController.kt missing version-upgrade FAILED:crash healing or engine-crash isolation!")
    ok("VendorKeyTrialController upgrade-heal & engine-crash isolation verified")

    # 12. Cold-boot crash-resilience & unwind contract gate
    if 'panic = "unwind"' not in cargo_toml:
        fail('Cargo.toml [profile.release] must keep panic = "unwind" so JNI catch_unwind captures Rust panics!')
    if "isInitEngineTrying(" not in main_kt or "F16PolicyMode.FORCE_F32.wire" not in main_kt:
        fail("MainActivity.kt missing cold-boot initEngine crash-loop guard or pre-init FORCE_F32 clamp!")
    ok("Cold-boot crash-resilience & Rust unwind contract verified")

    # 13. v1.6.0 CAF zero-rescan AF contract (blocks CONTINUOUS_PICTURE -> AUTO forced VCM sweep regression)
    threea_kt = strip_kotlin_comments((repo / "android/app/src/main/java/dev/rawstock/cam/ThreeAController.kt").read_text())
    if "temporaryCaptureAfLockAuto" not in threea_kt or "temporaryCaptureAfLockCaf" not in threea_kt or "stayInCaf" not in threea_kt:
        fail("ThreeAController.kt missing split AUTO/CAF capture lock or CONTINUOUS_PICTURE fast path!")
    if "temporaryCaptureAfLockActive" in threea_kt:
        fail("ThreeAController.kt still uses legacy unified temporaryCaptureAfLockActive that forces AF_MODE_AUTO!")
    ok("v1.6.0 CAF zero-rescan AF contract verified (split AUTO/CAF lock + PASSIVE_FOCUSED fast path)")

    # 14. v1.6.0 RSS pool cap, extended ULTRA vkYield & dedicated MediaStore IO contract
    burst_kt = strip_kotlin_comments((repo / "android/app/src/main/java/dev/rawstock/cam/BurstCoordinator.kt").read_text())
    if "MAX_RAW_POOL_COUNT = 3" not in burst_kt:
        fail("BurstCoordinator.kt must cap MAX_RAW_POOL_COUNT = 3 (<= 96 MiB) to prevent 144 MiB ULTRA RSS bloat!")
    if "fun beginVulkanComputeYield(quietWindowMs: Long)" not in gl_prev_kt or "VK_YIELD_QUIET_HEAVY_MS" not in dev_exec_kt:
        fail("Extended ULTRA/SR2x Vulkan quiet window missing in GlZeroCopyPreview.kt / StillDevelopExecutor.kt!")
    if "rawstock-ms-io" not in dev_exec_kt:
        fail("StillDevelopExecutor.kt missing dedicated rawstock-ms-io MediaStore pre-insert executor!")
    ok("v1.6.0 RSS pool cap (<= 3 buffers), extended ULTRA vkYield (2000 ms), and rawstock-ms-io verified")

    # 15. v1.6.0 Pro UX safety contract (no accidental SINGLE tap-to-cancel & burst progress cap)
    shutter_kt = strip_kotlin_comments((repo / "android/app/src/main/java/dev/rawstock/cam/ShutterButtonView.kt").read_text())
    if "activeCaptureCancellable" not in main_kt or "elapsedMs < 350L" not in main_kt:
        fail("MainActivity.kt missing SINGLE tap-to-cancel guard (activeCaptureCancellable + >= 350 ms)!")
    if "progressDone + 0.85f" not in shutter_kt:
        fail("ShutterButtonView.kt missing per-frame timed-sweep cap (progressDone + 0.85f)!")
    ok("v1.6.0 Pro UX safety contract verified (SINGLE cancel guard + truthful burst progress ring)")

    # 16. v1.7.0 Rawstock Mono Pro opt-in isolation, dual-gate, and shader set contract
    if "mono_high_acutance" not in recipe_rs:
        fail("DevelopRecipe missing mono_high_acutance opt-in field!")
    if 'put("mono_high_acutance"' not in main_kt:
        fail("MainActivity.kt buildDevelopRecipeJson() missing mono_high_acutance!")
    if "onToggleMonoHighAcutance" not in sheet_kt:
        fail("SettingsSheetController.kt missing onToggleMonoHighAcutance action!")
    jni_rs = (repo / "crates/cam-android-jni/src/lib.rs").read_text(encoding="utf-8")
    if "is_mono_high_acutance_active" not in jni_rs or "push_mono_gpu_rgba_stripe" not in jni_rs or "pack_mono_rgb10a2_stripe_into_p010" not in jni_rs:
        fail("cam-android-jni missing Mono Pro dual-gate or fast-path JPEG/P010 wiring!")
    mono_wgsls = [
        "pass1_mono_rcd.wgsl", "pass1_mono_rcd_f16.wgsl",
        "sr2x_gather_aniso_mono.wgsl", "sr2x_gather_aniso_mono_f16.wgsl",
        "local_laplacian_optics_mono.wgsl", "local_laplacian_optics_mono_f16.wgsl",
        "pass2_mono_drt_lut.wgsl", "pass2_mono_drt_lut_f16.wgsl",
    ]
    missing_mono = [w for w in mono_wgsls if not (shader_dir / w).exists()]
    if missing_mono:
        fail(f"Missing dedicated Mono Pro WGSL shaders: {missing_mono}")
    # Verify NO lut_strength slider was added to Android UI (hard invariant)
    if re.search(r"lutStrengthSlider|lut_strength_slider", main_kt + sheet_kt):
        fail("Forbidden lut_strength slider detected in Android UI!")
    ok(f"v1.7.0 Mono Pro opt-in dual-gate, fast encoders, and {len(mono_wgsls)} dedicated shaders verified")

    # 17. v1.9.0 Overrideable Mono Pro denoise (default OFF), zero-pow fast sRGB->P3, :v4 FP16 stamp, and SR2x PSF fix
    prefs_kt = strip_kotlin_comments((repo / "android/app/src/main/java/dev/rawstock/cam/CameraPrefsStore.kt").read_text())
    mono_rs = (repo / "crates/cam-color/src/mono.rs").read_text(encoding="utf-8")
    if "val monoDenoiseLevel: Int = 0" not in prefs_kt or "effDenoiseLevel" not in main_kt:
        fail("v1.9.0 Overrideable Mono Pro denoise missing independent monoDenoiseLevel (default 0) or effDenoiseLevel resolver!")
    if "recipe.enable_chroma_denoise = false;" in jni_rs:
        fail("v1.9.0 Regression: cam-android-jni still hard-clobbers recipe.enable_chroma_denoise = false for Mono Pro!")
    if "MONO_DELTA_EV_DENOISE_CLAMP" not in mono_rs or "build_sr2x_effective_psf_7x7" not in mono_rs:
        fail("v1.9.0 Mono Pro denoise clamp or SR2x effective PSF deconvolution missing in cam-color/src/mono.rs!")
    if "FAST_SRGB_TO_P3_GLSL" not in gl_prev_kt or "OVERLAY_DRAW_INTERVAL_NS" not in gl_prev_kt:
        fail("v1.9.0 GlZeroCopyPreview missing zero-pow mediump sRGB->P3 path or overlay draw pacing!")
    if ":v10" not in main_kt:
        fail("v2.7.0 MainActivity missing :v10 FP16 self-test cache stamp bump covering v2.7.0 optics_lc_psf and burst_warp_src shader updates!")
    if "trimIdleGpuMemory" not in main_kt or "prewarmModePipelines" not in main_kt:
        fail("v1.9.0 MainActivity missing idle GPU trim or mode pipeline prewarm wiring!")
    ok("v1.9.0 Overrideable Mono-Denoise (default OFF), SR2x PSF, fast sRGB->P3, and idle trim/prewarm verified")

    # 18. v2.0.0 First-Principles Full-Stack Contract (split optics, async reclaim, mediump LUT, ETTR cap, Idle FSM, DR advisor, narrow ExposurePatch)
    split_optics = [
        "optics_tca.wgsl", "optics_tca_f16.wgsl",
        "optics_denoise_step1.wgsl", "optics_denoise_step1_f16.wgsl",
        "optics_denoise_atrous.wgsl", "optics_denoise_atrous_f16.wgsl",
        "optics_lc_psf.wgsl", "optics_lc_psf_f16.wgsl",
        "optics_psf_only.wgsl", "optics_psf_only_f16.wgsl",
    ]
    missing_split = [w for w in split_optics if not (shader_dir / w).exists()]
    if missing_split:
        fail(f"v2.0.0 Missing split color optics WGSL shaders: {missing_split}")
    if (shader_dir / "local_laplacian_optics.wgsl").exists() or (shader_dir / "local_laplacian_optics_f16.wgsl").exists():
        fail("v2.0.0 Legacy monolithic local_laplacian_optics*.wgsl must remain deleted!")
    if "rawstock-reclaim" not in jni_rs:
        fail("v2.0.0 cam-android-jni missing serialized rawstock-reclaim async Scudo worker!")
    if "TETRA_LUT_FAST_MEDIUMP_GLSL" not in gl_prev_kt:
        fail("v2.0.0 GlZeroCopyPreview missing mediump FP16 tetrahedral LUT fast shader!")
    diag_hud_kt = strip_kotlin_comments((repo / "android/app/src/main/java/dev/rawstock/cam/DiagnosticsHudController.kt").read_text())
    prog_ae_kt = strip_kotlin_comments((repo / "android/app/src/main/java/dev/rawstock/cam/ProgramAe.kt").read_text())
    exp_drawer_kt = strip_kotlin_comments((repo / "android/app/src/main/java/dev/rawstock/cam/ExposureDrawerController.kt").read_text())
    if "IdleLifecycleStateMachine" not in diag_hud_kt:
        fail("v2.0.0 DiagnosticsHudController missing unified IdleLifecycleStateMachine!")
    if "ettrPullbackCapEv" not in prog_ae_kt:
        fail("v2.0.0 ProgramAe missing mode/LOFIC/shadow-aware ettrPullbackCapEv!")
    if "ExposurePatch" not in exp_drawer_kt:
        fail("v2.0.0 ExposureDrawerController missing narrow ExposurePatch single-source-of-truth contract!")
    if "SceneDrAdvisor" not in main_kt or not (repo / "android/app/src/main/java/dev/rawstock/cam/SceneDrAdvisor.kt").exists():
        fail("v2.0.0 Missing SceneDrAdvisor wiring in MainActivity.kt!")
    ok("v2.0.0 First-Principles contract verified (10 split optics shaders, :v10 stamp, rawstock-reclaim, mediump LUT, ETTR cap, IdleFSM, ExposurePatch, SceneDrAdvisor)")

    # 19. v2.0.1 AsyncBandWorker Rayon stack-inversion deadlock guard
    jpeg_rs = (repo / "crates/cam-raw-io/src/jpeg.rs").read_text(encoding="utf-8")
    # Strip comments before scanning `rayon::join(...)` bodies for forbidden OS thread joins.
    jpeg_no_comments = re.sub(r"//[^\n]*", "", jpeg_rs)
    for m in re.finditer(r"rayon::join\s*\(", jpeg_no_comments):
        idx = m.end()
        depth = 1
        while idx < len(jpeg_no_comments) and depth > 0:
            ch = jpeg_no_comments[idx]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            idx += 1
        body = jpeg_no_comments[m.end():idx]
        if "join_encoder" in body or re.search(r"\.\s*join\s*\(\s*\)", body):
            fail("v2.0.1 DEADLOCK REGRESSION: crates/cam-raw-io/src/jpeg.rs calls join_encoder() or thread::join() inside rayon::join(...)!")
    if "v201_async_band_worker_no_rayon_stack_inversion_deadlock" not in jpeg_rs:
        fail("v2.0.1 Missing multi-stripe AsyncBandWorker Rayon deadlock regression test in jpeg.rs!")
    ok("v2.0.1 AsyncBandWorker Rayon stack-inversion deadlock guard & regression test verified")

    # 20. v2.1.0 Real-device Adreno shader regression guards, workload-keyed thermal telemetry, CAF FOCUSED_LOCKED fast path & linearized SceneDrAdvisor
    for sr_name in (
        "sr2x_gather_aniso.wgsl",
        "sr2x_gather_aniso_f16.wgsl",
        "sr2x_gather_aniso_mono.wgsl",
        "sr2x_gather_aniso_mono_f16.wgsl",
    ):
        sr_src = (shader_dir / sr_name).read_text(encoding="utf-8")
        for bad_sr in ("same_noise_mask", "(!odd_x0 &&", "j_tile[64u", "inv_1_z2q"):
            if bad_sr in sr_src:
                fail(f"v2.1.0 Adreno VGPR regression reintroduced in {sr_name}: {bad_sr} must remain removed!")
    for p2_name in (
        "pass2_color_drt_lut.wgsl",
        "pass2_color_drt_lut_f16.wgsl",
        "pass2_mono_drt_lut.wgsl",
        "pass2_mono_drt_lut_f16.wgsl",
    ):
        p2_src = (shader_dir / p2_name).read_text(encoding="utf-8")
        for bad_sym in ("fast_pack4", "fast_luma_pack", "hal_wg", "adrc_wg", "ltm_wg"):
            if bad_sym in p2_src:
                fail(f"v2.1.0 Adreno Pass2 barrier/WGSM regression reintroduced in {p2_name}: {bad_sym}!")
    stripe_rs = (repo / "crates/cam-gpu/src/stripe.rs").read_text(encoding="utf-8")
    ctx_rs = (repo / "crates/cam-gpu/src/context.rs").read_text(encoding="utf-8")
    if "STAGE_OPTICS_MACRO_PYR" not in stripe_rs or "par_copy_from_mapped" not in ctx_rs:
        fail("v2.1.0 Missing STAGE_OPTICS_MACRO_PYR timestamp split or par_copy_from_mapped gainmap readback!")
    sess_kt = strip_kotlin_comments((repo / "android/app/src/main/java/dev/rawstock/cam/SessionConfigurator.kt").read_text())
    three_a_kt = strip_kotlin_comments((repo / "android/app/src/main/java/dev/rawstock/cam/ThreeAController.kt").read_text())
    dr_adv_kt = strip_kotlin_comments((repo / "android/app/src/main/java/dev/rawstock/cam/SceneDrAdvisor.kt").read_text())
    if "buildWorkloadVariant" not in sess_kt:
        fail("v2.1.0 SessionConfigurator ThermalHeadroomCache missing workload-variant stratification (buildWorkloadVariant)!")
    if "CONTROL_AF_STATE_FOCUSED_LOCKED" not in three_a_kt or "cafFocused" not in three_a_kt:
        fail("v2.1.0 ThreeAController missing FOCUSED_LOCKED CAF fast path (cafFocused)!")
    if "srgbToLinear" not in dr_adv_kt or "copyColorCurve" not in dr_adv_kt:
        fail("v2.1.0 SceneDrAdvisor missing linearized sRGB shadow lift or zero-alloc copyColorCurve!")
    ok("v2.1.0 Adreno shader regression guards, STAGE_OPTICS_MACRO_PYR, par_copy_from_mapped, workload-keyed thermal cache, CAF fast path & linearized SceneDrAdvisor verified")

    # 21. v2.2.0 Correctness-First Release Gate (21A-21J)
    hl_rs = (repo / "crates/cam-color/src/highlights.rs").read_text(encoding="utf-8")
    bm_rs = (repo / "crates/cam-color/src/burst_merge.rs").read_text(encoding="utf-8")
    rb_rs = (repo / "crates/cam-color/src/row_banding.rs").read_text(encoding="utf-8")
    op_rs = (repo / "crates/cam-gpu/src/optics_plan.rs").read_text(encoding="utf-8")
    parity_rs = (repo / "crates/cam-gpu/tests/gpu_parity_tests.rs").read_text(encoding="utf-8")
    # 21A: Monotonic highlight recovery across CPU Color/Mono + all Pass1 & SR2x FP32/FP16 shaders
    if "v220_r2_p0_01_adjacent_dn_all_clip_orders_and_p1_01_magenta_four_phases" not in hl_rs:
        fail("Gate 21A: highlights.rs missing v220_r2 adjacent-DN monotonicity & 4-phase magenta test!")
    for sh_name in (
        "pass1_raw_rcd_opposed.wgsl", "pass1_raw_rcd_opposed_f16.wgsl",
        "pass1_mono_rcd.wgsl", "pass1_mono_rcd_f16.wgsl",
        "sr2x_gather_aniso.wgsl", "sr2x_gather_aniso_f16.wgsl",
        "sr2x_gather_aniso_mono.wgsl", "sr2x_gather_aniso_mono_f16.wgsl",
    ):
        src = (shader_dir / sh_name).read_text(encoding="utf-8")
        if "g_from_rb = (g_hi + w_lo * g_lo) / (1.0 + w_lo)" not in src or "neutral_cap" not in src:
            fail(f"Gate 21A: {sh_name} missing monotonic g_from_rb or neutral_cap rolloff!")
        if "s_b > 0.01" in src or "sb > 0.01" in src:
            fail(f"Gate 21A: {sh_name} still contains discontinuous s_b > 0.01 cliff!")
    # 21B: Per-phase residual sat, zero-weight bilinear, 4-phase short cal, clipped-quad ghost, 2D peak, monotone HDR
    for sym in (
        "sum_sat", "shortest_ss", "SHORT_STITCH_SAT_U8_MIN", "shortest_phase_improves",
        "v220_r2_p0_02_fully_clipped_moving_ghost_disjoint_masks_has_any_sat_and_4phase_prior",
    ):
        if sym not in bm_rs:
            fail(f"Gate 21B: burst_merge.rs missing {sym}!")
    if "robust_p999_peak_2d" not in op_rs or "resolve_hdr_boost_stops" not in op_rs or "v220_r2_p0_1_stripe_align_pad_and_p1_06_translated_p999_and_monotone_hdr" not in op_rs:
        fail("Gate 21B: optics_plan.rs missing robust_p999_peak_2d, resolve_hdr_boost_stops, or r2 behavioral test!")
    # 21C: Calibrated SINGLE-first physical row banding (Fejér-9 + full-width cord/blind guards + compact-tail parity)
    for sym in (
        "estimate_row_banding_from_packed", "estimate_row_banding_from_u16",
        "v220_row_banding_zero_on_clean_flat_noise", "v220_r2_p1_09_full_width_cord_blinds_and_p1_10_compact_tail_parity",
    ):
        if sym not in rb_rs:
            fail(f"Gate 21C: row_banding.rs missing {sym}!")
    # 21D: Negative ETTR floor removal, fail-closed opt-in backlit pilot, clip-only stall fix
    cap_seq_kt = strip_kotlin_comments((repo / "android/app/src/main/java/dev/rawstock/cam/CaptureSequencer.kt").read_text())
    rad_bld_kt = strip_kotlin_comments((repo / "android/app/src/main/java/dev/rawstock/cam/RadiometryBuilder.kt").read_text())
    hw_prof_kt = strip_kotlin_comments((repo / "android/app/src/main/java/dev/rawstock/cam/HardwareProfiler.kt").read_text())
    if "planAsymmetricBacklitPush" not in prog_ae_kt or "pilot_disabled_by_default" not in prog_ae_kt or "coerceIn(-1.0f, 0.0f)" not in prog_ae_kt:
        fail("Gate 21D: ProgramAe.kt missing fail-closed planAsymmetricBacklitPush or zero-floor pullbackFloorEv!")
    if "coerceIn(-0.70f, -0.15f)" in prog_ae_kt or "coerceIn(-1.0f, -0.10f)" in prog_ae_kt:
        fail("Gate 21D: ProgramAe.kt still contains legacy -0.15/-0.10 negative ETTR floors!")
    if "|| (ettrClipPct >= 2.0f)" in cap_seq_kt:
        fail("Gate 21D: CaptureSequencer.kt still contains legacy clip-only AE_OFF stall bypass!")
    if "backlit_push_achieved_ev" not in rad_bld_kt or "unpushed_base_exposure_ns" not in rad_bld_kt or "vf_sensor_ts_valid" not in rad_bld_kt:
        fail("Gate 21D/21E: RadiometryBuilder.kt missing backlit_push_achieved_ev, unpushed_base_exposure_ns, or vf_sensor_ts_valid!")
    # 21E: Atomic VF snapshot pre-shutter preference, 250ms unified window, & explicit timestamp validity
    if "ring_pre_shutter" not in gl_prev_kt or "sensorTsValid" not in gl_prev_kt or "250_000_000L" not in cap_seq_kt:
        fail("Gate 21E: GlZeroCopyPreview.kt / CaptureSequencer.kt missing pre-shutter ring preference or unified 250ms window!")
    # 21F & 21G & 21I & 21J: Shadow-localized macro, SR2x continuous ramp (no unsound cull), streaming JPEG cap, Warp TS, Mono DR cue
    if "should_enable_macro_chroma_pyr_mode" not in op_rs or "macro_shadow_only" not in op_rs:
        fail("Gate 21F: optics_plan.rs missing should_enable_macro_chroma_pyr_mode or shadow-localized macro!")
    for sr_name in ("sr2x_gather_aniso.wgsl", "sr2x_gather_aniso_f16.wgsl", "sr2x_gather_aniso_mono.wgsl", "sr2x_gather_aniso_mono_f16.wgsl"):
        sr_src = (shader_dir / sr_name).read_text(encoding="utf-8")
        if "inverseSqrt(max(inv_r2, 1e-6))" not in sr_src or "src_avail_w" not in sr_src:
            fail(f"Gate 21G: {sr_name} missing continuous inverseSqrt(inv_r2) src_avail_w ramp!")
    sr2x_rs = (repo / "crates/cam-gpu/src/sr2x_gpu.rs").read_text(encoding="utf-8")
    if "band_ref_max < 0.45" in sr2x_rs:
        fail("Gate 21G: sr2x_gpu.rs still contains unsound host band_ref_max cull!")
    if "shrink_scan_capacity_for_streaming" not in jpeg_rs:
        fail("Gate 21I: jpeg.rs missing shrink_scan_capacity_for_streaming!")
    if "STAGE_OPTICS_WARP" not in stripe_rs or "MAX_TS_PAIRS: usize = 128" not in stripe_rs:
        fail("Gate 21J: stripe.rs missing STAGE_OPTICS_WARP or MAX_TS_PAIRS = 128!")
    if "rowBandingFallbackPct" not in hw_prof_kt or "vfSelectBranchCounts" not in hw_prof_kt:
        fail("Gate 21J: HardwareProfiler.kt missing rowBandingFallbackPct or vfSelectBranchCounts!")
    if "!monoProActive" in dr_adv_kt:
        fail("Gate 21J: SceneDrAdvisor.kt still suppresses extreme-DR cue for Mono Pro!")
    if "gpu_v220_r2_burst_1plus2_single_isolation_localized_macro_and_compact_tail" not in parity_rs:
        fail("Gate 21: gpu_parity_tests.rs missing v2.2.0 r2 burst-isolation, localized-macro & compact-tail test!")
    ok("v2.2.0 Gate 21 (21A-21J: monotonic highlights, P0-02 ghost guard, 2D histogram peak, SINGLE row banding, fail-closed pilot, atomic VF, localized shadow macro, SR2x ramp, Warp TS, telemetry, :v9 stamp) verified")

    # 22. v2.3.0 First-Principles Perf, Telemetry, B2 Lossless RAW10 & B3 IdealRAW Contract
    dev_rs = (repo / "crates/cam-gpu/src/develop.rs").read_text(encoding="utf-8")
    dev_mgr_kt = strip_kotlin_comments((repo / "android/app/src/main/java/dev/rawstock/cam/CameraDeviceManager.kt").read_text())
    lens_reg_kt = strip_kotlin_comments((repo / "android/app/src/main/java/dev/rawstock/cam/LensRegistry.kt").read_text())
    vkt_kt = strip_kotlin_comments((repo / "android/app/src/main/java/dev/rawstock/cam/VendorKeyTrialController.kt").read_text())
    macro_wgsl = (shader_dir / "chroma_macro_pyr.wgsl").read_text(encoding="utf-8")
    macro_f16_wgsl = (shader_dir / "chroma_macro_pyr_f16.wgsl").read_text(encoding="utf-8")
    if "HPM_SINGLE_12MP_GUARD_BYTES" not in op_rs or "HPM_SINGLE_12MP_SOLVER_BUDGET_BYTES" not in op_rs or "cands_desc.push(cur_h)" not in op_rs:
        fail("Gate 22A: optics_plan.rs missing unified 24 MiB HPM guard/solver or unbounded binary-search candidate grid!")
    if "estimate_row_banding_from_u16_strided" not in rb_rs or "fallback_low_snr" not in rb_rs:
        fail("Gate 22B: row_banding.rs missing strided u16 fast path or split fallback_low_snr!")
    if "align_cache_hit" not in bm_rs or "let first_init = self.active_ref_idx.is_none();" not in bm_rs:
        fail("Gate 22C: burst_merge.rs missing first-init-only eager normalization or align_cache_hit!")
    if "dst_buf1" in macro_wgsl or "dst_buf1" in macro_f16_wgsl:
        fail("Gate 22D: chroma_macro_pyr*.wgsl still contains dead dst_buf1 duplicate coarse write!")
    if "MAX_TS_PAIRS: usize = 128" not in stripe_rs or "STAGE_OPTICS_DENOISE_S2" not in stripe_rs or "collectRustPositiveMs" not in hw_prof_kt:
        fail("Gate 22E: stripe.rs / HardwareProfiler.kt missing per-dispatch GPU timestamps, MAX_TS_PAIRS = 128, or positive-only plan/finish CPU filter!")
    if "let force_fp32 = steep_mono_lut;" not in dev_rs or "SmoothMonoTest" not in parity_rs or "optics_denoise_step1_us > 0" not in parity_rs:
        fail("Gate 22F: develop.rs / gpu_parity_tests.rs missing A7a ULTRA hybrid FP16, SmoothMono 3x LSC parity, or non-vacuous TS assertions!")
    if "BITDEPTH_PREFS" not in vkt_kt or "observedGt10BitForLens" not in vkt_kt or "unconfirmed_no_effect" not in vkt_kt:
        fail("Gate 22G: VendorKeyTrialController.kt missing isolated BITDEPTH_PREFS, observedGt10BitForLens, or fail-closed IdealRAW delta predicate!")
    if "resolveEffectiveRawFormat" not in dev_mgr_kt or "pendingIszTrial" not in dev_mgr_kt or "raw10SupportedAtRawSize" not in lens_reg_kt or "allSessionKeys" not in lens_reg_kt:
        fail("Gate 22H: CameraDeviceManager/LensRegistry missing B2 RAW10 format guard, trial isolation, or unfiltered allSessionKeys!")
    if "onRawBitDepthExceeded" not in rad_bld_kt or "EnableIdealRAW" not in (repo / "android/app/src/main/java/dev/rawstock/cam/Camera2Controller.kt").read_text():
        fail("Gate 22I: RadiometryBuilder/Camera2Controller missing RAW10 bit-depth overflow alert or opt-in EnableIdealRAW!")
    ok("v2.3.0 Gate 22 (24 MiB HPM, unbounded bisection, row-banding fast path, first-init align cache, A6d pyr_orig, A7a Color+Mono 3x LSC FP16 + :v9, isolated BITDEPTH_PREFS RAW10 guard, fail-closed IdealRAW) verified")

    # 23. v2.4.0 Clean-Room Physical Spectral Film + Scene-Referred AppleLog Contract
    spectral_rs = (repo / "crates/cam-lut/src/spectral_film.rs").read_text(encoding="utf-8")
    cube_rs = (repo / "crates/cam-lut/src/cube.rs").read_text(encoding="utf-8")
    lut_cat_kt = strip_kotlin_comments((repo / "android/app/src/main/java/dev/rawstock/cam/LutCatalog.kt").read_text())
    if "#![forbid(unsafe_code)]" not in spectral_rs or "CalibratedSpectralFilm" not in spectral_rs:
        fail("Gate 23A: spectral_film.rs missing #![forbid(unsafe_code)] or CalibratedSpectralFilm!")
    if 'strip_prefix("rawstock_scene_log:")' not in cube_rs or "detected_log_space" not in cube_rs:
        fail("Gate 23B: cube.rs missing strict k100_scene_log: header parser or detected_log_space!")
    if "LutMode::LogShaper(log_space)" not in jni_rs or "new_float_array(11)" not in jni_rs:
        fail("Gate 23C: cam-android-jni missing LogShaper auto-promotion or 11-float getActiveLutInfo!")
    for sym in ("sceneLogLutProgs", "buildSceneLogFragmentShader", "APPLE_LOG_GAMMA", "P3_TO_REC2020_GLSL"):
        if sym not in gl_prev_kt:
            fail(f"Gate 23D: GlZeroCopyPreview.kt missing {sym}!")
    if "物理胶片" not in lut_cat_kt or "isLutSceneLog(" not in lut_cat_kt or "物理胶片" not in main_kt:
        fail("Gate 23E: LutCatalog.kt / MainActivity.kt missing 物理胶片 brand tab or isLutSceneLog!")
    ok("v2.4.0 Gate 23 (clean-room spectral_film, strict # rawstock_scene_log:, JNI LogShaper promotion, 11-float LUT info, GLSL T_std^-1 scene-log shader, 物理胶片 UI tab) verified")

    # 24. v2.4.1 Unified Profile Directory Maintenance & SAF Orphan Cleanup Contract
    pdm_kt = strip_kotlin_comments((repo / "android/app/src/main/java/dev/rawstock/cam/ProfileDirMaintainer.kt").read_text())
    bcg_kt = strip_kotlin_comments((repo / "android/app/src/main/java/dev/rawstock/cam/BootCrashGuard.kt").read_text())
    for sym in ("writeCanonicalFile", "runMaintenance", "isValidRawstockTreeUri", "cleanViaSafTree", "purgeArtifacts"):
        if sym not in pdm_kt:
            fail(f"Gate 24A: ProfileDirMaintainer.kt missing {sym}!")
    if "ProfileDirMaintainer.writeCanonicalFile" not in hw_prof_kt or "ProfileDirMaintainer.purgeArtifacts" not in hw_prof_kt:
        fail("Gate 24B: HardwareProfiler.kt must delegate to ProfileDirMaintainer!")
    if "ProfileDirMaintainer.writeCanonicalFile" not in bcg_kt or "harvestedCrashThisBoot" not in bcg_kt:
        fail("Gate 24C: BootCrashGuard.kt must delegate exports to ProfileDirMaintainer and track harvestedCrashThisBoot!")
    if "onMaintainProfileDir" not in sheet_kt or "onMaintainProfileDir" not in main_kt or "REQ_CLEAN_PROFILE_DIR" not in main_kt:
        fail("Gate 24D: SettingsSheetController.kt / MainActivity.kt missing onMaintainProfileDir or REQ_CLEAN_PROFILE_DIR!")
    ok("v2.4.1 Gate 24 (ProfileDirMaintainer unified overwrite, upgrade sweep, SAF orphan cleaner, UI hook) verified")

    # 25. v2.5.0 Anisotropic 2747K macro_pyr, lock-free cancellable FP16 prewarm, and Portra / Ektacolor Pro 800
    optics_rs = (repo / "crates/cam-color/src/optics.rs").read_text(encoding="utf-8")
    for sym in ("compute_ccm_chroma_var_scales", "resolve_macro_pyr_wb_and_decay_scale", "apply_chroma_macro_pyramid_localized_v2"):
        if sym not in optics_rs:
            fail(f"Gate 25A: optics.rs missing {sym}!")
    if "resolve_macro_pyr_wb_and_decay_scale" not in op_rs or "build_full_with_ccm_scales" not in op_rs:
        fail("Gate 25A: optics_plan.rs missing anisotropic macro_pyr wiring!")
    if "let force_fp32 = ultra ||" in ctx_rs:
        fail("Gate 25B: context.rs still contains stale prewarm `let force_fp32 = ultra ||` bug!")
    for sym in ("prewarm_mode_pipelines_cancellable", "try_trim_idle_arena", "PERSIST_LOCK", "PIPELINE_CACHE_RW", "create_cached_compute_pipeline"):
        if sym not in ctx_rs:
            fail(f"Gate 25B: context.rs missing {sym}!")
    for sym in ("CAPTURE_IN_FLIGHT", "CaptureInFlightGuard", "Arc<GpuContext>"):
        if sym not in jni_rs:
            fail(f"Gate 25B: cam-android-jni/src/lib.rs missing {sym}!")
    if "postDelayed(r, 1200L)" not in main_kt:
        fail("Gate 25B: MainActivity.kt missing 1200L prewarm debounce!")
    for sym in ("Portrait160", "Portrait400", "Portrait800", "StudioColor800", "dir_highlight_release"):
        if sym not in spectral_rs:
            fail(f"Gate 25C: spectral_film.rs missing {sym}!")
    for cname in (
        "spectral_portrait_160_p3.cube",
        "spectral_portrait_400_p3.cube",
        "spectral_portrait_800_p3.cube",
        "spectral_studio_color_800_p3.cube",
    ):
        if cname not in lut_cat_kt:
            fail(f"Gate 25C: LutCatalog.kt missing {cname}!")
    ok("v2.5.0 Gate 25 (anisotropic 2747K macro_pyr, lock-free cancellable FP16 prewarm, Portrait 160/400/800 + Studio Color 800) verified")

    # 26. v2.6.0 Editorial Scan 800 + Scene-Linear Anti-Halation & Organic ISO 800 Dye-Cloud Grain
    film_fx_rs = (repo / "crates/cam-color/src/film_fx.rs").read_text(encoding="utf-8")
    p2_rs = (repo / "crates/cam-gpu/src/pass2.rs").read_text(encoding="utf-8")
    p2_col_wgsl = (shader_dir / "pass2_color_drt_lut.wgsl").read_text(encoding="utf-8")
    p2_col_f16 = (shader_dir / "pass2_color_drt_lut_f16.wgsl").read_text(encoding="utf-8")
    if "EditorialScan800" not in spectral_rs or "spectral_editorial_scan_800_p3.cube" not in lut_cat_kt:
        fail("Gate 26A: missing EditorialScan800 stock or LutCatalog entry!")
    if "rawstock_film_fx:" not in cube_rs or "effective_film_halation" not in cube_rs or "is_film_halation_active" not in cube_rs:
        fail("Gate 26B: cube.rs missing strict # rawstock_film_fx: parser or helpers!")
    for sym in ("build_film_halation_grid_64x48", "pack_halation_into_ltm_pairs", "apply_film_grain_oetf"):
        if sym not in film_fx_rs:
            fail(f"Gate 26C: cam-color/src/film_fx.rs missing {sym}!")
    if "pub film_fx: [f32; 4]" not in p2_rs:
        fail("Gate 26D: pass2.rs Pass2Uniform missing film_fx: [f32; 4]!")
    for lbl, wgsl in (("pass2_color_drt_lut.wgsl", p2_col_wgsl), ("pass2_color_drt_lut_f16.wgsl", p2_col_f16)):
        if "sample_halation_64x48" not in wgsl or "apply_film_grain_oetf" not in wgsl or "final_rgb_pre_grain" not in wgsl:
            fail(f"Gate 26D: {lbl} missing film_fx halation/grain/pre_grain GainMap guard!")
        if "if (params.film_fx.x > 0.5)" not in wgsl or re.search(r"select\([^;]*sample_halation_64x48", wgsl):
            fail(f"Gate 26D: {lbl} must guard sample_halation_64x48 with short-circuiting if (params.film_fx.x > 0.5), never select()!")
    settings_kt = strip_kotlin_comments((repo / "android/app/src/main/java/dev/rawstock/cam/SettingsSheetController.kt").read_text())
    if 'put("enable_film_fx"' not in main_kt or "fun onToggleFilmFx()" not in settings_kt:
        fail("Gate 26E: Android missing enable_film_fx JSON plumbing or Settings toggle!")
    ok("v2.6.0 Gate 26 (Editorial Scan 800, # rawstock_film_fx:, film_fx.rs, Pass2 halation/grain, enable_film_fx toggle, :v10 stamp) verified")

    # 27. v2.7.0 HDR+ per-phase highlight continuity, lc_hdr_damp, pre-warp Hann merge + timestamps, peak_grid halation, UI/telemetry & HPM guard
    bm_rs = (repo / "crates/cam-color/src/burst_merge.rs").read_text(encoding="utf-8")
    for sym in ("wk_p", "w_ref_p", "sum_w_p", "has_disc_mixed_tap", "v270_hdr_smooth_lamp_radial_monotonicity_zero_contour_rings", "v270_hdr_50pct_occluder_mixed_edge_rejected"):
        if sym not in bm_rs:
            fail(f"Gate 27A: burst_merge.rs missing {sym}!")
    lc_f32 = (shader_dir / "optics_lc_psf.wgsl").read_text(encoding="utf-8")
    lc_f16 = (shader_dir / "optics_lc_psf_f16.wgsl").read_text(encoding="utf-8")
    for lbl, txt in (("optics.rs", optics_rs), ("optics_lc_psf.wgsl", lc_f32), ("optics_lc_psf_f16.wgsl", lc_f16)):
        if "lc_hdr_damp" not in txt:
            fail(f"Gate 27B: {lbl} missing lc_hdr_damp highlight dampening!")
    warp_f32 = shader_dir / "burst_warp_src.wgsl"
    warp_f16 = shader_dir / "burst_warp_src_f16.wgsl"
    if not warp_f32.exists() or not warp_f16.exists():
        fail("Gate 27C: missing burst_warp_src.wgsl or burst_warp_src_f16.wgsl!")
    bm_f32 = (shader_dir / "burst_merge_dct_wiener.wgsl").read_text(encoding="utf-8")
    bm_f16 = (shader_dir / "burst_merge_dct_wiener_f16.wgsl").read_text(encoding="utf-8")
    for lbl, wgsl in (("burst_merge_dct_wiener.wgsl", bm_f32), ("burst_merge_dct_wiener_f16.wgsl", bm_f16)):
        if "load_src_planar_f16" not in wgsl or "if (params.src_is_u16 == 2u)" not in wgsl:
            fail(f"Gate 27C: {lbl} missing short-circuiting planar-f16 pre-warp branch!")
        if re.search(r"select\([^;]*sample_src_same_cfa", wgsl):
            fail(f"Gate 27C: {lbl} must not call sample_src_same_cfa inside select()!")
    bm_gpu_rs = (repo / "crates/cam-gpu/src/burst_merge_gpu.rs").read_text(encoding="utf-8")
    arena_rs = (repo / "crates/cam-gpu/src/arena.rs").read_text(encoding="utf-8")
    for sym in ("merge_warped", "merge_ts"):
        if sym not in bm_gpu_rs or sym not in arena_rs:
            fail(f"Gate 27C: missing {sym} in burst_merge_gpu.rs or arena.rs!")
    if "assert_eq!(submits_issued" not in bm_gpu_rs:
        fail("Gate 27C: burst_merge_gpu.rs missing submit-advance assert_eq!")
    adrc_rs = (repo / "crates/cam-color/src/adrc.rs").read_text(encoding="utf-8")
    if "peak_grid_64x48" not in adrc_rs or "peak_grid_64x48" not in film_fx_rs:
        fail("Gate 27D: missing peak_grid_64x48 in adrc.rs or film_fx.rs!")
    dev_exec_kt = strip_kotlin_comments((repo / "android/app/src/main/java/dev/rawstock/cam/StillDevelopExecutor.kt").read_text())
    if "getAllLutFilmFxMeta" not in jni_rs or "filmDrawerFilmFxPill" not in main_kt or '"filmFxActive"' not in dev_exec_kt:
        fail("Gate 27D: missing getAllLutFilmFxMeta / filmDrawerFilmFxPill / filmFxActive telemetry!")
    if ":v10" not in main_kt:
        fail("Gate 27D: MainActivity.kt missing :v10 FP16 self-test stamp!")
    # 27E: HPM 12MP stripe budget guard invariant
    vals = [int(x.replace("_", "")) for x in re.findall(r"(\d[\d_]*)\s*\*\s*1024usize", op_rs)]
    if not vals or 9728 not in vals or 8704 not in vals:
        fail(f"Gate 27E: optics_plan.rs stripe budget constants changed unexpectedly: {vals}")
    if (9728 * 1024 * 20) // 8 > 24 * 1024 * 1024 or (8704 * 1024 * 20) // 8 > 24 * 1024 * 1024:
        fail("Gate 27E: HPM stripe budget exceeds 24 MiB guard!")
    ok("v2.7.0 Gate 27 (per-phase HDR+ continuity, lc_hdr_damp, pre-warp Hann merge + timestamps, peak_grid halation, filmFx UI/telemetry, :v10, HPM guard) verified")

    # 28. Desktop Film Suite (cam-desktop: structural verification of LrC DCP/XMP, C1 ICC v2, TIFF tiled/strip, 102MP FX, Lua quoting)
    dcp_rs = (repo / "crates/cam-desktop/src/dcp.rs").read_text(encoding="utf-8")
    xmp_rs = (repo / "crates/cam-desktop/src/xmp.rs").read_text(encoding="utf-8")
    icc_rs = (repo / "crates/cam-desktop/src/icc_c1.rs").read_text(encoding="utf-8")
    tiff_rs = (repo / "crates/cam-desktop/src/tiff_io.rs").read_text(encoding="utf-8")
    fx_rs = (repo / "crates/cam-desktop/src/desktop_fx.rs").read_text(encoding="utf-8")
    lua_src = (repo / "desktop/RawstockFilmFX.lrplugin/RawstockFilmFXExportServiceProvider.lua").read_text(encoding="utf-8")
    for name, src in (("dcp.rs", dcp_rs), ("xmp.rs", xmp_rs), ("icc_c1.rs", icc_rs), ("tiff_io.rs", tiff_rs), ("desktop_fx.rs", fx_rs)):
        if "#![forbid(unsafe_code)]" not in src:
            fail(f"Gate 28: crates/cam-desktop/src/{name} missing #![forbid(unsafe_code)]!")
    # 28A: DCP must emit required ColorMatrix1 + unscaled ForwardMatrix1 + identity ProfileToneCurve + DefaultBlackRender=1
    if "TAG_COLOR_MATRIX_1: u16 = 50721" not in dcp_rs or "TAG_FORWARD_MATRIX_1: u16 = 50964" not in dcp_rs or "TAG_BASELINE_EXPOSURE_OFFSET: u16 = 51109" not in dcp_rs or "1u32.to_le_bytes()" not in dcp_rs:
        fail("Gate 28A: dcp.rs missing required ColorMatrix1/ForwardMatrix1/BaselineExposureOffset/DefaultBlackRender=1 contract!")
    if "[0.0f32, 0.0f32, 1.0f32, 1.0f32]" not in dcp_rs:
        fail("Gate 28A: dcp.rs ProfileToneCurve is no longer strict linear identity [(0,0),(1,1)]!")
    # 28B: XMP must enforce kMaxDivisions3D=32, native Rec.2020 primaries, SupportsColor="True", ConvertToGrayscale="False", and Pass 2 parity
    if "DNG_RGB_TABLE_MAX_DIVISIONS_3D: usize = 32" not in xmp_rs or "DngPrimaries::Rec2020 as u32" not in xmp_rs or "prepare_lut_input_from_linear" not in xmp_rs:
        fail("Gate 28B: xmp.rs missing 32^3 DNG SDK bound, Rec.2020 primaries, or prepare_lut_input_from_linear parity!")
    if 'let mono_str = "False";' not in xmp_rs or 'let supports_color = "True";' not in xmp_rs:
        fail("Gate 28B: xmp.rs monochrome XMP flags drifted (must keep SupportsColor=True & ConvertToGrayscale=False)!")
    # 28C: Capture One ICC v2 must use PCS=XYZ with u1Fixed15 (32768.0, never 65535.0), AppleLog shaper, and wtpt-reconciled ColorSync tags
    if 'b"XYZ "' not in icc_rs or 'b"mft2"' not in icc_rs or "* 32768.0" not in icc_rs or "wtpt_s15[row] - sum" not in icc_rs or "apple_log_encode_f64" not in icc_rs:
        fail("Gate 28C: icc_c1.rs missing PCS=XYZ u1Fixed15 (32768.0), wtpt reconciliation, or AppleLog shaper!")
    # 28D: Desktop FX must early-return FxOnly before halation inside process_desktop_tiff, preserve wide-gamut Rec.2020, use area-weighted halation & isotropic grain; TIFF supports tiled + strip
    pdt_pos = fx_rs.find("pub fn process_desktop_tiff")
    pdt_body = fx_rs[pdt_pos:] if pdt_pos >= 0 else ""
    fx_idx = pdt_body.find("if cfg.mode == DesktopFxMode::FxOnly")
    ret_idx = pdt_body.find("return Ok(out);", fx_idx) if fx_idx >= 0 else -1
    hal_idx = pdt_body.find("compute_area_weighted_halation_grid(")
    if fx_idx < 0 or ret_idx < 0 or hal_idx < 0 or ret_idx > hal_idx or "isotropic_dye_cloud" not in fx_rs or "sample_grid_bilinear_centered" not in fx_rs:
        fail("Gate 28D: desktop_fx.rs missing FxOnly early-return before halation, area-weighted halation, or isotropic grain!")
    if "TAG_TILE_OFFSETS: u16 = 324" not in tiff_rs or "shellQuote(" not in lua_src:
        fail("Gate 28E: tiff_io.rs missing tiled TIFF support or LrC Lua plugin missing shellQuote sanitization!")
    ok("Gate 28 (cam-desktop structural contracts: DCP CM1/FM1/identity curve, XMP 32^3 Rec.2020, C1 ICC u1Fixed15+ColorSync, tiled TIFF, FxOnly guard, Lua shellQuote) verified")


    # 29. Open-source clean-room, secret, trademark, governance & Look Pack folder importer gate
    for req_file in ("NOTICE", "LICENSE-APACHE", "LICENSE-MIT", "README.md", ".github/workflows/ci.yml"):
        fp = repo / req_file
        if not fp.is_file() or fp.stat().st_size == 0:
            fail(f"Gate 29: missing or empty governance file: {req_file}")
    for sym in ("DocumentaryMatte", "UrbanSplitNeg", "DeepSilverMono", "CrispPositive"):
        if sym not in spectral_rs:
            fail(f"Gate 29: spectral_film.rs missing clean-room stock {sym}")
    if "pub const ALL: [Self; 14]" not in spectral_rs:
        fail("Gate 29: spectral_film.rs must define ALL: [Self; 14]")
    if "importUserCubeFolder" not in lut_cat_kt or "ACTION_OPEN_DOCUMENT_TREE" not in main_kt:
        fail("Gate 29: missing pure-SDK Look Pack folder batch .cube importer (DocumentsContract)")
    cam_rs = (repo / "crates/cam-desktop/src/camera.rs").read_text(encoding="utf-8")
    if "pub fn override_color_matrix(" not in cam_rs:
        fail("Gate 29: cam-desktop/src/camera.rs missing override_color_matrix hook")
    if "k100camlocal" in (repo / "android/app/build.gradle.kts").read_text(encoding="utf-8"):
        fail("Gate 29: hardcoded default keystore password found in build.gradle.kts")
    secret_pat = re.compile(r"/Users/|k100camlocal|fetch_fuji_luts|fetch_brand_luts")
    for rel in tracked:
        if rel == "scripts/verify_release_gate.py":
            continue
        fp = repo / rel
        if not fp.is_file():
            continue
        try:
            txt = fp.read_text(encoding="utf-8")
        except Exception:
            continue
        m_sec = secret_pat.search(txt)
        if m_sec:
            fail(f"Gate 29: forbidden secret/path/fetcher token '{m_sec.group(0)}' in {rel}")
    tm_pat = re.compile(r"(?i)\b(fuji|fujifilm|kodak|portra|ektacolor|ekta|frontier|sp-3000|leica|hasselblad|ricoh|velvia|provia|astia|acros|classic[ _-]?neg|classic[ _-]?chrome|t-grain|endura|supra|abpy)\b")
    scan_rel_prefixes = (
        "crates/cam-lut/",
        "android/app/src/main/java/",
        "android/app/src/main/res/",
        "crates/cam-desktop/src/lib.rs",
        "crates/cam-desktop/src/xmp.rs",
        "crates/cam-desktop/src/dcp.rs",
        "crates/cam-desktop/src/icc_c1.rs",
        "crates/cam-desktop/src/desktop_fx.rs",
        "crates/cam-desktop/src/tiff_io.rs",
        "README.md",
    )
    for rel in tracked:
        if not any(rel == pref or rel.startswith(pref) for pref in scan_rel_prefixes):
            continue
        fp = repo / rel
        if not fp.is_file():
            continue
        txt = fp.read_text(encoding="utf-8", errors="replace")
        for li, line in enumerate(txt.splitlines(), 1):
            m_tm = tm_pat.search(line)
            if m_tm:
                fail(f"Gate 29: forbidden brand trademark '{m_tm.group(0)}' at {rel}:{li}: {line.strip()[:100]}")
    ok("Gate 29 (open-source clean-room: NOTICE/CI, 14 spectral stocks, Look Pack SAF importer, override_color_matrix, 0 secrets/trademarks) verified")


def check_r8_usage(repo: pathlib.Path) -> None:
    usage = repo / "android/app/build/outputs/mapping/release/usage.txt"
    if not usage.exists() or usage.stat().st_size == 0:
        fail(f"R8 usage.txt missing or empty: {usage}")
    txt = usage.read_text(errors="replace")
    lines = txt.splitlines()
    for target in ("dev.rawstock.cam.SettingsSheetController",):
        in_cls = False
        for line in lines:
            stripped = line.strip()
            if line and not line[0].isspace():
                if stripped == target:
                    fail(f"R8 removed ENTIRE class {target} — launch crash!")
                in_cls = stripped == f"{target}:"
                continue
            if in_cls and re.search(r"\bbuild\(", stripped):
                fail(f"R8 stripped {target}.build() — launch crash risk!")
    ok("R8 usage.txt kept SettingsSheetController class and build() (all blocks scanned)")


def check_jni_symbols(repo: pathlib.Path, readelf: str) -> pathlib.Path:
    nb_kt = (repo / "android/app/src/main/java/dev/rawstock/cam/NativeBridge.kt").read_text()
    funs = re.findall(r"external fun ([A-Za-z0-9_]+)\(", nb_kt)
    so_path = repo / "android/app/src/main/jniLibs/arm64-v8a/librawstock.so"
    if not so_path.exists():
        fail(f"Missing {so_path}")
    out = subprocess.check_output([readelf, "-Ws", "--wide", str(so_path)], text=True)
    exported = set()
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 8 and parts[4] == "GLOBAL" and parts[6] != "UND":
            exported.add(parts[7])
    missing = [fn for fn in funs if f"Java_dev_rawstock_cam_NativeBridge_{fn}" not in exported]
    if missing:
        fail(f"librawstock.so missing GLOBAL defined JNI symbols: {missing}")
    ok(f"All {len(funs)} NativeBridge.kt external funs exported as GLOBAL defined symbols")
    return so_path


def check_apk(apk: pathlib.Path, expect_cubes: int, so_sha256: str, apksigner: str, zipalign: str) -> None:
    if not apk.exists():
        fail(f"APK missing: {apk}")
    with zipfile.ZipFile(apk) as z:
        cubes = [n for n in z.namelist() if n.endswith(".cube")]
        if len(cubes) != expect_cubes:
            fail(f"{apk.name}: expected {expect_cubes} .cube files, found {len(cubes)}")
        for cname in cubes:
            base_c = pathlib.PurePosixPath(cname).name.lower()
            if not base_c.startswith("spectral_") or base_c.endswith("_srgb.cube"):
                fail(f"{apk.name}: non-clean-room LUT packaged: {cname}")
            hdr = z.read(cname)[:1024].decode("utf-8", errors="replace")
            if "# DisplayP3" not in hdr:
                fail(f"{apk.name}: packaged LUT missing # DisplayP3 header: {cname}")
            if "# rawstock_no_bias" not in hdr:
                fail(f"{apk.name}: packaged LUT missing # rawstock_no_bias header (legacy linear-contrast LUT?): {cname}")
            if "LUT_3D_SIZE 33" not in hdr:
                fail(f"{apk.name}: packaged LUT is not 33^3: {cname}")
        has_attr = "assets/luts/spectral/MANIFEST.md" in z.namelist()
        if expect_cubes > 0 and not has_attr:
            fail(f"{apk.name}: missing assets/luts/spectral/MANIFEST.md for packaged spectral LUTs")
        if expect_cubes == 0 and has_attr:
            fail(f"{apk.name}: base APK must not package local MANIFEST.md")
        if expect_cubes > 0 and has_attr:
            attr_txt = z.read("assets/luts/spectral/MANIFEST.md").decode("utf-8", errors="replace")
            recorded = dict(re.findall(r"`([A-Za-z0-9_.-]+\.cube)`[^\n]*?sha256 `([0-9a-f]{64})`", attr_txt))
            for cname in cubes:
                base_c = pathlib.PurePosixPath(cname).name
                actual_sha = hashlib.sha256(z.read(cname)).hexdigest()
                if base_c not in recorded:
                    fail(f"{apk.name}: packaged LUT missing from MANIFEST.md: {base_c}")
                if recorded[base_c] != actual_sha:
                    fail(f"{apk.name}: MANIFEST.md sha256 mismatch for {base_c}: recorded={recorded[base_c]}, actual={actual_sha}")
        if "lib/arm64-v8a/librawstock.so" not in z.namelist():
            fail(f"{apk.name}: missing lib/arm64-v8a/librawstock.so")
        apk_so_sha = hashlib.sha256(z.read("lib/arm64-v8a/librawstock.so")).hexdigest()
        if apk_so_sha != so_sha256:
            fail(f"{apk.name}: packaged librawstock.so sha256 mismatch vs jniLibs!")
    apk_sha = hashlib.sha256(apk.read_bytes()).hexdigest()
    za = subprocess.run([zipalign, "-c", "-P", "16", "-v", "4", str(apk)], capture_output=True, text=True)
    if za.returncode != 0:
        fail(f"{apk.name}: zipalign 16KB check failed:\n{za.stderr}\n{za.stdout[-500:]}")
    env = os.environ.copy()
    if "JAVA_HOME" not in env:
        for cand in (
            "/opt/homebrew/opt/openjdk@21/libexec/openjdk.jdk/Contents/Home",
            "/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home",
            "/Library/Java/JavaVirtualMachines/temurin-21.jdk/Contents/Home",
        ):
            if pathlib.Path(cand).exists():
                env["JAVA_HOME"] = cand
                break
    sg = subprocess.run([apksigner, "verify", "--verbose", str(apk)], capture_output=True, text=True, env=env)
    if sg.returncode != 0 or "Verified using v3 scheme (APK Signature Scheme v3): true" not in sg.stdout:
        fail(f"{apk.name}: apksigner v3 verify failed:\n{sg.stdout}\n{sg.stderr}")
    ok(f"{apk.name}: {apk.stat().st_size / (1024*1024):.2f} MiB, cubes={len(cubes)} (100% MANIFEST sha256 match), .so hash OK, 16KB aligned, v3 signed, sha256={apk_sha}")


def main() -> None:
    default_repo = str(pathlib.Path(__file__).resolve().parent.parent)
    sdk_root = os.environ.get("ANDROID_SDK_ROOT") or os.environ.get("ANDROID_HOME") or ""
    ndk_home = os.environ.get("ANDROID_NDK_HOME") or (f"{sdk_root}/ndk/27.3.13750724" if sdk_root else "")
    default_readelf = f"{ndk_home}/toolchains/llvm/prebuilt/darwin-x86_64/bin/llvm-readelf" if ndk_home else "llvm-readelf"
    default_bt = f"{sdk_root}/build-tools/35.0.0" if sdk_root else ""
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=default_repo)
    ap.add_argument("--check-build", action="store_true")
    ap.add_argument("--base-apk")
    ap.add_argument("--apk")
    ap.add_argument("--expect-spectral-cubes", type=int, default=14)
    ap.add_argument("--expect-version-code", type=int)
    ap.add_argument("--expect-version-name")
    ap.add_argument("--readelf", default=default_readelf)
    ap.add_argument("--bt", default=default_bt)
    args = ap.parse_args()
    repo = pathlib.Path(args.repo)
    check_source_contracts(repo)
    if args.check_build:
        check_r8_usage(repo)
        if args.expect_version_code is not None or args.expect_version_name is not None:
            import json
            meta_path = repo / "android/app/build/outputs/apk/release/output-metadata.json"
            if not meta_path.exists():
                fail(f"output-metadata.json missing: {meta_path}")
            elems = json.loads(meta_path.read_text(encoding="utf-8")).get("elements", [])
            if not elems:
                fail("output-metadata.json has no elements")
            vc = elems[0].get("versionCode")
            vn = elems[0].get("versionName")
            if args.expect_version_code is not None and vc != args.expect_version_code:
                fail(f"versionCode mismatch: expected {args.expect_version_code}, got {vc}")
            if args.expect_version_name is not None and vn != args.expect_version_name:
                fail(f"versionName mismatch: expected {args.expect_version_name}, got {vn}")
            ok(f"APK version metadata: versionCode={vc}, versionName={vn}")
        so_path = check_jni_symbols(repo, args.readelf)
        so_sha = hashlib.sha256(so_path.read_bytes()).hexdigest()
        if args.base_apk:
            check_apk(pathlib.Path(args.base_apk), 0, so_sha, f"{args.bt}/apksigner", f"{args.bt}/zipalign")
        if args.apk:
            check_apk(pathlib.Path(args.apk), args.expect_spectral_cubes, so_sha, f"{args.bt}/apksigner", f"{args.bt}/zipalign")


if __name__ == "__main__":
    main()
