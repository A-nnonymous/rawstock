# Local patch to `wgpu-hal 31.0.1`

Upstream files: `src/lib.rs`, `src/vulkan/adapter.rs`.

## Changes
1. **`VK_KHR_16bit_storage` Vulkan 1.1+ core query** (`adapter.rs:2377`):
   Add `capabilities.device_api_version >= vk::API_VERSION_1_1 ||` so Vulkan 1.1+
   drivers omitting the legacy extension string still populate `_16bit_storage`.
   Also guard the Vulkan 1.0 legacy extension push (`adapter.rs:1442`) with
   `self.supports_extension(khr::_16bit_storage::NAME)`.
2. **Raw Vulkan FP16 feature-bit diagnostic probe** (`src/lib.rs`, `adapter.rs:1036-1051`):
   Export `rawstock_set_vulkan_f16_probe` / `rawstock_get_vulkan_f16_probe` (backed by a
   `Mutex<String>` so multi-adapter hosts never return stale data) recording
   `api`, `ext_f16_i8`, `ext_16b`, `f16_s`, `f16`, `b16_s`, `sb16`, `usb16`,
   `sio16`, and `pure_alu`.
3. **Pure-ALU/WGSM `SHADER_F16` exposure & safe `_16bit_storage` forwarding** (`adapter.rs:560-578, 1057-1059`):
   Forward only the hardware-supported `sb16`/`usb16`/`sio16` bits into
   `VkDeviceCreateInfo` (skipping the pNext struct when all three are 0) and
   expose `Features::SHADER_F16` whenever `shader_float16 != 0`. Paired with
   `third_party/naga-31.0.1/PATCH.md`, which only emits `StorageBuffer16BitAccess`,
   `UniformAndStorageBuffer16BitAccess`, `StorageInputOutput16`, and
   `SPV_KHR_16bit_storage` when a shader actually places 16-bit types in those
   interface classes — legally unlocking native FP16 ALU + WGSM on SM8850
   Adreno 840 (`f16=1, sb16=1, usb16=0, sio16=0`).

`rawstock` keeps `USE_F16_COMPUTE` strictly opt-in (default `false`) with
automatic `request_device` and per-pipeline fallback to FP32.

License: Apache-2.0 OR MIT (unchanged from upstream `wgpu-hal`).
