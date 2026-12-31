# Local patch to `naga 31.0.1`

Upstream files: `src/back/spv/mod.rs`, `src/back/spv/writer.rs`.

## Problem
Upstream `naga 31.0.1` unconditionally emits `OpCapability StorageBuffer16BitAccess`,
`OpCapability UniformAndStorageBuffer16BitAccess`, and `OpExtension "SPV_KHR_16bit_storage"`
whenever *any* 16-bit float/int type appears in a module (even strictly in `Function`,
`Private`, or `Workgroup` storage classes). On Qualcomm Adreno 840 (SM8850), Vulkan
reports `shaderFloat16=1`, `storageBuffer16BitAccess=1`, `uniformAndStorageBuffer16BitAccess=0`,
and `storageInputOutput16=0`, so emitting `UniformAndStorageBuffer16BitAccess` violates
`VUID-VkShaderModuleCreateInfo-pCode-08740`.

## Change
Scan `ir_module.global_variables` (`Storage` / `Uniform`) and active entry-point
arguments/results (`uses_16bit_io`) before emitting SPIR-V types:
- Emit `StorageBuffer16BitAccess` only when a `Storage` binding contains a 16-bit scalar.
- Emit `UniformAndStorageBuffer16BitAccess` only when a `Uniform` binding contains a 16-bit scalar.
- Emit `StorageInputOutput16` only when `use_storage_input_output_16 && uses_16bit_io`.
- Emit `SPV_KHR_16bit_storage` only when at least one of those 16-bit interface capabilities is used.

License: Apache-2.0 OR MIT (unchanged from upstream `naga`).
