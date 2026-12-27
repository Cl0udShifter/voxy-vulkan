# Voxy Vulkan (Minecraft 26.4)

A fork of [Voxy](https://github.com/MCRcortex/voxy) updated for **Minecraft Java 26.4 (Fabric)** with a **native Vulkan renderer**, while keeping the original OpenGL renderer working in parallel.

Voxy is a Level-of-Detail (LoD) mod that extends your view distance far beyond normal Minecraft chunks by rendering distant terrain efficiently on the GPU. This project brings Voxy to Minecraft 26.4's Vulkan backend with full visual parity and Iris shaderpack support.

## What It Does

- **Automatic renderer detection**: Detects whether Minecraft 26.4 is running on Vulkan or OpenGL and selects the matching Voxy backend automatically, with no extra configuration required.
- **Full vanilla parity**: Distant terrain, water, clouds, fog and distance fade, ambient occlusion (SSAO), biome tinting, weather (rain and thunder), and all dimensions (Overworld, Nether, and The End) look and behave like the OpenGL version.
- **Iris shaderpack support on Vulkan**: Works with Voxy-compatible shaderpacks (tested with `ComplementaryReimagined_r5.10.1.zip`), including live shader reloading, toggling shaders on and off, and window resizing.
- **High performance**: Designed to run directly on the GPU without OpenGL translation overhead. On an RTX 4070 (Linux, Vulkan), vanilla LOD rendering runs at 800-1000+ FPS with fast LOD loading.
- **Same world data**: Uses the exact same Voxy world storage format as the standard mod, so existing worlds and LOD caches work without conversion.

## Requirements

- **Minecraft**: Java Edition `26.4` (Fabric Loader)
- **Java**: 25 or newer (standard for Minecraft 26.4)
- **Operating System**: Windows or Linux (a single `.jar` works on both)
- **Graphics**: A GPU and driver supporting Vulkan 1.2
- **Required mod**: Sodium `0.9.4` (for Minecraft 26.4)
- **Optional mods**:
  - Iris `1.12.4` (for shaderpacks that support Voxy)
  - Voxygen (optional companion mod to generate chunks in the background so Voxy can build LODs for unexplored areas)

## Installation

No compilation is needed. The same `.jar` file works on both **Windows** and **Linux**.

1. Install Fabric for Minecraft `26.4` along with Sodium (and Iris if you use shaders).
2. Download `voxy-0.2.21-beta+mc26.4.jar` from the [Latest Release](https://github.com/Cl0udShifter/voxy-vulkan/releases/latest).
3. Place the `.jar` file into your Minecraft instance's `mods/` folder.
4. Launch the game. Voxy will automatically use its Vulkan renderer when Minecraft runs on Vulkan, or its OpenGL renderer when running on OpenGL.

## Tested Environment

- **GPU**: NVIDIA GeForce RTX 4070 (12 GB)
- **OS**: Linux (Arch / CachyOS, Wayland)
- **Driver**: NVIDIA 620.85.02 (Vulkan 1.4)
- **Shaderpack**: `ComplementaryReimagined_r5.10.1.zip` with Iris `1.12.4`

Other GPUs (AMD and Intel) supporting Vulkan 1.2 should also work, though feedback and issue reports on non-NVIDIA hardware are welcome.

## Development Progress

All planned milestones (Milestones 0 through 5) are complete:

- **Milestone 0**: Backend detection, Vulkan capability checks, and safe startup on Minecraft 26.4.
- **Milestone 1**: Core Vulkan memory, staging streams, and runtime shader compilation.
- **Milestone 2**: GPU culling and LOD traversal pipeline.
- **Milestone 3**: Full vanilla LOD rendering on Vulkan (water, clouds, fog/fade, SSAO, and performance tuning).
- **Milestone 4**: Iris 1.12.4 shaderpack integration on Vulkan.
- **Milestone 5**: Stability, window resizing, shader reload/toggle, weather, dimension switching, and LOD upload optimizations.

For the detailed milestone log, see [docs/ROADMAP.md](docs/ROADMAP.md).

## Reporting Issues

If you run into a visual glitch or crash on Vulkan, you can enable Vulkan validation logging by adding the following JVM argument in your launcher:

```text
-Dvoxy.vkValidation=true
```

Note: Leave this flag disabled during normal gameplay, as Vulkan validation layers significantly reduce FPS and slow down LOD loading. Only use it when collecting logs for a bug report, and attach `logs/latest.log` along with your GPU model and driver version.

## Credits

- **MCRcortex** for creating [Voxy](https://github.com/MCRcortex/voxy).
- The **Sodium** and **Iris** teams for their rendering and shader frameworks on Minecraft 26.4.

<details>
<summary>Optional: Building from source (for developers)</summary>

```bash
git clone https://github.com/Cl0udShifter/voxy-vulkan.git
cd voxy-vulkan
./gradlew build
```

The compiled mod will be placed in `build/libs/` (use the main `voxy-*.jar`, not `-sources.jar`).

</details>
