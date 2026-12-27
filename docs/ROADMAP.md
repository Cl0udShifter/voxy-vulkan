# Voxy Vulkan Backend Roadmap (Minecraft 26.4)

Projeto incremental para construir um backend Vulkan 1.2 nativo para o Voxy no Minecraft 26.4 (RenderPearl + Sodium 0.9.4 + Iris 1.12.4), mantendo o backend OpenGL 26.4 funcionando em paralelo como referencia.

## Regra de execucao
Nenhum marco avanca antes de ser compilado, instalado na instancia real de testes (OnyxLauncher MC 26.4) e validado em jogo via logs e inspecao visual.

## Marcos

### Marco 0: Setup, Deteccao de Backend e Telemetria Vulkan (CONCLUIDO)
- [x] Criar repositorio `Cl0udShifter/voxy-vulkan` com baseline OpenGL 26.4 (`tag v0.2.21-mc26.4-gl`)
- [x] Detectar backend ativo do RenderPearl (`GlDevice` vs `VulkanDevice`)
- [x] Adicionar Mixin em `VulkanFeatureSets` para habilitar `drawIndirectCount` (Vulkan 1.2) e features opcionais (`shaderInt64`)
- [x] Criar `VulkanCapabilities` para consultar e logar capacidades do device, filas, VMA, subgroups e disponibilidade do `Shaderc`
- [x] Proteger mixins GL/Iris/Sodium para que o Minecraft 26.4 inicie e rode em Vulkan (com ou sem Iris) sem crashar
- **Resultado validado (RTX 4070, driver NVIDIA 620.85.02):** `drawIndirectCount=true`, `shaderInt64=true`, `subgroupArithmetic=true (size=32)`, `VMA=true`, `Shaderc=true`, `voxyVulkanReady=true`, zero erros com e sem Iris.

### Marco 1: Fundacao Vulkan e Compilacao SPIR-V (CONCLUIDO)
- [x] Criar wrappers de baixo nivel sobre `VulkanDevice` / VMA (`VkBuffer`, `VkImage`, `VkImageView`, `VkSampler`, destruicao diferida por timeline semaphore)
- [x] Implementar `VkUploadStream` e `VkDownloadStream` (persistent mapped VMA buffers + sincronizacao por submit)
- [x] Implementar compilador GLSL -> SPIR-V via `org.lwjgl.util.shaderc.Shaderc` + `VkComputePipeline` + `VkDescriptorAllocator`
- **Resultado validado com `-Dvoxy.vkValidation=true`:** `Marco 1 GPU self-test PASSED (compute SSBO: 256/256 ok, storage image: 4096/4096 ok, elapsed=113ms)`, zero erros/leaks nas Vulkan Validation Layers.

### Marco 2: Pipeline de Compute (Hi-Z, Traverser e Cleaner) (CONCLUIDO)
- [x] Portar shaders utilitarios (`memcpy`, `scatter`, `set`, `prefixsum`) para Vulkan GLSL / SPIR-V
- [x] Portar `HiZBuffer`, `HierarchicalOcclusionTraverser`, `NodeCleaner` e `MDIC` (`prep`, `cmdgen`, `buildtranslucents`) para `VkComputePipeline`
- [x] Validar toda a suite de compute em GPU real com Vulkan Validation Layers
- **Resultado validado com `-Dvoxy.vkValidation=true`:** `Marco 2 compute suite PASSED (prefixSum=1024/1024, scatter+memcpy=ok, HiZ(revZ)=ok, traversal=4/4 meshes, mdic(opaque=3, translucent=2), cleaner=ok, elapsed=69ms)`, zero erros nas Validation Layers.

### Marco 3: Renderizacao Vanilla Vulkan (sem Iris) (CONCLUIDO)
- [x] Portar `MDICSectionRenderer` usando `vkCmdDrawIndexedIndirectCount` com renderizacao temporal em 2 passes + Hardware Raster AABB Occlusion Culling (`fragmentStoresAndAtomics`)
- [x] Portar `ModelStore` (atlas 12288x8192 + readback Vulkan de `blocks.png`), `SSAO` (BASIC/BETTER/BEST 24 spp em Vulkan Compute) e composite/depth-reprojection para Vulkan
- [x] Integrar hooks do `DefaultChunkRenderer` / `LevelRenderer` (antes de `executeClassicTransparency` / `executeOit`) com `VulkanGpuTexture`, `VulkanCommandEncoder`, ring scratch slices zero-alloc e barreiras `sync2`
- **Resultado validado (RTX 4070):** paridade visual completa com OpenGL (agua, nuvens, SSAO 24 spp, biomas, fog/fade), 800-1000+ FPS em Vulkan (acima dos 600-800 FPS do OpenGL), zero leaks do Voxy nas Validation Layers.

### Marco 4: Integracao Iris 1.12.4 Vulkan (CONCLUIDO)
- [x] Mapear `VulkanRenderBackend`, `VulkanSamplerHeap`, `VulkanTextureState`, `VulkanShaderPatcher` e `VulkanPushConstants` do Iris 1.12.4
- [x] Implementar `VkIrisPipeline` para compilar e executar `voxy.json`, `voxy_opaque.glsl` e `voxy_translucent.glsl` em SPIR-V (MRT dinamico, blend states, TAA, `vxDepthTexOpaque` + `vxDepthTexTrans`, `VkBoundRenderer` + hooks Sodium)
- [x] Validar com `ComplementaryReimagined_r5.10.1.zip` (comparacao lado a lado OpenGL vs Vulkan com captura de buffers internos e video)
- **Resultado validado (RTX 4070):** paridade visual completa com OpenGL + `ComplementaryReimagined_r5.10.1.zip`, 0.00% de sobreposicao no stencil/depth_bound, zero erros do Voxy nas Vulkan Validation Layers.

### Marco 5: Polimento e Regressoes (CONCLUIDO)
- [x] Resize de janela, troca de dimensao (Overworld, Nether, The End), reload de shaders (R) e toggle ON/OFF (K)
- [x] Paridade visual em chuva, fog, agua/translucencia e sombras
- [x] Zero warnings/erros do Voxy nas Vulkan Validation Layers e zero vazamentos de recursos na saida limpa
- [x] Otimizacao do pipeline de upload de LODs e atlas de blocos (batching de copias, deteccao de memoria HOST_COHERENT, memcpy nativo e upload incremental de top-level nodes)
- **Resultado validado (RTX 4070):** todos os cenarios aprovados sem erros nas Vulkan Validation Layers e velocidade de carregamento de LODs equivalente ao OpenGL.
