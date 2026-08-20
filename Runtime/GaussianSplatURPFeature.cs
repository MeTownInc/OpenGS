#nullable enable
// SPDX-License-Identifier: MIT

#if GS_ENABLE_URP

#if !UNITY_6000_0_OR_NEWER
#error Unity Gaussian Splatting URP support only works in Unity 6 or later
#endif

using System;
using System.IO;
using UnityEngine;
using UnityEngine.Experimental.Rendering;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;
using UnityEngine.Rendering.RenderGraphModule;
using Unity.Profiling;
using Unity.Profiling.LowLevel;
using UnityEditor;
using Abecombe.GPUBufferOperators;

namespace GaussianSplatting.Runtime
{
    public enum CompositeMode
    {
        OriginColor,

        Translucent,

        Depth,

        Normal,

        NormalShading,

        Shadow,

        Relighting,
    }

    public class GaussianSplatURPFeature : ScriptableRendererFeature
    {
        public static bool DumpFlag { get; set; }

        [SerializeField]
        private CompositeMode m_CompositeMode = CompositeMode.OriginColor;

        [SerializeField]
        [Range(0f, 0.1f)]
        private float m_DepthBias = 0.0005f;

        #region Constants

        private const string GaussianSplatRTName = "_GaussianSplatRT";

        private const string GaussianDepthRTName = "_GaussianDepthRT";

        private const string GaussianLinearDepthRTName = "_GaussianLinearDepthRTName";

        private const string GaussianFilteredDepthRTName = "_GaussianFilteredDepthRTName";

        private const string PseudoNormalRTName = "_PseudoNormalRTName";

        #endregion

        #region Private Fields

        private GPURadixSort m_GPUSort;

        private GSShadowRenderPass? m_ShadowRenderPass;

        private GSSplatRenderPass? m_SplatRenderPass;

        private bool m_HasCamera;

        #endregion

        #region URP Render Feature Lifecycle

        public override void Create()
        {
            var resource = GraphicsSettings.GetRenderPipelineSettings<GaussianSplattingResources>();
            CreateRenderPass(resource);
        }

        private void CreateRenderPass(GaussianSplattingResources resources)
        {
            m_GPUSort = new GPURadixSort(resources.GPUSortShader, resources.GPUPrefixScanShader);

            m_ShadowRenderPass = new GSShadowRenderPass(
                resources.ShadowCompositeShader,
                resources.DepthGradientShader,
                m_GPUSort
            )
            {
                renderPassEvent = RenderPassEvent.AfterRenderingShadows,
            };
            m_SplatRenderPass = new GSSplatRenderPass(
                resources.CompositeShader,
                m_CompositeMode,
                m_DepthBias,
                m_GPUSort
            )
            {
                renderPassEvent = RenderPassEvent.BeforeRenderingTransparents,
            };
        }

        public override void OnCameraPreCull(ScriptableRenderer renderer, in CameraData cameraData)
        {
            ResetCameraState();

            if (cameraData.camera == null)
            {
                return;
            }

            ProcessSplatsForCamera(cameraData);
        }

        public override void AddRenderPasses(
            ScriptableRenderer renderer,
            ref RenderingData renderingData
        )
        {
            if (!ShouldAddRenderPass())
                return;

            if (m_CompositeMode != CompositeMode.OriginColor)
            {
                renderer.EnqueuePass(m_ShadowRenderPass);
            }
            renderer.EnqueuePass(m_SplatRenderPass);
        }

        protected override void Dispose(bool disposing)
        {
            m_ShadowRenderPass = null;
            m_SplatRenderPass = null;

            base.Dispose(disposing);
        }

        #endregion

        #region Camera Processing

        private void ResetCameraState()
        {
            m_HasCamera = false;
        }

        private void ProcessSplatsForCamera(CameraData cameraData)
        {
            var system = GaussianSplatRenderSystem.Instance;
            if (!system.GatherSplatsForCamera(cameraData.camera))
                return;

            m_HasCamera = true;
        }

        #endregion

        #region Render Pass Management

        private bool ShouldAddRenderPass()
        {
            return m_HasCamera;
        }

        #endregion

        #region Shadow Render Pass

        private sealed class GSShadowRenderPass : ScriptableRenderPass
        {
            private const string ProfilerTag = "GaussianSplatShadowRenderGraph";

            private static readonly ProfilingSampler s_profilingSampler = new(ProfilerTag);
            private readonly MaterialPropertyBlock m_GaussianSplattingMpb = new();

            private readonly Material _ShadowCompositeMaterial;
            private readonly Material _DepthGradientMaterial;
            private readonly GPURadixSort m_GPUSort;

            public GSShadowRenderPass(
                Shader shadowCompositeShader,
                Shader depthGradientShader,
                GPURadixSort gpuSort
            )
                : base()
            {
                _ShadowCompositeMaterial = new Material(shadowCompositeShader)
                {
                    name = "GaussianSplatComposite",
                };
                _DepthGradientMaterial = new Material(depthGradientShader)
                {
                    name = "GaussianSplatDepthGradient",
                };
                m_GPUSort = gpuSort;
            }

            public override void RecordRenderGraph(
                RenderGraph renderGraph,
                ContextContainer frameData
            )
            {
                var resourceData = frameData.Get<UniversalResourceData>();
                var lightData = frameData.Get<UniversalLightData>();
                var renderingData = frameData.Get<UniversalRenderingData>();

                var mainLightIndex = lightData.mainLightIndex;
                if (mainLightIndex == -1)
                    return;

                var shadowLight = lightData.visibleLights[mainLightIndex];
                if (shadowLight.light.shadows == LightShadows.None)
                    return;

                var shadowMap = resourceData.mainShadowsTexture;
                if (!shadowMap.IsValid())
                    return;

                using var builder = renderGraph.AddUnsafePass<PassData>(
                    "Custom Shadow Caster",
                    out var passData
                );

                var shadowMapDesc = shadowMap.GetDescriptor(renderGraph);
                passData.ShadowmapWidth = shadowMapDesc.width;
                passData.ShadowmapHeight = shadowMapDesc.height;
                passData.GaussianSplattingMpb = m_GaussianSplattingMpb;
                passData.VisibleLight = shadowLight;
                passData.ShadowMap = shadowMap;

                var depthRTDesc = shadowMapDesc;
                depthRTDesc.isShadowMap = false;
                depthRTDesc.name = "GaussianSplatShadowDepth";
                depthRTDesc.format = GraphicsFormat.R16G16B16A16_SFloat;
                depthRTDesc.depthBufferBits = DepthBits.None;
                depthRTDesc.msaaSamples = MSAASamples.None;
                depthRTDesc.bindTextureMS = false;
                depthRTDesc.useMipMap = false;
                depthRTDesc.autoGenerateMips = false;
                passData.DepthTexture = renderGraph.CreateTexture(depthRTDesc);
                depthRTDesc.name = "GaussianSplatShadowFilteredDepth";
                passData.FilteredDepthTexture = renderGraph.CreateTexture(depthRTDesc);
                passData.RenderingData = renderingData;
                passData.ShadowLight = shadowLight;
                passData.MainLightIndex = mainLightIndex;
                passData.DepthGradientMaterial = _DepthGradientMaterial;
                passData.ShadowCompositeMaterial = _ShadowCompositeMaterial;
                passData.GPUSortShader = m_GPUSort;

                builder.UseTexture(passData.DepthTexture, AccessFlags.ReadWrite);
                builder.UseTexture(passData.FilteredDepthTexture, AccessFlags.ReadWrite);
                builder.UseTexture(shadowMap, AccessFlags.ReadWrite);

                builder.AllowPassCulling(false);

                builder.SetRenderFunc<PassData>(ExecutePass);
            }

            private static void ExecutePass(PassData data, UnsafeGraphContext context)
            {
                if (data.VisibleLight == null || data.GaussianSplattingMpb == null)
                {
                    throw new InvalidOperationException("PassData is not properly initialized.");
                }

                var commandBuffer = CommandBufferHelpers.GetNativeCommandBuffer(context.cmd);

                CoreUtils.SetRenderTarget(
                    commandBuffer,
                    data.DepthTexture,
                    ClearFlag.All,
                    Color.clear
                );
                GaussianSplatRenderSystem.Instance.IterateActiveSplats(
                    (gs) =>
                    {
                        if (
                            data.GaussianSplattingMpb == null
                            || data.RenderingData == null
                            || data.ShadowCompositeMaterial == null
                            || data.DepthGradientMaterial == null
                            || data.GPUSortShader == null
                        )
                        {
                            throw new InvalidOperationException(
                                "PassData is not properly initialized."
                            );
                        }

                        var localToWorldMatrix = gs.transform.localToWorldMatrix;
                        gs.EnsureSortFreeReady();

                        if (gs.IsSortFreeRenderingActive)
                            return;

                        var (indexCount, instanceCount, topology, displayMaterial) =
                            gs.GetRenderParameters();

                        data.GaussianSplattingMpb.Clear();
                        gs.SetMaterialPropertyBlock(data.GaussianSplattingMpb);
                        data.RenderingData.cullResults.ComputeDirectionalShadowMatricesAndCullingPrimitives(
                            activeLightIndex: data.MainLightIndex,
                            splitIndex: 0,
                            splitCount: 1,
                            splitRatio: new Vector3(1, 0, 0),
                            shadowResolution: data.ShadowmapWidth,
                            shadowNearPlaneOffset: data.ShadowLight.light.shadowNearPlane,
                            out var view,
                            out var proejction,
                            out var splitData
                        );

                        gs.SortPoints(
                            commandBuffer,
                            FlipZAxis(view),
                            localToWorldMatrix,
                            data.GPUSortShader
                        );
                        gs.CalcViewData(
                            commandBuffer,
                            data.ShadowmapWidth,
                            data.ShadowmapHeight,
                            data.VisibleLight.Value.light.transform.position,
                            view,
                            GL.GetGPUProjectionMatrix(proejction, true)
                        );

                        commandBuffer.SetGlobalVector(
                            "_GSShadowMapParams",
                            new Vector4(data.ShadowmapWidth, data.ShadowmapHeight, 0, 0)
                        );

                        commandBuffer.DrawProcedural(
                            gs.m_GpuIndexBuffer,
                            localToWorldMatrix,
                            displayMaterial,
                            2,
                            topology,
                            indexCount,
                            instanceCount,
                            data.GaussianSplattingMpb
                        );
                    }
                );

                Blitter.BlitTexture(
                    commandBuffer,
                    data.DepthTexture,
                    data.FilteredDepthTexture,
                    data.DepthGradientMaterial,
                    0
                );

                commandBuffer.SetRenderTarget(
                    data.FilteredDepthTexture,
                    data.ShadowMap // depth
                );

                Blitter.BlitTexture(
                    commandBuffer,
                    data.FilteredDepthTexture,
                    new Vector4(1, 1, 0, 0),
                    data.ShadowCompositeMaterial,
                    0
                );
            }

            private sealed class PassData
            {
                public MaterialPropertyBlock? GaussianSplattingMpb;
                public VisibleLight? VisibleLight;
                public TextureHandle ShadowMap;
                public int ShadowmapWidth;
                public int ShadowmapHeight;
                public TextureHandle DepthTexture;
                public TextureHandle FilteredDepthTexture;
                public UniversalRenderingData? RenderingData;
                public Material? ShadowCompositeMaterial;
                public Material? DepthGradientMaterial;
                public int MainLightIndex;
                public VisibleLight ShadowLight;
                public GPURadixSort? GPUSortShader;
            }
        }

        private sealed class GSSplatRenderPass : ScriptableRenderPass, IDisposable
        {
            #region Profiler Markers
            private static readonly ProfilerMarker s_DrawMarker = new(
                ProfilerCategory.Render,
                "GaussianSplat.Draw",
                MarkerFlags.SampleGPU
            );

            private static readonly ProfilerMarker s_ComposeMarker = new(
                ProfilerCategory.Render,
                "GaussianSplat.Compose",
                MarkerFlags.SampleGPU
            );

            private static readonly ProfilerMarker s_CalcViewMarker = new(
                ProfilerCategory.Render,
                "GaussianSplat.CalcView",
                MarkerFlags.SampleGPU
            );
            #endregion

            private readonly MaterialPropertyBlock _GaussianSplattingMpb = new();

            private const string s_ProfilerTag = "GaussianSplatRenderGraph";

            private static readonly ProfilingSampler s_ProfilingSampler = new(s_ProfilerTag);

            private readonly Material _GaussianCompositeMaterial;
            private readonly CompositeMode m_CompositeMode;
            private readonly float m_DepthBias;

            private readonly GPURadixSort m_GPUSort;

            public GSSplatRenderPass(
                Shader compositeShader,
                CompositeMode compositeMode,
                float depthBias,
                GPURadixSort gpuSort
            )
                : base()
            {
                _GaussianCompositeMaterial = new Material(compositeShader)
                {
                    name = "GaussianSplatComposite",
                };
                m_CompositeMode = compositeMode;
                m_DepthBias = depthBias;
                m_GPUSort = gpuSort;
            }

            public override void RecordRenderGraph(
                RenderGraph renderGraph,
                ContextContainer frameData
            )
            {
                using var builder = renderGraph.AddUnsafePass(s_ProfilerTag, out PassData passData);

                var cameraData = frameData.Get<UniversalCameraData>();
                var resourceData = frameData.Get<UniversalResourceData>();

                passData.GaussianSplattingMpb = _GaussianSplattingMpb;
                passData.compositeMaterial = _GaussianCompositeMaterial;
                passData.CameraData = cameraData;
                passData.SourceTexture = resourceData.activeColorTexture;
                passData.SourceDepth = resourceData.activeDepthTexture;

                var splatRTDesc = cameraData.cameraTargetDescriptor;
                splatRTDesc.depthBufferBits = 0;
                splatRTDesc.msaaSamples = 1;
                splatRTDesc.graphicsFormat = GraphicsFormat.R16G16B16A16_SFloat;
                passData.GaussianSplatRT = UniversalRenderer.CreateRenderGraphTexture(
                    renderGraph,
                    splatRTDesc,
                    GaussianSplatRTName,
                    true
                );

                var depthRTDesc = cameraData.cameraTargetDescriptor;
                depthRTDesc.graphicsFormat = GraphicsFormat.None;
                depthRTDesc.depthBufferBits = 32;
                depthRTDesc.msaaSamples = 1;
                depthRTDesc.bindMS = false;
                depthRTDesc.useMipMap = false;
                depthRTDesc.autoGenerateMips = false;
                passData.DepthTexture = UniversalRenderer.CreateRenderGraphTexture(
                    renderGraph,
                    depthRTDesc,
                    GaussianDepthRTName,
                    true
                );

                var linearDepthRTDesc = cameraData.cameraTargetDescriptor;
                linearDepthRTDesc.graphicsFormat = GraphicsFormat.R16G16B16A16_SFloat;
                linearDepthRTDesc.depthBufferBits = 0;
                linearDepthRTDesc.msaaSamples = 1;
                passData.LinearDepthTexture = UniversalRenderer.CreateRenderGraphTexture(
                    renderGraph,
                    linearDepthRTDesc,
                    GaussianLinearDepthRTName,
                    true
                );

                var filteredDepthRTDesc = cameraData.cameraTargetDescriptor;
                filteredDepthRTDesc.graphicsFormat = GraphicsFormat.R16G16B16A16_SFloat;
                filteredDepthRTDesc.depthBufferBits = 0;
                filteredDepthRTDesc.msaaSamples = 1;
                passData.FilteredDepthRT = UniversalRenderer.CreateRenderGraphTexture(
                    renderGraph,
                    filteredDepthRTDesc,
                    GaussianFilteredDepthRTName,
                    true
                );

                var pseudoNormalRTDesc = cameraData.cameraTargetDescriptor;
                pseudoNormalRTDesc.depthBufferBits = 0;
                pseudoNormalRTDesc.msaaSamples = 1;
                pseudoNormalRTDesc.graphicsFormat = GraphicsFormat.R16G16B16A16_SFloat;
                passData.PseudoNormalRT = UniversalRenderer.CreateRenderGraphTexture(
                    renderGraph,
                    pseudoNormalRTDesc,
                    PseudoNormalRTName,
                    true
                );
                passData.CompositeMode = m_CompositeMode;
                passData.DepthBias = m_DepthBias;
                passData.GPUSortShader = m_GPUSort;

                builder.UseTexture(resourceData.activeColorTexture, AccessFlags.ReadWrite);
                builder.UseTexture(resourceData.activeDepthTexture);
                builder.UseTexture(passData.GaussianSplatRT, AccessFlags.Write);
                builder.UseTexture(passData.DepthTexture, AccessFlags.Write);
                builder.UseTexture(passData.LinearDepthTexture, AccessFlags.Write);
                builder.UseTexture(passData.FilteredDepthRT, AccessFlags.Write);
                builder.UseTexture(passData.PseudoNormalRT, AccessFlags.Write);
                builder.AllowPassCulling(false);
                builder.SetRenderFunc<PassData>(ExecutePass);
            }

            public void Dispose()
            {
                DestroyImmediate(_GaussianCompositeMaterial);
            }

            private static void ExecutePass(PassData data, UnsafeGraphContext context)
            {
                // null check
                if (
                    data.CameraData == null
                    || data.GaussianSplattingMpb == null
                    || data.compositeMaterial == null
                    || data.GPUSortShader == null
                )
                {
                    throw new InvalidOperationException("PassData is not properly initialized.");
                }

                if (data.CameraData.camera.cameraType == CameraType.Preview)
                {
                    return;
                }

                var commandBuffer = CommandBufferHelpers.GetNativeCommandBuffer(context.cmd);

                using var _ = new ProfilingScope(commandBuffer, s_ProfilingSampler);

                CoreUtils.SetRenderTarget(
                    commandBuffer,
                    data.GaussianSplatRT,
                    data.DepthTexture,
                    ClearFlag.All,
                    Color.clear
                );

                CoreUtils.SetRenderTarget(
                    commandBuffer,
                    data.LinearDepthTexture,
                    ClearFlag.Color,
                    Color.clear
                );
                CoreUtils.SetRenderTarget(
                    commandBuffer,
                    data.FilteredDepthRT,
                    ClearFlag.Color,
                    Color.clear
                );

                CoreUtils.SetRenderTarget(
                    commandBuffer,
                    data.PseudoNormalRT,
                    ClearFlag.Color,
                    Color.clear
                );

                bool useSortFree = false;
                float sortFreeBackgroundWeight = 0.0f;

                GaussianSplatRenderSystem.Instance.IterateActiveSplats(
                    (gs) =>
                    {
                        var localToWorldMatrix = gs.transform.localToWorldMatrix;
                        gs.EnsureSortFreeReady();

                        if (gs.IsSortFreeRenderingActive)
                        {
                            useSortFree = true;
                            sortFreeBackgroundWeight = gs.asset.sortFreeBackgroundWeight;
                        }

                        if (!gs.IsSortFreeRenderingActive && gs.FrameCounter % gs.SortNthFrame == 0)
                        {
                            gs.SortPoints(
                                commandBuffer,
                                FlipZAxis(data.CameraData.camera.worldToCameraMatrix),
                                localToWorldMatrix,
                                data.GPUSortShader
                            );
                        }
                        ++gs.FrameCounter;

                        data.GaussianSplattingMpb.Clear();
                        gs.SetMaterialPropertyBlock(data.GaussianSplattingMpb);

                        commandBuffer.BeginSample(s_CalcViewMarker);
                        gs.CalcViewData(
                            commandBuffer,
                            data.CameraData.camera.pixelWidth,
                            data.CameraData.camera.pixelHeight,
                            data.CameraData.camera.transform.position,
                            data.CameraData.camera.worldToCameraMatrix,
                            GL.GetGPUProjectionMatrix(data.CameraData.camera.projectionMatrix, true)
                        );
                        commandBuffer.EndSample(s_CalcViewMarker);

                        var (indexCount, instanceCount, topology, displayMaterial) =
                            gs.GetRenderParameters();

                        commandBuffer.BeginSample(s_DrawMarker);

                        if (!gs.IsSortFreeRenderingActive)
                        {
                            CoreUtils.SetRenderTarget(
                                commandBuffer,
                                data.LinearDepthTexture,
                                data.DepthTexture
                            );
                            commandBuffer.DrawProcedural(
                                gs.m_GpuIndexBuffer,
                                localToWorldMatrix,
                                displayMaterial,
                                1,
                                topology,
                                indexCount,
                                instanceCount,
                                data.GaussianSplattingMpb
                            );

                            Blitter.BlitTexture(
                                commandBuffer,
                                data.LinearDepthTexture,
                                data.FilteredDepthRT,
                                gs.m_MatGradientDepth,
                                0
                            );
                            Blitter.BlitTexture(
                                commandBuffer,
                                data.FilteredDepthRT,
                                data.PseudoNormalRT,
                                gs.m_MatGradientDepth,
                                1
                            );
                        }

                        CoreUtils.SetRenderTarget(
                            commandBuffer,
                            data.GaussianSplatRT,
                            data.SourceDepth
                        );

                        SphericalHarmonicsL2 probe = RenderSettings.ambientProbe;
                        Vector4[] sh = new Vector4[7];
                        GetShaderConstantsFromNormalizedSH(ref probe, sh);

                        commandBuffer.SetGlobalVector("unity_SHAr", sh[0]);
                        commandBuffer.SetGlobalVector("unity_SHAg", sh[1]);
                        commandBuffer.SetGlobalVector("unity_SHAb", sh[2]);
                        commandBuffer.SetGlobalVector("unity_SHBr", sh[3]);
                        commandBuffer.SetGlobalVector("unity_SHBg", sh[4]);
                        commandBuffer.SetGlobalVector("unity_SHBb", sh[5]);
                        commandBuffer.SetGlobalVector("unity_SHC", sh[6]);

                        commandBuffer.DrawProcedural(
                            gs.m_GpuIndexBuffer,
                            localToWorldMatrix,
                            displayMaterial,
                            0,
                            topology,
                            indexCount,
                            instanceCount,
                            data.GaussianSplattingMpb
                        );

                        commandBuffer.EndSample(s_DrawMarker);
                    }
                );

                commandBuffer.BeginSample(s_ComposeMarker);
                data.compositeMaterial.SetTexture("_FilteredDepth", data.FilteredDepthRT);
                data.compositeMaterial.SetTexture("_PseudoNormal", data.PseudoNormalRT);
                data.compositeMaterial.SetTexture("_SceneDepth", data.SourceDepth);
                data.compositeMaterial.SetInt("_CompositeMode", (int)data.CompositeMode);
                data.compositeMaterial.SetFloat("_DepthBias", data.DepthBias);
                data.compositeMaterial.SetInt("_UseSortFree", useSortFree ? 1 : 0);
                data.compositeMaterial.SetFloat(
                    "_SortFreeBackgroundWeight",
                    sortFreeBackgroundWeight
                );
                Blitter.BlitCameraTexture(
                    commandBuffer,
                    data.GaussianSplatRT,
                    data.SourceTexture,
                    data.compositeMaterial,
                    0
                );
                commandBuffer.EndSample(s_ComposeMarker);

                if (DumpFlag)
                {
                    DumpRenderTexture(commandBuffer, data);
                }

                DumpFlag = false;
            }

            private static void DumpRenderTexture(CommandBuffer commandBuffer, PassData data)
            {
                const string basePath = "../RTDump";

                if (!Directory.Exists(basePath))
                {
                    Directory.CreateDirectory(basePath);
                }

                commandBuffer.RequestAsyncReadback(
                    data.LinearDepthTexture,
                    (Action<AsyncGPUReadbackRequest>)(
                        request =>
                        {
                            if (!request.hasError)
                            {
                                var tex = new Texture2D(
                                    request.width,
                                    request.height,
                                    GraphicsFormat.R16G16B16A16_SFloat,
                                    TextureCreationFlags.None
                                );
                                tex.SetPixelData(request.GetData<Color>(), 0);
                                tex.Apply();
                                var bytes = tex.EncodeToEXR(Texture2D.EXRFlags.OutputAsFloat);

                                var path = Path.Combine(
                                    (string)basePath,
                                    $"LinearDepthRT-{DateTime.Now.ToFileTime()}.exr"
                                );

                                File.WriteAllBytes(path, bytes);
                                Debug.Log($"Linear Depth RT dumped to {path}");
                                Destroy(tex);
                            }
                            else
                            {
                                Debug.LogError("Failed to readback Linear Depth RT");
                            }
                        }
                    )
                );
            }

            private static void GetShaderConstantsFromNormalizedSH(
                ref SphericalHarmonicsL2 sh,
                Vector4[] outCoefficients
            )
            {
                for (int channel = 0; channel < 3; channel++)
                {
                    outCoefficients[channel].x = sh[channel, 3];
                    outCoefficients[channel].y = sh[channel, 1];
                    outCoefficients[channel].z = sh[channel, 2];
                    outCoefficients[channel].w = sh[channel, 0] - sh[channel, 6];
                }

                for (int channel = 0; channel < 3; channel++)
                {
                    outCoefficients[channel + 3].x = sh[channel, 4];
                    outCoefficients[channel + 3].y = sh[channel, 5];
                    outCoefficients[channel + 3].z = sh[channel, 6] * 3f;
                    outCoefficients[channel + 3].w = sh[channel, 7];
                }

                outCoefficients[6].x = sh[0, 8];
                outCoefficients[6].y = sh[1, 8];
                outCoefficients[6].z = sh[2, 8];
                outCoefficients[6].w = 1f;
            }

            private sealed class PassData
            {
                internal MaterialPropertyBlock? GaussianSplattingMpb;
                internal Material? compositeMaterial;
                internal UniversalCameraData? CameraData;
                internal TextureHandle SourceTexture;
                internal TextureHandle SourceDepth;
                internal TextureHandle GaussianSplatRT;
                internal TextureHandle DepthTexture;
                internal TextureHandle LinearDepthTexture;
                internal TextureHandle FilteredDepthRT;
                internal TextureHandle PseudoNormalRT;
                internal CompositeMode CompositeMode;
                internal float DepthBias;
                public GPURadixSort? GPUSortShader;
            }

        #endregion
        }

        private static Matrix4x4 FlipZAxis(Matrix4x4 worldToCameraMatrix)
        {
            worldToCameraMatrix.m20 *= -1;
            worldToCameraMatrix.m21 *= -1;
            worldToCameraMatrix.m22 *= -1;
            return worldToCameraMatrix;
        }
    }
}

#endif
