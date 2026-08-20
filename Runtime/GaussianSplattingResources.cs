using System;
using System.Diagnostics.CodeAnalysis;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;

namespace GaussianSplatting.Runtime
{
    [Serializable]
    [SupportedOnRenderPipeline(typeof(UniversalRenderPipelineAsset))]
    public class GaussianSplattingResources : IRenderPipelineResources
    {
        public bool isAvailableInPlayerBuild => true;
        public int version => 0;

        [SerializeField]
        [ResourcePath("Shaders/GPUSort/GPURadixSort.compute")]
        [SuppressMessage(
            "Roslynator",
            "RCS1169:Make field read-only",
            Justification = "Serialized field"
        )]
        private ComputeShader m_GPUSortShader;
        public ComputeShader GPUSortShader => m_GPUSortShader;

        [SerializeField]
        [ResourcePath("Shaders/GPUSort/GPUPrefixScan.compute")]
        [SuppressMessage(
            "Roslynator",
            "RCS1169:Make field read-only",
            Justification = "Serialized field"
        )]
        private ComputeShader m_GPUPrefixScanShader;
        public ComputeShader GPUPrefixScanShader => m_GPUPrefixScanShader;

        [SerializeField]
        [ResourcePath("Shaders/GaussianComposite.shader")]
        [SuppressMessage(
            "Roslynator",
            "RCS1169:Make field read-only",
            Justification = "Serialized field"
        )]
        private Shader m_CompositeShader;
        public Shader CompositeShader => m_CompositeShader;

        [SerializeField]
        [ResourcePath("Shaders/ShadowComposite.shader")]
        [SuppressMessage(
            "Roslynator",
            "RCS1169:Make field read-only",
            Justification = "Serialized field"
        )]
        private Shader m_ShadowCompositeShader;
        public Shader ShadowCompositeShader => m_ShadowCompositeShader;

        [SerializeField]
        [ResourcePath("Shaders/DepthGradient.shader")]
        [SuppressMessage(
            "Roslynator",
            "RCS1169:Make field read-only",
            Justification = "Serialized field"
        )]
        private Shader m_DepthGradientShader;
        public Shader DepthGradientShader => m_DepthGradientShader;
    }
}
