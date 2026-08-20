// SPDX-License-Identifier: MIT
#if GS_ENABLE_HDRP

using UnityEngine;
using UnityEngine.Rendering.HighDefinition;
using UnityEngine.Rendering;
using UnityEngine.Experimental.Rendering;

namespace GaussianSplatting.Runtime
{
    class GaussianSplatHDRPPass : CustomPass
    {
        #region Private Fields
        private RTHandle m_RenderTarget;
        #endregion

        #region HDRP CustomPass Lifecycle
        protected override void Setup(ScriptableRenderContext renderContext, CommandBuffer cmd)
        {
            CreateRenderTarget();
        }

        protected override void Execute(CustomPassContext ctx)
        {
            var camera = ctx.hdCamera.camera;

            if (!GatherSplatsForCamera(camera))
                return;

            RenderSplatsToTarget(ctx);
            ComposeToCameraBuffer(ctx);
        }

        protected override void Cleanup()
        {
            ReleaseRenderTarget();
        }
        #endregion

        #region Render Target Management
        private void CreateRenderTarget()
        {
            m_RenderTarget = RTHandles.Alloc(
                Vector2.one,
                colorFormat: GraphicsFormat.R16G16B16A16_SFloat,
                useDynamicScale: true,
                depthBufferBits: DepthBits.None,
                msaaSamples: MSAASamples.None,
                filterMode: FilterMode.Point,
                wrapMode: TextureWrapMode.Clamp,
                name: "_GaussianSplatRT"
            );
        }

        private void ReleaseRenderTarget()
        {
            m_RenderTarget?.Release();
        }
        #endregion

        #region Splat Rendering
        private bool GatherSplatsForCamera(Camera camera)
        {
            var system = GaussianSplatRenderSystem.instance;
            return system.GatherSplatsForCamera(camera);
        }

        private void RenderSplatsToTarget(CustomPassContext ctx)
        {
            SetupRenderTarget(ctx);
            SortAndRenderSplats(ctx);
        }

        private void SetupRenderTarget(CustomPassContext ctx)
        {
            ctx.cmd.SetGlobalTexture(m_RenderTarget.name, m_RenderTarget.nameID);
            CoreUtils.SetRenderTarget(
                ctx.cmd,
                m_RenderTarget,
                ctx.cameraDepthBuffer,
                ClearFlag.Color,
                new Color(0, 0, 0, 0)
            );
        }

        private Material SortAndRenderSplats(CustomPassContext ctx)
        {
            return GaussianSplatRenderSystem.instance.SortAndRenderSplats(
                ctx.hdCamera.camera,
                ctx.cmd
            );
        }

        private void ComposeToCameraBuffer(CustomPassContext ctx)
        {
            var compositeMaterial = SortAndRenderSplats(ctx);
            if (compositeMaterial == null)
                return;

            ComposeWithMaterial(ctx, compositeMaterial);
        }

        private void ComposeWithMaterial(CustomPassContext ctx, Material compositeMaterial)
        {
            ctx.cmd.BeginSample(GaussianSplatRenderSystem.s_ProfCompose);

            CoreUtils.SetRenderTarget(ctx.cmd, ctx.cameraColorBuffer, ClearFlag.None);
            CoreUtils.DrawFullScreen(
                ctx.cmd,
                compositeMaterial,
                ctx.propertyBlock,
                shaderPassId: 0
            );

            ctx.cmd.EndSample(GaussianSplatRenderSystem.s_ProfCompose);
        }
        #endregion
    }
}

#endif
