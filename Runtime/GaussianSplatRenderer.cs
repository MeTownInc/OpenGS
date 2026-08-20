#nullable enable
// SPDX-License-Identifier: MIT

using System;
using System.Collections.Generic;
using System.IO;
using Abecombe.GPUBufferOperators;
using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
using Unity.Mathematics;
using Unity.Profiling;
using Unity.Profiling.LowLevel;
using UnityEngine;
using UnityEngine.Experimental.Rendering;
using UnityEngine.Rendering;

namespace GaussianSplatting.Runtime
{
    class GaussianSplatRenderSystem
    {
        #region Singleton
        public static GaussianSplatRenderSystem Instance =>
            s_Instance ??= new GaussianSplatRenderSystem();

        private static GaussianSplatRenderSystem? s_Instance = null;
        #endregion

        #region Private Fields
        private readonly List<GaussianSplatRenderer> m_SplatRenderers = new();

        private readonly List<GaussianSplatRenderer> m_ActiveRenderers = new();
        #endregion

        #region Splat Registration
        public void RegisterSplat(GaussianSplatRenderer r)
        {
            m_SplatRenderers.Add(r);
        }

        public void UnregisterSplat(GaussianSplatRenderer r)
        {
            m_SplatRenderers.Remove(r);

            if (m_SplatRenderers.Count == 0)
            {
                CleanupResources();
            }
        }

        private void CleanupResources()
        {
            ClearActiveSplats();
        }

        private void ClearActiveSplats()
        {
            m_ActiveRenderers.Clear();
        }
        #endregion

        #region Splat Collection and Sorting
        public bool GatherSplatsForCamera(Camera cam)
        {
            if (cam.cameraType == CameraType.Preview)
                return false;

            CollectActiveSplats();

            if (m_ActiveRenderers.Count == 0)
                return false;

            SortSplatsByDepth(cam);
            return true;
        }

        private void CollectActiveSplats()
        {
            m_ActiveRenderers.Clear();
            m_ActiveRenderers.Capacity = m_SplatRenderers.Count;
            for (var i = 0; i < m_SplatRenderers.Count; i++)
            {
                var gs = m_SplatRenderers[i];
                if (IsValidSplat(gs))
                    m_ActiveRenderers.Add(gs);
            }
        }

        private static bool IsValidSplat(GaussianSplatRenderer gs)
        {
            return gs.isActiveAndEnabled && gs.HasValidAsset && gs.HasValidRenderSetup;
        }

        private void SortSplatsByDepth(Camera cam)
        {
            var camTransform = cam.transform;
            m_ActiveRenderers.Sort(
                (a, b) =>
                {
                    var posA = camTransform.InverseTransformPoint(a.transform.position);
                    var posB = camTransform.InverseTransformPoint(b.transform.position);

                    return posA.z.CompareTo(posB.z);
                }
            );
        }
        #endregion

        #region Splat Rendering
        public void IterateActiveSplats(Action<GaussianSplatRenderer> action)
        {
            if (m_ActiveRenderers.Count == 0)
                return;

            foreach (var gs in m_ActiveRenderers)
            {
                action(gs);
            }
        }

        #endregion
    }

    [ExecuteInEditMode]
    public class GaussianSplatRenderer : MonoBehaviour
    {
        #region Enums
        public enum RenderMode
        {
            Splats,

            DebugPoints,

            DebugPointIndices,

            DebugBoxes,

            DebugChunkBounds,
        }
        #endregion

        #region Serialized Fields
        [SerializeField]
        private GaussianSplatAsset? m_Asset;
        public GaussianSplatAsset? Asset
        {
            get => m_Asset;
            set
            {
                if (m_Asset != value)
                {
                    m_Asset = value;
                    m_SplatCount = m_Asset ? m_Asset.splatCount : 0;
                }
            }
        }

        [SerializeField]
        [Range(0.1f, 2.0f)]
        [Tooltip("Additional scale factor for splats")]
        private float m_SplatScale = 1.0f;

        [SerializeField]
        [Range(0.05f, 20.0f)]
        [Tooltip("Additional opacity scale factor")]
        private float m_OpacityScale = 1.0f;

        [SerializeField]
        [Range(0, 3)]
        [Tooltip("Spherical Harmonics degree to use")]
        private int m_SHOrder = 3;

        [SerializeField]
        [Tooltip("Display only the Spherical Harmonics contribution (using grayscale).")]
        private bool m_SHOnly;

        [SerializeField]
        [Range(1, 30)]
        [Tooltip("Sort splats every N frames")]
        private int m_SortNthFrame = 1;
        public int SortNthFrame
        {
            get => m_SortNthFrame;
        }

        [SerializeField]
        private RenderMode m_CurrentRenderMode = RenderMode.Splats;
        public RenderMode CurrentRenderMode
        {
            get => m_CurrentRenderMode;
            set => m_CurrentRenderMode = value;
        }

        [SerializeField]
        [Range(1.0f, 15.0f)]
        private float m_PointDisplaySize = 3.0f;

        [SerializeField]
        private GaussianCutout[] m_Cutouts;
        public GaussianCutout[] Cutouts
        {
            get => m_Cutouts;
            set => m_Cutouts = value;
        }

        [SerializeField]
        private Shader m_ShaderSplats;

        [SerializeField]
        private Shader m_ShaderSplatsSortFree;

        [SerializeField]
        private Shader m_ShaderDebugPoints;

        [SerializeField]
        private Shader m_ShaderDebugBoxes;

        [SerializeField]
        private Shader m_ShaderGradientDepth;

        [SerializeField]
        [Tooltip("Compute shader for Gaussian Splatting")]
        private ComputeShader m_CSSplatUtilities;

        [SerializeField]
        private CompositeMode m_CompositeMode = CompositeMode.OriginColor;
        public CompositeMode CurrentCompositeMode
        {
            get => m_CompositeMode;
            set => m_CompositeMode = value;
        }
        #endregion

        #region Private Fields
        private int m_SplatCount;

        private GraphicsBuffer m_GpuSortDistances;

        internal GraphicsBuffer m_GpuSortKeys;

        private GraphicsBuffer m_GpuPosData;

        private GraphicsBuffer m_GpuOtherData;

        private GraphicsBuffer m_GpuSHData;

        private GraphicsBuffer m_GpuOpacitySHData;

        private Texture m_GpuColorData;

        internal GraphicsBuffer m_GpuChunks;

        internal bool m_GpuChunksValid;

        internal GraphicsBuffer m_GpuView;

        internal GraphicsBuffer m_GpuIndexBuffer;
        #endregion

        #region Edit Buffers
        private GraphicsBuffer m_GpuEditCutouts;

        private GraphicsBuffer m_GpuEditCountsBounds;

        private GraphicsBuffer m_GpuEditSelected;

        private GraphicsBuffer m_GpuEditDeleted;

        private GraphicsBuffer m_GpuEditSelectedMouseDown;

        private GraphicsBuffer m_GpuEditPosMouseDown;

        private GraphicsBuffer m_GpuEditOtherMouseDown;

        #endregion

        #region Sorting and Materials
        GraphicsBuffer m_SplatSortDistancesAndKeysBuffer;

        internal Material m_MatSplats;

        internal Material m_MatSplatsSortFree;

        internal Material m_MatDebugPoints;

        internal Material m_MatDebugBoxes;
        internal Material m_MatGradientDepth;
        #endregion

        #region State Tracking
        public int FrameCounter { get; set; }

        private GaussianSplatAsset m_PrevAsset;

        private Hash128 m_PrevHash;
        #endregion

        #region Profiler Markers
        private static readonly ProfilerMarker s_ProfSort = new(
            ProfilerCategory.Render,
            "GaussianSplat.Sort",
            MarkerFlags.SampleGPU
        );
        #endregion

        #region Shader Properties
        internal static class Props
        {
            public static readonly int SplatPos = Shader.PropertyToID("_SplatPos");
            public static readonly int SplatOther = Shader.PropertyToID("_SplatOther");
            public static readonly int SplatSH = Shader.PropertyToID("_SplatSH");
            public static readonly int SplatColor = Shader.PropertyToID("_SplatColor");
            public static readonly int SplatChunks = Shader.PropertyToID("_SplatChunks");
            public static readonly int SplatViewData = Shader.PropertyToID("_SplatViewData");
            public static readonly int OrderBuffer = Shader.PropertyToID("_OrderBuffer");
            public static readonly int SplatOpacitySH = Shader.PropertyToID("_SplatOpacitySH");
            public static readonly int UseSortFree = Shader.PropertyToID("_UseSortFree");
            public static readonly int SortFreeSigma = Shader.PropertyToID("_SortFreeSigma");
            public static readonly int SortFreeBackgroundWeight = Shader.PropertyToID(
                "_SortFreeBackgroundWeight"
            );

            public static readonly int SplatSelectedBits = Shader.PropertyToID(
                "_SplatSelectedBits"
            );
            public static readonly int SplatDeletedBits = Shader.PropertyToID("_SplatDeletedBits");
            public static readonly int SplatBitsValid = Shader.PropertyToID("_SplatBitsValid");
            public static readonly int SplatCutoutsCount = Shader.PropertyToID(
                "_SplatCutoutsCount"
            );
            public static readonly int SplatCutouts = Shader.PropertyToID("_SplatCutouts");

            public static readonly int SplatFormat = Shader.PropertyToID("_SplatFormat");
            public static readonly int SplatChunkCount = Shader.PropertyToID("_SplatChunkCount");
            public static readonly int SplatScale = Shader.PropertyToID("_SplatScale");
            public static readonly int SplatOpacityScale = Shader.PropertyToID(
                "_SplatOpacityScale"
            );
            public static readonly int SplatSize = Shader.PropertyToID("_SplatSize");
            public static readonly int SplatCount = Shader.PropertyToID("_SplatCount");
            public static readonly int SHOrder = Shader.PropertyToID("_SHOrder");
            public static readonly int SHOnly = Shader.PropertyToID("_SHOnly");
            public static readonly int DisplayIndex = Shader.PropertyToID("_DisplayIndex");
            public static readonly int DisplayChunks = Shader.PropertyToID("_DisplayChunks");

            public static readonly int GaussianSplatRT = Shader.PropertyToID("_GaussianSplatRT");

            public static readonly int SplatSortKeys = Shader.PropertyToID("_SplatSortKeys");
            public static readonly int SplatSortDistances = Shader.PropertyToID(
                "_SplatSortDistances"
            );
            public static readonly int SplatSortDistancesAndKeys = Shader.PropertyToID(
                "_SplatSortDistancesAndKeys"
            );

            public static readonly int SrcBuffer = Shader.PropertyToID("_SrcBuffer");
            public static readonly int DstBuffer = Shader.PropertyToID("_DstBuffer");
            public static readonly int BufferSize = Shader.PropertyToID("_BufferSize");

            public static readonly int MatrixMV = Shader.PropertyToID("_MatrixMV");
            public static readonly int MatrixVP = Shader.PropertyToID("_MatrixVP");
            public static readonly int MatrixObjectToWorld = Shader.PropertyToID(
                "_MatrixObjectToWorld"
            );
            public static readonly int MatrixWorldToObject = Shader.PropertyToID(
                "_MatrixWorldToObject"
            );

            public static readonly int VecScreenParams = Shader.PropertyToID("_VecScreenParams");
            public static readonly int VecWorldSpaceCameraPos = Shader.PropertyToID(
                "_VecWorldSpaceCameraPos"
            );

            public static readonly int SelectionCenter = Shader.PropertyToID("_SelectionCenter");
            public static readonly int SelectionDelta = Shader.PropertyToID("_SelectionDelta");
            public static readonly int SelectionDeltaRot = Shader.PropertyToID(
                "_SelectionDeltaRot"
            );
            public static readonly int SelectionMode = Shader.PropertyToID("_SelectionMode");
            public static readonly int SplatPosMouseDown = Shader.PropertyToID(
                "_SplatPosMouseDown"
            );
            public static readonly int SplatOtherMouseDown = Shader.PropertyToID(
                "_SplatOtherMouseDown"
            );
        }
        #endregion

        #region Public Properties
        [field: NonSerialized]
        public bool editModified { get; private set; }

        [field: NonSerialized]
        public uint editSelectedSplats { get; private set; }

        [field: NonSerialized]
        public uint editDeletedSplats { get; private set; }

        [field: NonSerialized]
        public uint editCutSplats { get; private set; }

        [field: NonSerialized]
        public Bounds editSelectedBounds { get; private set; }

        public GaussianSplatAsset asset => m_Asset;

        public int splatCount => m_SplatCount;

        public bool IsSortFree => m_Asset != null && m_Asset.isSortFree;

        public bool IsSortFreeReady =>
            IsSortFree
            && m_Asset.hasValidOpacitySHData
            && m_GpuOpacitySHData != null
            && m_MatSplatsSortFree != null;

        public bool IsSortFreeRenderingActive => IsSortFreeReady;

        internal void EnsureSortFreeReady()
        {
            if (!IsSortFree || IsSortFreeReady)
                return;

            string reason =
                !m_Asset.hasValidOpacitySHData
                    ? $"opacity SH data must be splatCount X {GaussianSplatAsset.kOpacitySHDataStride} bytes"
                : m_GpuOpacitySHData == null ? "opacity SH GPU buffer was not created"
                : m_MatSplatsSortFree == null
                    ? "the 'Gaussian Splatting/Render Splats Sort Free' material was not created"
                : "an unknown resource is missing";

            throw new InvalidOperationException(
                $"Sort-Free Gaussian renderer is not ready for '{name}': {reason}. "
                    + "Rendering with the regular splat shader is disabled."
            );
        }
        #endregion

        #region Kernel Indices
        private enum KernelIndices
        {
            SetIndices,

            CalcDistances,

            CalcViewData,

            UpdateEditData,

            InitEditData,

            ClearBuffer,

            InvertSelection,

            SelectAll,

            OrBuffers,

            SelectionUpdate,

            TranslateSelection,

            RotateSelection,

            ScaleSelection,

            ExportData,

            CopySplats,

            InitSortDistancesAndKeys,

            PackSortDistancesAndKeys,

            UnpackSortDistancesAndKeys,
        }
        #endregion

        #region Validation Properties
        public bool HasValidAsset =>
            m_Asset != null
            && m_Asset.splatCount > 0
            && m_Asset.formatVersion == GaussianSplatAsset.kCurrentVersion
            && m_Asset.hasPosData
            && m_Asset.hasOtherData
            && m_Asset.hasSHData
            && m_Asset.hasColorData;

        public bool HasValidRenderSetup =>
            m_GpuPosData != null && m_GpuOtherData != null && m_GpuChunks != null;
        #endregion

        #region Constants
        /// <summary>
        /// float4(16) + float2/float2(16) + uint2(8) + uint(4) = 44 bytes.
        /// </summary>
        internal const int kGpuViewDataSize = 44;
        #endregion

        #region Resource Creation
        private void CreateResourcesForAsset()
        {
            if (!HasValidAsset)
                return;

            InitializeSplatCount();
            CreateDataBuffers();
            CreateColorTexture();
            CreateChunkBuffer();
            CreateViewAndIndexBuffers();
            if (!asset.isSortFree)
                InitSortBuffers(splatCount);
        }

        private void InitializeSplatCount()
        {
            m_SplatCount = asset.splatCount;
        }

        private void CreateDataBuffers()
        {
            CreatePositionBuffer();
            CreateOtherDataBuffer();
            CreateSHDataBuffer();
            CreateOpacitySHBuffer();
        }

        private void CreatePositionBuffer()
        {
            m_GpuPosData = new GraphicsBuffer(
                GraphicsBuffer.Target.Raw | GraphicsBuffer.Target.CopySource,
                (int)(asset.posDataSize / 4),
                4
            )
            {
                name = "GaussianPosData",
            };
            asset.SetBufferData(m_GpuPosData, GaussianSplatAsset.DataKind.Position);
        }

        private void CreateOtherDataBuffer()
        {
            m_GpuOtherData = new GraphicsBuffer(
                GraphicsBuffer.Target.Raw | GraphicsBuffer.Target.CopySource,
                (int)(asset.otherDataSize / 4),
                4
            )
            {
                name = "GaussianOtherData",
            };
            asset.SetBufferData(m_GpuOtherData, GaussianSplatAsset.DataKind.Other);
        }

        private void CreateSHDataBuffer()
        {
            m_GpuSHData = new GraphicsBuffer(
                GraphicsBuffer.Target.Raw,
                (int)(asset.shDataSize / 4),
                4
            )
            {
                name = "GaussianSHData",
            };
            asset.SetBufferData(m_GpuSHData, GaussianSplatAsset.DataKind.SH);
        }

        private void CreateOpacitySHBuffer()
        {
            if (!asset.isSortFree)
                return;

            asset.ValidateSortFreeData();

            m_GpuOpacitySHData = new GraphicsBuffer(
                GraphicsBuffer.Target.Raw,
                (int)(asset.opacitySHDataSize / 4),
                4
            )
            {
                name = "GaussianOpacitySHData",
            };
            asset.SetBufferData(m_GpuOpacitySHData, GaussianSplatAsset.DataKind.OpacitySH);
        }

        private void CreateColorTexture()
        {
            var (texWidth, texHeight) = GaussianSplatAsset.CalcTextureSize(asset.splatCount);
            var texFormat = GaussianSplatAsset.ColorFormatToGraphics(asset.colorFormat);
            var tex = new Texture2D(
                texWidth,
                texHeight,
                texFormat,
                1,
                TextureCreationFlags.DontInitializePixels
                    | TextureCreationFlags.DontUploadUponCreate
            )
            {
                name = "GaussianColorData",
            };

            asset.SetColorPixelData(tex);
            tex.Apply(false, true);
            m_GpuColorData = tex;
        }

        private void CreateChunkBuffer()
        {
            if (asset.hasChunkData)
            {
                CreateValidChunkBuffer();
            }
            else
            {
                CreateDummyChunkBuffer();
            }
        }

        private void CreateValidChunkBuffer()
        {
            m_GpuChunks = new GraphicsBuffer(
                GraphicsBuffer.Target.Structured,
                (int)(asset.chunkDataSize / UnsafeUtility.SizeOf<GaussianSplatAsset.ChunkInfo>()),
                UnsafeUtility.SizeOf<GaussianSplatAsset.ChunkInfo>()
            )
            {
                name = "GaussianChunkData",
            };
            asset.SetBufferData(m_GpuChunks, GaussianSplatAsset.DataKind.Chunk);
            m_GpuChunksValid = true;
        }

        private void CreateDummyChunkBuffer()
        {
            m_GpuChunks = new GraphicsBuffer(
                GraphicsBuffer.Target.Structured,
                1,
                UnsafeUtility.SizeOf<GaussianSplatAsset.ChunkInfo>()
            )
            {
                name = "GaussianChunkData",
            };
            m_GpuChunksValid = false;
        }

        private void CreateViewAndIndexBuffers()
        {
            CreateViewBuffer();
            CreateIndexBuffer();
        }

        private void CreateViewBuffer()
        {
            m_GpuView = new GraphicsBuffer(
                GraphicsBuffer.Target.Structured,
                m_Asset.splatCount,
                kGpuViewDataSize
            );
        }

        private void CreateIndexBuffer()
        {
            m_GpuIndexBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Index, 36, 2);
            SetCubeIndices();
        }

        private void SetCubeIndices()
        {
            m_GpuIndexBuffer.SetData(
                new ushort[]
                {
                    0,
                    1,
                    2,
                    1,
                    3,
                    2,
                    4,
                    6,
                    5,
                    5,
                    6,
                    7,
                    0,
                    2,
                    4,
                    4,
                    2,
                    6,
                    1,
                    5,
                    3,
                    5,
                    7,
                    3,
                    0,
                    4,
                    1,
                    4,
                    5,
                    1,
                    2,
                    3,
                    6,
                    3,
                    7,
                    6,
                }
            );
        }
        #endregion

        #region Sort Buffer Initialization
        private void InitSortBuffers(int count)
        {
            DisposeExistingSortBuffers();
            CreateSortBuffers(count);
            InitializeSortKeys(count);
        }

        private void DisposeExistingSortBuffers()
        {
            m_GpuSortDistances?.Dispose();
            m_GpuSortKeys?.Dispose();
            m_SplatSortDistancesAndKeysBuffer?.Dispose();
        }

        private void CreateSortBuffers(int count)
        {
            m_GpuSortDistances = new GraphicsBuffer(GraphicsBuffer.Target.Structured, count, 4)
            {
                name = "GaussianSplatSortDistances",
            };

            m_GpuSortKeys = new GraphicsBuffer(GraphicsBuffer.Target.Structured, count, 4)
            {
                name = "GaussianSplatSortIndices",
            };
            m_SplatSortDistancesAndKeysBuffer = new GraphicsBuffer(
                GraphicsBuffer.Target.Structured,
                count,
                8
            )
            {
                name = "GaussianSplatSortDistancesAndKeys",
            };
        }

        private void InitializeSortKeys(int count)
        {
            m_CSSplatUtilities.SetBuffer(
                (int)KernelIndices.SetIndices,
                Props.SplatSortKeys,
                m_GpuSortKeys
            );
            m_CSSplatUtilities.SetInt(Props.SplatCount, m_GpuSortDistances.count);

            m_CSSplatUtilities.GetKernelThreadGroupSizes(
                (int)KernelIndices.SetIndices,
                out var gsX,
                out _,
                out _
            );
            m_CSSplatUtilities.Dispatch(
                (int)KernelIndices.SetIndices,
                (m_GpuSortDistances.count + (int)gsX - 1) / (int)gsX,
                1,
                1
            );
        }
        #endregion

        #region Unity Lifecycle
        public void OnEnable()
        {
            InitializeFrameCounter();

            if (!ValidateShaders())
                return;

            if (!SystemInfo.supportsComputeShaders)
                return;

            CreateMaterials();
            RegisterWithRenderSystem();
            CreateResourcesForAsset();
        }

        private void InitializeFrameCounter()
        {
            FrameCounter = 0;
        }

        private bool ValidateShaders()
        {
            if (m_ShaderSplatsSortFree == null)
                m_ShaderSplatsSortFree = Shader.Find("Gaussian Splatting/Render Splats Sort Free");

            return m_ShaderSplats != null
                && m_ShaderDebugPoints != null
                && m_ShaderDebugBoxes != null
                && m_CSSplatUtilities != null;
        }

        private void CreateMaterials()
        {
            m_MatSplats = new Material(m_ShaderSplats) { name = "GaussianSplats" };
            if (m_ShaderSplatsSortFree != null)
                m_MatSplatsSortFree = new Material(m_ShaderSplatsSortFree)
                {
                    name = "GaussianSplatsSortFree",
                };
            m_MatDebugPoints = new Material(m_ShaderDebugPoints) { name = "GaussianDebugPoints" };
            m_MatDebugBoxes = new Material(m_ShaderDebugBoxes) { name = "GaussianDebugBoxes" };
            m_MatGradientDepth = new Material(m_ShaderGradientDepth) { name = "GradientDepth" };
        }

        private void RegisterWithRenderSystem()
        {
            GaussianSplatRenderSystem.Instance.RegisterSplat(this);
        }
        #endregion

        #region Compute Shader Data Setup
        private void SetAssetDataOnCS(CommandBuffer cmb, KernelIndices kernel)
        {
            EnsureSortFreeReady();

            var cs = m_CSSplatUtilities;
            var kernelIndex = (int)kernel;

            SetDataBuffers(cmb, cs, kernelIndex);
            SetEditBuffers(cmb, cs, kernelIndex);
            SetFormatParameters(cmb, cs);
            SetCutoutParameters(cmb, cs, kernelIndex);
        }

        private void SetDataBuffers(CommandBuffer cmb, ComputeShader cs, int kernelIndex)
        {
            cmb.SetComputeBufferParam(cs, kernelIndex, Props.SplatPos, m_GpuPosData);
            cmb.SetComputeBufferParam(cs, kernelIndex, Props.SplatChunks, m_GpuChunks);
            cmb.SetComputeBufferParam(cs, kernelIndex, Props.SplatOther, m_GpuOtherData);
            cmb.SetComputeBufferParam(cs, kernelIndex, Props.SplatSH, m_GpuSHData);
            cmb.SetComputeBufferParam(
                cs,
                kernelIndex,
                Props.SplatOpacitySH,
                m_GpuOpacitySHData ?? m_GpuPosData
            );
            cmb.SetComputeTextureParam(cs, kernelIndex, Props.SplatColor, m_GpuColorData);
            cmb.SetComputeBufferParam(cs, kernelIndex, Props.SplatViewData, m_GpuView);
            cmb.SetComputeBufferParam(
                cs,
                kernelIndex,
                Props.OrderBuffer,
                m_GpuSortKeys ?? m_GpuPosData
            );
        }

        private void SetEditBuffers(CommandBuffer cmb, ComputeShader cs, int kernelIndex)
        {
            cmb.SetComputeBufferParam(
                cs,
                kernelIndex,
                Props.SplatSelectedBits,
                m_GpuEditSelected ?? m_GpuPosData
            );
            cmb.SetComputeBufferParam(
                cs,
                kernelIndex,
                Props.SplatDeletedBits,
                m_GpuEditDeleted ?? m_GpuPosData
            );

            var bitsValid = m_GpuEditSelected != null && m_GpuEditDeleted != null ? 1 : 0;
            cmb.SetComputeIntParam(cs, Props.SplatBitsValid, bitsValid);
        }

        private void SetFormatParameters(CommandBuffer cmb, ComputeShader cs)
        {
            var format =
                (uint)m_Asset.posFormat
                | ((uint)m_Asset.scaleFormat << 8)
                | ((uint)m_Asset.shFormat << 16);
            cmb.SetComputeIntParam(cs, Props.SplatFormat, (int)format);
            cmb.SetComputeIntParam(cs, Props.SplatCount, m_SplatCount);
            cmb.SetComputeIntParam(
                cs,
                Props.SplatChunkCount,
                m_GpuChunksValid ? m_GpuChunks.count : 0
            );
            cmb.SetComputeIntParam(cs, Props.UseSortFree, IsSortFreeRenderingActive ? 1 : 0);
            cmb.SetComputeFloatParam(cs, Props.SortFreeSigma, m_Asset.sortFreeSigma);
            cmb.SetComputeFloatParam(
                cs,
                Props.SortFreeBackgroundWeight,
                m_Asset.sortFreeBackgroundWeight
            );
        }

        private void SetCutoutParameters(CommandBuffer cmb, ComputeShader cs, int kernelIndex)
        {
            UpdateCutoutsBuffer();
            cmb.SetComputeIntParam(cs, Props.SplatCutoutsCount, m_Cutouts?.Length ?? 0);
            cmb.SetComputeBufferParam(cs, kernelIndex, Props.SplatCutouts, m_GpuEditCutouts);
        }
        #endregion

        #region Material Data Setup
        internal void SetMaterialPropertyBlock(MaterialPropertyBlock mpb)
        {
            EnsureSortFreeReady();

            SetDataBuffersOnMaterial(mpb);
            SetEditBuffersOnMaterial(mpb);
            SetFormatParametersOnMaterial(mpb);
            SetSplatSpecificProperties(mpb);
        }

        private void SetDataBuffersOnMaterial(MaterialPropertyBlock mpb)
        {
            mpb.SetBuffer(Props.SplatPos, m_GpuPosData);
            mpb.SetBuffer(Props.SplatOther, m_GpuOtherData);
            mpb.SetBuffer(Props.SplatSH, m_GpuSHData);
            mpb.SetBuffer(Props.SplatOpacitySH, m_GpuOpacitySHData ?? m_GpuPosData);
            mpb.SetTexture(Props.SplatColor, m_GpuColorData);
        }

        private void SetEditBuffersOnMaterial(MaterialPropertyBlock mpb)
        {
            mpb.SetBuffer(Props.SplatSelectedBits, m_GpuEditSelected ?? m_GpuPosData);
            mpb.SetBuffer(Props.SplatDeletedBits, m_GpuEditDeleted ?? m_GpuPosData);

            var bitsValid = m_GpuEditSelected != null && m_GpuEditDeleted != null ? 1 : 0;
            mpb.SetInt(Props.SplatBitsValid, bitsValid);
        }

        private void SetFormatParametersOnMaterial(MaterialPropertyBlock mpb)
        {
            var format =
                (uint)m_Asset.posFormat
                | ((uint)m_Asset.scaleFormat << 8)
                | ((uint)m_Asset.shFormat << 16);
            mpb.SetInteger(Props.SplatFormat, (int)format);
            mpb.SetInteger(Props.SplatCount, m_SplatCount);
            mpb.SetInteger(Props.SplatChunkCount, m_GpuChunksValid ? m_GpuChunks.count : 0);
            mpb.SetInteger(Props.UseSortFree, IsSortFreeRenderingActive ? 1 : 0);
            mpb.SetFloat(Props.SortFreeSigma, m_Asset.sortFreeSigma);
            mpb.SetFloat(Props.SortFreeBackgroundWeight, m_Asset.sortFreeBackgroundWeight);
        }

        private void SetSplatSpecificProperties(MaterialPropertyBlock mpb)
        {
            mpb.SetBuffer(Props.SplatChunks, m_GpuChunks);
            mpb.SetBuffer(Props.SplatViewData, m_GpuView);
            mpb.SetBuffer(Props.OrderBuffer, m_GpuSortKeys ?? m_GpuPosData);

            mpb.SetFloat(Props.SplatScale, m_SplatScale);
            mpb.SetFloat(Props.SplatOpacityScale, m_OpacityScale);
            mpb.SetFloat(Props.SplatSize, m_PointDisplaySize);

            mpb.SetInteger(Props.SHOrder, m_SHOrder);
            mpb.SetInteger(Props.SHOnly, m_SHOnly ? 1 : 0);
            mpb.SetInteger(
                Props.DisplayIndex,
                m_CurrentRenderMode == RenderMode.DebugPointIndices ? 1 : 0
            );
            mpb.SetInteger(
                Props.DisplayChunks,
                m_CurrentRenderMode == RenderMode.DebugChunkBounds ? 1 : 0
            );
        }
        #endregion

        #region Resource Disposal
        private static void DisposeBuffer(ref GraphicsBuffer buf)
        {
            buf?.Dispose();
            buf = null;
        }

        private void DisposeResourcesForAsset()
        {
            DisposeTextures();
            DisposeDataBuffers();
            DisposeViewAndIndexBuffers();
            DisposeSortBuffers();
            DisposeEditBuffers();
            ResetEditState();
        }

        private void DisposeTextures()
        {
            DestroyImmediate(m_GpuColorData);
        }

        private void DisposeDataBuffers()
        {
            DisposeBuffer(ref m_GpuPosData);
            DisposeBuffer(ref m_GpuOtherData);
            DisposeBuffer(ref m_GpuSHData);
            DisposeBuffer(ref m_GpuOpacitySHData);
            DisposeBuffer(ref m_GpuChunks);
        }

        private void DisposeViewAndIndexBuffers()
        {
            DisposeBuffer(ref m_GpuView);
            DisposeBuffer(ref m_GpuIndexBuffer);
        }

        private void DisposeSortBuffers()
        {
            DisposeBuffer(ref m_GpuSortDistances);
            DisposeBuffer(ref m_GpuSortKeys);
        }

        private void DisposeEditBuffers()
        {
            DisposeBuffer(ref m_GpuEditSelectedMouseDown);
            DisposeBuffer(ref m_GpuEditPosMouseDown);
            DisposeBuffer(ref m_GpuEditOtherMouseDown);
            DisposeBuffer(ref m_GpuEditSelected);
            DisposeBuffer(ref m_GpuEditDeleted);
            DisposeBuffer(ref m_GpuEditCountsBounds);
            DisposeBuffer(ref m_GpuEditCutouts);
        }

        private void ResetEditState()
        {
            m_SplatCount = 0;
            m_GpuChunksValid = false;

            editSelectedSplats = 0;
            editDeletedSplats = 0;
            editCutSplats = 0;
            editModified = false;
            editSelectedBounds = default;
        }
        #endregion

        #region Unity Lifecycle (Continued)
        public void OnDisable()
        {
            DisposeResourcesForAsset();
            UnregisterFromRenderSystem();
            DisposeMaterials();
        }

        private void UnregisterFromRenderSystem()
        {
            GaussianSplatRenderSystem.Instance.UnregisterSplat(this);
        }

        private void DisposeMaterials()
        {
            DestroyImmediate(m_MatSplats);
            DestroyImmediate(m_MatSplatsSortFree);
            DestroyImmediate(m_MatDebugPoints);
            DestroyImmediate(m_MatDebugBoxes);
            DestroyImmediate(m_MatGradientDepth);
        }
        #endregion

        #region View Data Calculation
        internal void CalcViewData(
            CommandBuffer commandBuffer,
            int textureWidth,
            int textureHeight,
            Vector3 cameraPosition,
            Matrix4x4 view,
            Matrix4x4 projection
        )
        {
            SetAssetDataOnCS(commandBuffer, KernelIndices.CalcViewData);
            SetMatrixParameters(
                commandBuffer,
                view,
                projection,
                transform.localToWorldMatrix,
                transform.worldToLocalMatrix
            );
            SetViewParameters(commandBuffer, textureWidth, textureHeight, cameraPosition);
            DispatchViewDataCalculation(commandBuffer);
        }

        private void SetMatrixParameters(
            CommandBuffer cmb,
            Matrix4x4 view,
            Matrix4x4 projection,
            Matrix4x4 objectToWorld,
            Matrix4x4 worldToObject
        )
        {
            cmb.SetComputeMatrixParam(m_CSSplatUtilities, Props.MatrixMV, view * objectToWorld);
            cmb.SetComputeMatrixParam(m_CSSplatUtilities, Props.MatrixVP, projection * view);
            cmb.SetComputeMatrixParam(m_CSSplatUtilities, Props.MatrixObjectToWorld, objectToWorld);
            cmb.SetComputeMatrixParam(m_CSSplatUtilities, Props.MatrixWorldToObject, worldToObject);
        }

        private void SetViewParameters(
            CommandBuffer cmb,
            int screenWidth,
            int screenHeight,
            Vector3 cameraPosition
        )
        {
            cmb.SetComputeVectorParam(
                m_CSSplatUtilities,
                Props.VecScreenParams,
                new Vector4(screenWidth, screenHeight, 0, 0)
            );
            cmb.SetComputeVectorParam(
                m_CSSplatUtilities,
                Props.VecWorldSpaceCameraPos,
                cameraPosition
            );
            cmb.SetComputeFloatParam(m_CSSplatUtilities, Props.SplatScale, m_SplatScale);
            cmb.SetComputeFloatParam(m_CSSplatUtilities, Props.SplatOpacityScale, m_OpacityScale);
            cmb.SetComputeIntParam(m_CSSplatUtilities, Props.SHOrder, m_SHOrder);
            cmb.SetComputeIntParam(m_CSSplatUtilities, Props.SHOnly, m_SHOnly ? 1 : 0);
        }

        private void DispatchViewDataCalculation(CommandBuffer cmb)
        {
            m_CSSplatUtilities.GetKernelThreadGroupSizes(
                (int)KernelIndices.CalcViewData,
                out uint gsX,
                out _,
                out _
            );
            cmb.DispatchCompute(
                m_CSSplatUtilities,
                (int)KernelIndices.CalcViewData,
                (m_GpuView.count + (int)gsX - 1) / (int)gsX,
                1,
                1
            );
        }
        #endregion

        #region Point Sorting
        internal void SortPoints(
            CommandBuffer cmd,
            Matrix4x4 worldToCameraMatrix,
            Matrix4x4 localToWorld,
            GPURadixSort gpuSort
        )
        {
            if (IsSortFreeRenderingActive)
                return;

            cmd.BeginSample(s_ProfSort);

            CalculateDistances(cmd, worldToCameraMatrix, localToWorld);
            SortSplats(cmd, gpuSort);

            cmd.EndSample(s_ProfSort);
        }

        private void CalculateDistances(
            CommandBuffer cmd,
            Matrix4x4 worldToCamMatrix,
            Matrix4x4 localToWorld
        )
        {
            SetDistanceCalculationParameters(cmd, worldToCamMatrix, localToWorld);
            DispatchDistanceCalculation(cmd);
        }

        private void SetDistanceCalculationParameters(
            CommandBuffer cmd,
            Matrix4x4 worldToCamMatrix,
            Matrix4x4 localToWorld
        )
        {
            cmd.SetComputeBufferParam(
                m_CSSplatUtilities,
                (int)KernelIndices.CalcDistances,
                Props.SplatSortDistances,
                m_GpuSortDistances
            );
            cmd.SetComputeBufferParam(
                m_CSSplatUtilities,
                (int)KernelIndices.CalcDistances,
                Props.SplatSortKeys,
                m_GpuSortKeys
            );
            cmd.SetComputeBufferParam(
                m_CSSplatUtilities,
                (int)KernelIndices.CalcDistances,
                Props.SplatChunks,
                m_GpuChunks
            );
            cmd.SetComputeBufferParam(
                m_CSSplatUtilities,
                (int)KernelIndices.CalcDistances,
                Props.SplatPos,
                m_GpuPosData
            );

            cmd.SetComputeIntParam(m_CSSplatUtilities, Props.SplatFormat, (int)m_Asset.posFormat);
            cmd.SetComputeMatrixParam(
                m_CSSplatUtilities,
                Props.MatrixMV,
                worldToCamMatrix * localToWorld
            );
            cmd.SetComputeIntParam(m_CSSplatUtilities, Props.SplatCount, m_SplatCount);
            cmd.SetComputeIntParam(
                m_CSSplatUtilities,
                Props.SplatChunkCount,
                m_GpuChunksValid ? m_GpuChunks.count : 0
            );
        }

        private void DispatchDistanceCalculation(CommandBuffer cmd)
        {
            m_CSSplatUtilities.GetKernelThreadGroupSizes(
                (int)KernelIndices.CalcDistances,
                out uint gsX,
                out _,
                out _
            );
            cmd.DispatchCompute(
                m_CSSplatUtilities,
                (int)KernelIndices.CalcDistances,
                (m_GpuSortDistances.count + (int)gsX - 1) / (int)gsX,
                1,
                1
            );
        }

        private void SortSplats(CommandBuffer cmd, GPURadixSort _radixSort)
        {
            cmd.SetComputeIntParam(m_CSSplatUtilities, Props.SplatCount, m_SplatCount);
            cmd.SetComputeBufferParam(
                m_CSSplatUtilities,
                (int)KernelIndices.InitSortDistancesAndKeys,
                Props.SplatSortDistancesAndKeys,
                m_SplatSortDistancesAndKeysBuffer
            );
            m_CSSplatUtilities.GetKernelThreadGroupSizes(
                (int)KernelIndices.InitSortDistancesAndKeys,
                out var gsX,
                out _,
                out _
            );
            cmd.DispatchCompute(
                m_CSSplatUtilities,
                (int)KernelIndices.InitSortDistancesAndKeys,
                (m_GpuSortDistances.count + (int)gsX - 1) / (int)gsX,
                1,
                1
            );

            cmd.SetComputeBufferParam(
                m_CSSplatUtilities,
                (int)KernelIndices.PackSortDistancesAndKeys,
                Props.SplatSortDistances,
                m_GpuSortDistances
            );
            cmd.SetComputeBufferParam(
                m_CSSplatUtilities,
                (int)KernelIndices.PackSortDistancesAndKeys,
                Props.SplatSortKeys,
                m_GpuSortKeys
            );
            cmd.SetComputeBufferParam(
                m_CSSplatUtilities,
                (int)KernelIndices.PackSortDistancesAndKeys,
                Props.SplatSortDistancesAndKeys,
                m_SplatSortDistancesAndKeysBuffer
            );
            m_CSSplatUtilities.GetKernelThreadGroupSizes(
                (int)KernelIndices.PackSortDistancesAndKeys,
                out gsX,
                out _,
                out _
            );
            cmd.DispatchCompute(
                m_CSSplatUtilities,
                (int)KernelIndices.PackSortDistancesAndKeys,
                (m_GpuSortDistances.count + (int)gsX - 1) / (int)gsX,
                1,
                1
            );

            _radixSort.Sort(
                cmd,
                m_SplatSortDistancesAndKeysBuffer,
                GPURadixSort.SortingOrder.Ascending,
                GPURadixSort.KeyType.UInt,
                uint.MaxValue
            );

            cmd.SetComputeBufferParam(
                m_CSSplatUtilities,
                (int)KernelIndices.UnpackSortDistancesAndKeys,
                Props.SplatSortDistances,
                m_GpuSortDistances
            );
            cmd.SetComputeBufferParam(
                m_CSSplatUtilities,
                (int)KernelIndices.UnpackSortDistancesAndKeys,
                Props.SplatSortKeys,
                m_GpuSortKeys
            );
            cmd.SetComputeBufferParam(
                m_CSSplatUtilities,
                (int)KernelIndices.UnpackSortDistancesAndKeys,
                Props.SplatSortDistancesAndKeys,
                m_SplatSortDistancesAndKeysBuffer
            );
            m_CSSplatUtilities.GetKernelThreadGroupSizes(
                (int)KernelIndices.UnpackSortDistancesAndKeys,
                out gsX,
                out _,
                out _
            );
            cmd.DispatchCompute(
                m_CSSplatUtilities,
                (int)KernelIndices.UnpackSortDistancesAndKeys,
                (m_GpuSortDistances.count + (int)gsX - 1) / (int)gsX,
                1,
                1
            );
        }
        #endregion

        #region Unity Update
        public void Update()
        {
            CheckForAssetChanges();
        }

        private void CheckForAssetChanges()
        {
            var curHash = m_Asset ? m_Asset.dataHash : new Hash128();
            if (HasAssetChanged(curHash))
            {
                UpdateAssetReferences(curHash);
                RecreateResources();
            }
        }

        private bool HasAssetChanged(Hash128 curHash)
        {
            return m_PrevAsset != m_Asset || m_PrevHash != curHash;
        }

        private void UpdateAssetReferences(Hash128 curHash)
        {
            m_PrevAsset = m_Asset;
            m_PrevHash = curHash;
        }

        private void RecreateResources()
        {
            DisposeResourcesForAsset();
            CreateResourcesForAsset();
        }
        #endregion

        #region Camera Management
        public void ActivateCamera(int index)
        {
            var mainCam = Camera.main;
            if (!ValidateCameraActivation(mainCam))
                return;

            if (index < 0 || index >= m_Asset.cameras.Length)
            {
                Debug.LogError(
                    $"Camera index {index} is out of range. Available cameras: {m_Asset.cameras.Length}"
                );
                return;
            }

            var cam = m_Asset.cameras[index];
            ApplyCameraTransform(mainCam.transform, cam);
        }

        private bool ValidateCameraActivation(Camera mainCam)
        {
            if (mainCam == null)
            {
                Debug.LogError("Main camera is null");
                return false;
            }

            if (m_Asset == null)
            {
                Debug.LogError("Gaussian Splat Asset is null");
                return false;
            }

            if (m_Asset.cameras == null || m_Asset.cameras.Length == 0)
            {
                Debug.LogError("No cameras available in the asset");
                return false;
            }

            return true;
        }

        private void ApplyCameraTransform(Transform camTransform, GaussianSplatAsset.CameraInfo cam)
        {
            var selfTr = transform;
            var prevParent = camTransform.parent;

            camTransform.parent = selfTr;
            camTransform.localPosition = cam.pos;
            camTransform.localRotation = Quaternion.LookRotation(cam.axisZ, cam.axisY);
            camTransform.parent = prevParent;
            camTransform.localScale = Vector3.one;

#if UNITY_EDITOR
            UnityEditor.EditorUtility.SetDirty(camTransform);
#endif
        }
        #endregion

        #region Buffer Operations
        private void ClearGraphicsBuffer(GraphicsBuffer buf)
        {
            SetClearBufferParameters(buf);
            DispatchClearBuffer(buf);
        }

        private void SetClearBufferParameters(GraphicsBuffer buf)
        {
            m_CSSplatUtilities.SetBuffer((int)KernelIndices.ClearBuffer, Props.DstBuffer, buf);
            m_CSSplatUtilities.SetInt(Props.BufferSize, buf.count);
        }

        private void DispatchClearBuffer(GraphicsBuffer buf)
        {
            m_CSSplatUtilities.GetKernelThreadGroupSizes(
                (int)KernelIndices.ClearBuffer,
                out uint gsX,
                out _,
                out _
            );
            m_CSSplatUtilities.Dispatch(
                (int)KernelIndices.ClearBuffer,
                (int)((buf.count + gsX - 1) / gsX),
                1,
                1
            );
        }

        private void UnionGraphicsBuffers(GraphicsBuffer dst, GraphicsBuffer src)
        {
            SetUnionBufferParameters(dst, src);
            DispatchUnionBuffer(dst);
        }

        private void SetUnionBufferParameters(GraphicsBuffer dst, GraphicsBuffer src)
        {
            m_CSSplatUtilities.SetBuffer((int)KernelIndices.OrBuffers, Props.SrcBuffer, src);
            m_CSSplatUtilities.SetBuffer((int)KernelIndices.OrBuffers, Props.DstBuffer, dst);
            m_CSSplatUtilities.SetInt(Props.BufferSize, dst.count);
        }

        private void DispatchUnionBuffer(GraphicsBuffer dst)
        {
            m_CSSplatUtilities.GetKernelThreadGroupSizes(
                (int)KernelIndices.OrBuffers,
                out var gsX,
                out _,
                out _
            );
            m_CSSplatUtilities.Dispatch(
                (int)KernelIndices.OrBuffers,
                (int)((dst.count + gsX - 1) / gsX),
                1,
                1
            );
        }
        #endregion

        #region Utility Functions
        private static float SortableUintToFloat(uint v)
        {
            uint mask = ((v >> 31) - 1) | 0x80000000u;
            return math.asfloat(v ^ mask);
        }
        #endregion

        #region Edit Counts and Bounds
        public void UpdateEditCountsAndBounds()
        {
            if (!ValidateEditBuffers())
            {
                ResetEditCountsAndBounds();
                return;
            }

            InitializeEditData();
            UpdateEditData();
            ProcessEditResults();
        }

        private bool ValidateEditBuffers()
        {
            return m_GpuEditSelected != null;
        }

        private void ResetEditCountsAndBounds()
        {
            editSelectedSplats = 0;
            editDeletedSplats = 0;
            editCutSplats = 0;
            editModified = false;
            editSelectedBounds = default;
        }

        private void InitializeEditData()
        {
            m_CSSplatUtilities.SetBuffer(
                (int)KernelIndices.InitEditData,
                Props.DstBuffer,
                m_GpuEditCountsBounds
            );
            m_CSSplatUtilities.Dispatch((int)KernelIndices.InitEditData, 1, 1, 1);
        }

        private void UpdateEditData()
        {
            using CommandBuffer cmb = new CommandBuffer();
            SetAssetDataOnCS(cmb, KernelIndices.UpdateEditData);
            SetUpdateEditDataParameters(cmb);
            DispatchUpdateEditData(cmb);
            Graphics.ExecuteCommandBuffer(cmb);
        }

        private void SetUpdateEditDataParameters(CommandBuffer cmb)
        {
            cmb.SetComputeBufferParam(
                m_CSSplatUtilities,
                (int)KernelIndices.UpdateEditData,
                Props.DstBuffer,
                m_GpuEditCountsBounds
            );
            cmb.SetComputeIntParam(m_CSSplatUtilities, Props.BufferSize, m_GpuEditSelected.count);
        }

        private void DispatchUpdateEditData(CommandBuffer cmb)
        {
            m_CSSplatUtilities.GetKernelThreadGroupSizes(
                (int)KernelIndices.UpdateEditData,
                out var gsX,
                out _,
                out _
            );
            cmb.DispatchCompute(
                m_CSSplatUtilities,
                (int)KernelIndices.UpdateEditData,
                (int)((m_GpuEditSelected.count + gsX - 1) / gsX),
                1,
                1
            );
        }

        private void ProcessEditResults()
        {
            var results = GetEditResults();
            UpdateEditCounts(results);
            UpdateEditBounds(results);
        }

        private uint[] GetEditResults()
        {
            uint[] res = new uint[m_GpuEditCountsBounds.count];
            m_GpuEditCountsBounds.GetData(res);
            return res;
        }

        private void UpdateEditCounts(uint[] results)
        {
            editSelectedSplats = results[0];
            editDeletedSplats = results[1];
            editCutSplats = results[2];
        }

        private void UpdateEditBounds(uint[] results)
        {
            var min = new Vector3(
                SortableUintToFloat(results[3]),
                SortableUintToFloat(results[4]),
                SortableUintToFloat(results[5])
            );
            var max = new Vector3(
                SortableUintToFloat(results[6]),
                SortableUintToFloat(results[7]),
                SortableUintToFloat(results[8])
            );

            var bounds = new Bounds();
            bounds.SetMinMax(min, max);

            if (bounds.extents.sqrMagnitude < 0.01f)
                bounds.extents = new Vector3(0.1f, 0.1f, 0.1f);

            editSelectedBounds = bounds;
        }
        #endregion

        #region Cutout Management
        private void UpdateCutoutsBuffer()
        {
            var bufferSize = CalculateCutoutBufferSize();
            EnsureCutoutBufferExists(bufferSize);
            UpdateCutoutData(bufferSize);
        }

        private int CalculateCutoutBufferSize()
        {
            var bufferSize = m_Cutouts?.Length ?? 0;
            return bufferSize == 0 ? 1 : bufferSize;
        }

        private void EnsureCutoutBufferExists(int bufferSize)
        {
            if (m_GpuEditCutouts == null || m_GpuEditCutouts.count != bufferSize)
            {
                m_GpuEditCutouts?.Dispose();
                m_GpuEditCutouts = new GraphicsBuffer(
                    GraphicsBuffer.Target.Structured,
                    bufferSize,
                    UnsafeUtility.SizeOf<GaussianCutout.ShaderData>()
                )
                {
                    name = "GaussianCutouts",
                };
            }
        }

        private void UpdateCutoutData(int bufferSize)
        {
            using var data = new NativeArray<GaussianCutout.ShaderData>(bufferSize, Allocator.Temp);

            if (m_Cutouts != null)
            {
                FillCutoutData(data);
            }

            m_GpuEditCutouts.SetData(data);
        }

        private void FillCutoutData(NativeArray<GaussianCutout.ShaderData> data)
        {
            var matrix = transform.localToWorldMatrix;
            for (var i = 0; i < m_Cutouts.Length; ++i)
            {
                data[i] = GaussianCutout.GetShaderData(m_Cutouts[i], matrix);
            }
        }
        #endregion

        #region Edit Buffer Management
        private bool EnsureEditingBuffers()
        {
            if (IsSortFree)
            {
                Debug.LogError(
                    "Sort-Free Gaussian assets do not support editing or splat copying because opacity-SH editing is not implemented.",
                    this
                );
                return false;
            }

            if (!ValidateEditRequirements())
                return false;

            if (m_GpuEditSelected == null)
            {
                CreateEditBuffers();
                InitializeEditBuffers();
            }

            return m_GpuEditSelected != null;
        }

        private bool ValidateEditRequirements()
        {
            return HasValidAsset && HasValidRenderSetup;
        }

        private void CreateEditBuffers()
        {
            var target =
                GraphicsBuffer.Target.Raw
                | GraphicsBuffer.Target.CopySource
                | GraphicsBuffer.Target.CopyDestination;
            var size = (m_SplatCount + 31) / 32;

            CreateSelectionBuffers(target, size);
            CreateCountsBoundsBuffer(target);
        }

        private void CreateSelectionBuffers(GraphicsBuffer.Target target, int size)
        {
            m_GpuEditSelected = new GraphicsBuffer(target, size, 4)
            {
                name = "GaussianSplatSelected",
            };
            m_GpuEditSelectedMouseDown = new GraphicsBuffer(target, size, 4)
            {
                name = "GaussianSplatSelectedInit",
            };
            m_GpuEditDeleted = new GraphicsBuffer(target, size, 4)
            {
                name = "GaussianSplatDeleted",
            };
        }

        private void CreateCountsBoundsBuffer(GraphicsBuffer.Target target)
        {
            // selected count, deleted bound, cut count, float3 min, float3 max
            m_GpuEditCountsBounds = new GraphicsBuffer(target, 3 + 6, 4)
            {
                name = "GaussianSplatEditData",
            };
        }

        private void InitializeEditBuffers()
        {
            ClearGraphicsBuffer(m_GpuEditSelected);
            ClearGraphicsBuffer(m_GpuEditSelectedMouseDown);
            ClearGraphicsBuffer(m_GpuEditDeleted);
        }
        #endregion

        #region Edit State Storage
        public void EditStoreSelectionMouseDown()
        {
            if (!EnsureEditingBuffers())
                return;

            Graphics.CopyBuffer(m_GpuEditSelected, m_GpuEditSelectedMouseDown);
        }

        public void EditStorePosMouseDown()
        {
            EnsurePosMouseDownBuffer();
            Graphics.CopyBuffer(m_GpuPosData, m_GpuEditPosMouseDown);
        }

        public void EditStoreOtherMouseDown()
        {
            EnsureOtherMouseDownBuffer();
            Graphics.CopyBuffer(m_GpuOtherData, m_GpuEditOtherMouseDown);
        }

        private void EnsurePosMouseDownBuffer()
        {
            if (m_GpuEditPosMouseDown == null)
            {
                m_GpuEditPosMouseDown = new GraphicsBuffer(
                    m_GpuPosData.target | GraphicsBuffer.Target.CopyDestination,
                    m_GpuPosData.count,
                    m_GpuPosData.stride
                )
                {
                    name = "GaussianSplatEditPosMouseDown",
                };
            }
        }

        private void EnsureOtherMouseDownBuffer()
        {
            if (m_GpuEditOtherMouseDown == null)
            {
                m_GpuEditOtherMouseDown = new GraphicsBuffer(
                    m_GpuOtherData.target | GraphicsBuffer.Target.CopyDestination,
                    m_GpuOtherData.count,
                    m_GpuOtherData.stride
                )
                {
                    name = "GaussianSplatEditOtherMouseDown",
                };
            }
        }
        #endregion

        #region Selection Update
        public void EditUpdateSelection(Vector2 rectMin, Vector2 rectMax, Camera cam, bool subtract)
        {
            if (!EnsureEditingBuffers())
                return;

            RestoreSelectionFromMouseDown();
            UpdateSelectionWithRect(rectMin, rectMax, cam, subtract);
            UpdateEditCountsAndBounds();
        }

        private void RestoreSelectionFromMouseDown()
        {
            Graphics.CopyBuffer(m_GpuEditSelectedMouseDown, m_GpuEditSelected);
        }

        private void UpdateSelectionWithRect(
            Vector2 rectMin,
            Vector2 rectMax,
            Camera cam,
            bool subtract
        )
        {
            var matrices = CalculateSelectionMatrices(cam);
            var parameters = CalculateSelectionParameters(cam, rectMin, rectMax, subtract);

            using var cmb = new CommandBuffer { name = "SplatSelectionUpdate" };
            SetAssetDataOnCS(cmb, KernelIndices.SelectionUpdate);
            SetSelectionParameters(cmb, matrices, parameters);
            DispatchUtilsAndExecute(cmb, KernelIndices.SelectionUpdate, m_SplatCount);
        }

        private (
            Matrix4x4 matView,
            Matrix4x4 matProj,
            Matrix4x4 matO2W,
            Matrix4x4 matW2O
        ) CalculateSelectionMatrices(Camera cam)
        {
            var tr = transform;
            var matView = cam.worldToCameraMatrix;
            var matProj = GL.GetGPUProjectionMatrix(cam.projectionMatrix, true);
            var matO2W = tr.localToWorldMatrix;
            var matW2O = tr.worldToLocalMatrix;

            return (matView, matProj, matO2W, matW2O);
        }

        private (
            Vector4 screenParams,
            Vector4 cameraPos,
            Vector4 selectionRect,
            int selectionMode
        ) CalculateSelectionParameters(Camera cam, Vector2 rectMin, Vector2 rectMax, bool subtract)
        {
            var screenW = cam.pixelWidth;
            var screenH = cam.pixelHeight;
            var screenParams = new Vector4(screenW, screenH, 0, 0);
            var cameraPos = cam.transform.position;
            var selectionRect = new Vector4(rectMin.x, rectMax.y, rectMax.x, rectMin.y);
            var selectionMode = subtract ? 0 : 1;

            return (screenParams, cameraPos, selectionRect, selectionMode);
        }

        private void SetSelectionParameters(
            CommandBuffer cmb,
            (Matrix4x4 matView, Matrix4x4 matProj, Matrix4x4 matO2W, Matrix4x4 matW2O) matrices,
            (
                Vector4 screenParams,
                Vector4 cameraPos,
                Vector4 selectionRect,
                int selectionMode
            ) parameters
        )
        {
            var (matView, matProj, matO2W, matW2O) = matrices;
            var (screenParams, cameraPos, selectionRect, selectionMode) = parameters;

            cmb.SetComputeMatrixParam(m_CSSplatUtilities, Props.MatrixMV, matView * matO2W);
            cmb.SetComputeMatrixParam(m_CSSplatUtilities, Props.MatrixObjectToWorld, matO2W);
            cmb.SetComputeMatrixParam(m_CSSplatUtilities, Props.MatrixWorldToObject, matW2O);

            cmb.SetComputeVectorParam(m_CSSplatUtilities, Props.VecScreenParams, screenParams);
            cmb.SetComputeVectorParam(m_CSSplatUtilities, Props.VecWorldSpaceCameraPos, cameraPos);
            cmb.SetComputeVectorParam(m_CSSplatUtilities, "_SelectionRect", selectionRect);
            cmb.SetComputeIntParam(m_CSSplatUtilities, Props.SelectionMode, selectionMode);
        }
        #endregion

        #region Selection Translation
        public void EditTranslateSelection(Vector3 localSpacePosDelta)
        {
            if (!EnsureEditingBuffers())
                return;

            using var cmb = new CommandBuffer { name = "SplatTranslateSelection" };
            SetAssetDataOnCS(cmb, KernelIndices.TranslateSelection);
            SetTranslationParameters(cmb, localSpacePosDelta);
            DispatchUtilsAndExecute(cmb, KernelIndices.TranslateSelection, m_SplatCount);
            UpdateEditCountsAndBounds();
            editModified = true;
        }

        private void SetTranslationParameters(CommandBuffer cmb, Vector3 localSpacePosDelta)
        {
            cmb.SetComputeVectorParam(m_CSSplatUtilities, Props.SelectionDelta, localSpacePosDelta);
        }
        #endregion

        #region Selection Rotation
        public void EditRotateSelection(
            Vector3 localSpaceCenter,
            Matrix4x4 localToWorld,
            Matrix4x4 worldToLocal,
            Quaternion rotation
        )
        {
            if (!ValidateRotationRequirements())
                return;

            using var cmb = new CommandBuffer { name = "SplatRotateSelection" };
            SetAssetDataOnCS(cmb, KernelIndices.RotateSelection);
            SetRotationParameters(cmb, localSpaceCenter, localToWorld, worldToLocal, rotation);
            DispatchUtilsAndExecute(cmb, KernelIndices.RotateSelection, m_SplatCount);
            UpdateEditCountsAndBounds();
            editModified = true;
        }

        private bool ValidateRotationRequirements()
        {
            return EnsureEditingBuffers()
                && m_GpuEditPosMouseDown != null
                && m_GpuEditOtherMouseDown != null;
        }

        private void SetRotationParameters(
            CommandBuffer cmb,
            Vector3 localSpaceCenter,
            Matrix4x4 localToWorld,
            Matrix4x4 worldToLocal,
            Quaternion rotation
        )
        {
            cmb.SetComputeBufferParam(
                m_CSSplatUtilities,
                (int)KernelIndices.RotateSelection,
                Props.SplatPosMouseDown,
                m_GpuEditPosMouseDown
            );
            cmb.SetComputeBufferParam(
                m_CSSplatUtilities,
                (int)KernelIndices.RotateSelection,
                Props.SplatOtherMouseDown,
                m_GpuEditOtherMouseDown
            );
            cmb.SetComputeVectorParam(m_CSSplatUtilities, Props.SelectionCenter, localSpaceCenter);
            cmb.SetComputeMatrixParam(m_CSSplatUtilities, Props.MatrixObjectToWorld, localToWorld);
            cmb.SetComputeMatrixParam(m_CSSplatUtilities, Props.MatrixWorldToObject, worldToLocal);
            cmb.SetComputeVectorParam(
                m_CSSplatUtilities,
                Props.SelectionDeltaRot,
                new Vector4(rotation.x, rotation.y, rotation.z, rotation.w)
            );
        }
        #endregion

        #region Selection Scaling
        public void EditScaleSelection(
            Vector3 localSpaceCenter,
            Matrix4x4 localToWorld,
            Matrix4x4 worldToLocal,
            Vector3 scale
        )
        {
            if (!ValidateScalingRequirements())
                return;

            using var cmb = new CommandBuffer { name = "SplatScaleSelection" };
            SetAssetDataOnCS(cmb, KernelIndices.ScaleSelection);
            SetScalingParameters(cmb, localSpaceCenter, localToWorld, worldToLocal, scale);
            DispatchUtilsAndExecute(cmb, KernelIndices.ScaleSelection, m_SplatCount);
            UpdateEditCountsAndBounds();
            editModified = true;
        }

        private bool ValidateScalingRequirements()
        {
            return EnsureEditingBuffers() && m_GpuEditPosMouseDown != null;
        }

        private void SetScalingParameters(
            CommandBuffer cmb,
            Vector3 localSpaceCenter,
            Matrix4x4 localToWorld,
            Matrix4x4 worldToLocal,
            Vector3 scale
        )
        {
            cmb.SetComputeBufferParam(
                m_CSSplatUtilities,
                (int)KernelIndices.ScaleSelection,
                Props.SplatPosMouseDown,
                m_GpuEditPosMouseDown
            );
            cmb.SetComputeVectorParam(m_CSSplatUtilities, Props.SelectionCenter, localSpaceCenter);
            cmb.SetComputeMatrixParam(m_CSSplatUtilities, Props.MatrixObjectToWorld, localToWorld);
            cmb.SetComputeMatrixParam(m_CSSplatUtilities, Props.MatrixWorldToObject, worldToLocal);
            cmb.SetComputeVectorParam(m_CSSplatUtilities, Props.SelectionDelta, scale);
        }
        #endregion

        #region Selection Management
        public void EditDeleteSelected()
        {
            if (!EnsureEditingBuffers())
                return;

            UnionGraphicsBuffers(m_GpuEditDeleted, m_GpuEditSelected);
            EditDeselectAll();
            UpdateEditCountsAndBounds();

            if (editDeletedSplats != 0)
                editModified = true;
        }

        public void EditSelectAll()
        {
            if (!EnsureEditingBuffers())
                return;

            using var cmb = new CommandBuffer { name = "SplatSelectAll" };
            SetAssetDataOnCS(cmb, KernelIndices.SelectAll);
            SetSelectAllParameters(cmb);
            DispatchUtilsAndExecute(cmb, KernelIndices.SelectAll, m_GpuEditSelected.count);
            UpdateEditCountsAndBounds();
        }

        private void SetSelectAllParameters(CommandBuffer cmb)
        {
            cmb.SetComputeBufferParam(
                m_CSSplatUtilities,
                (int)KernelIndices.SelectAll,
                Props.DstBuffer,
                m_GpuEditSelected
            );
            cmb.SetComputeIntParam(m_CSSplatUtilities, Props.BufferSize, m_GpuEditSelected.count);
        }
        #endregion

        #region Selection Management (Continued)
        public void EditDeselectAll()
        {
            if (!EnsureEditingBuffers())
                return;

            ClearGraphicsBuffer(m_GpuEditSelected);
            UpdateEditCountsAndBounds();
        }

        public void EditInvertSelection()
        {
            if (!EnsureEditingBuffers())
                return;

            using var cmb = new CommandBuffer { name = "SplatInvertSelection" };
            SetAssetDataOnCS(cmb, KernelIndices.InvertSelection);
            SetInvertSelectionParameters(cmb);
            DispatchUtilsAndExecute(cmb, KernelIndices.InvertSelection, m_GpuEditSelected.count);
            UpdateEditCountsAndBounds();
        }

        private void SetInvertSelectionParameters(CommandBuffer cmb)
        {
            cmb.SetComputeBufferParam(
                m_CSSplatUtilities,
                (int)KernelIndices.InvertSelection,
                Props.DstBuffer,
                m_GpuEditSelected
            );
            cmb.SetComputeIntParam(m_CSSplatUtilities, Props.BufferSize, m_GpuEditSelected.count);
        }
        #endregion

        #region Data Export
        public bool EditExportData(GraphicsBuffer dstData, bool bakeTransform)
        {
            if (!EnsureEditingBuffers())
                return false;

            var transformData = CalculateTransformData(bakeTransform);

            using var cmb = new CommandBuffer { name = "SplatExportData" };
            SetAssetDataOnCS(cmb, KernelIndices.ExportData);
            SetExportParameters(cmb, transformData, dstData);
            DispatchUtilsAndExecute(cmb, KernelIndices.ExportData, m_SplatCount);

            return true;
        }

        private (
            int flags,
            Quaternion bakeRot,
            Vector3 bakeScale,
            Matrix4x4 localToWorld
        ) CalculateTransformData(bool bakeTransform)
        {
            var tr = transform;
            var flags = bakeTransform ? 1 : 0;
            var bakeRot = tr.localRotation;
            var bakeScale = tr.localScale;
            var localToWorld = tr.localToWorldMatrix;

            return (flags, bakeRot, bakeScale, localToWorld);
        }

        private void SetExportParameters(
            CommandBuffer cmb,
            (
                int flags,
                Quaternion bakeRot,
                Vector3 bakeScale,
                Matrix4x4 localToWorld
            ) transformData,
            GraphicsBuffer dstData
        )
        {
            var (flags, bakeRot, bakeScale, localToWorld) = transformData;

            cmb.SetComputeIntParam(m_CSSplatUtilities, "_ExportTransformFlags", flags);
            cmb.SetComputeVectorParam(
                m_CSSplatUtilities,
                "_ExportTransformRotation",
                new Vector4(bakeRot.x, bakeRot.y, bakeRot.z, bakeRot.w)
            );
            cmb.SetComputeVectorParam(m_CSSplatUtilities, "_ExportTransformScale", bakeScale);
            cmb.SetComputeMatrixParam(m_CSSplatUtilities, Props.MatrixObjectToWorld, localToWorld);
            cmb.SetComputeBufferParam(
                m_CSSplatUtilities,
                (int)KernelIndices.ExportData,
                "_ExportBuffer",
                dstData
            );
        }
        #endregion

        #region Splat Count Management
        public void EditSetSplatCount(int newSplatCount)
        {
            if (IsSortFree)
            {
                Debug.LogError(
                    "Sort-Free Gaussian assets do not support splat count changes because opacity-SH resizing is not implemented.",
                    this
                );
                return;
            }

            if (!ValidateNewSplatCount(newSplatCount))
                return;

            if (newSplatCount == splatCount)
                return;

            var strides = CalculateDataStrides();
            var newBuffers = CreateNewBuffers(newSplatCount, strides);
            var newEditBuffers = CreateNewEditBuffers(newSplatCount);

            CopyExistingData(newBuffers, newEditBuffers, newSplatCount);
            ReplaceBuffers(newBuffers, newEditBuffers, newSplatCount);
        }

        private bool ValidateNewSplatCount(int newSplatCount)
        {
            if (newSplatCount <= 0 || newSplatCount > GaussianSplatAsset.kMaxSplats)
            {
                Debug.LogError($"Invalid new splat count: {newSplatCount}");
                return false;
            }

            if (asset.hasChunkData)
            {
                Debug.LogError("Only splats with VeryHigh quality can be resized");
                return false;
            }

            return true;
        }

        private (int posStride, int otherStride, int shStride) CalculateDataStrides()
        {
            var posStride = (int)(asset.posDataSize / asset.splatCount);
            var otherStride = (int)(asset.otherDataSize / asset.splatCount);
            var shStride = (int)(asset.shDataSize / asset.splatCount);

            return (posStride, otherStride, shStride);
        }

        private (
            GraphicsBuffer newPosData,
            GraphicsBuffer newOtherData,
            GraphicsBuffer newSHData,
            RenderTexture newColorData,
            GraphicsBuffer newGpuView
        ) CreateNewBuffers(
            int newSplatCount,
            (int posStride, int otherStride, int shStride) strides
        )
        {
            var (posStride, otherStride, shStride) = strides;

            var newPosData = new GraphicsBuffer(
                GraphicsBuffer.Target.Raw | GraphicsBuffer.Target.CopySource,
                newSplatCount * posStride / 4,
                4
            )
            {
                name = "GaussianPosData",
            };

            var newOtherData = new GraphicsBuffer(
                GraphicsBuffer.Target.Raw | GraphicsBuffer.Target.CopySource,
                newSplatCount * otherStride / 4,
                4
            )
            {
                name = "GaussianOtherData",
            };

            var newSHData = new GraphicsBuffer(
                GraphicsBuffer.Target.Raw,
                newSplatCount * shStride / 4,
                4
            )
            {
                name = "GaussianSHData",
            };

            var (texWidth, texHeight) = GaussianSplatAsset.CalcTextureSize(newSplatCount);
            var texFormat = GaussianSplatAsset.ColorFormatToGraphics(asset.colorFormat);
            var newColorData = new RenderTexture(
                texWidth,
                texHeight,
                texFormat,
                GraphicsFormat.None
            )
            {
                name = "GaussianColorData",
                enableRandomWrite = true,
            };
            newColorData.Create();

            var newGpuView = new GraphicsBuffer(
                GraphicsBuffer.Target.Structured,
                newSplatCount,
                kGpuViewDataSize
            );

            return (newPosData, newOtherData, newSHData, newColorData, newGpuView);
        }

        private (
            GraphicsBuffer newEditSelected,
            GraphicsBuffer newEditSelectedMouseDown,
            GraphicsBuffer newEditDeleted
        ) CreateNewEditBuffers(int newSplatCount)
        {
            var selTarget =
                GraphicsBuffer.Target.Raw
                | GraphicsBuffer.Target.CopySource
                | GraphicsBuffer.Target.CopyDestination;
            var selSize = (newSplatCount + 31) / 32;

            var newEditSelected = new GraphicsBuffer(selTarget, selSize, 4)
            {
                name = "GaussianSplatSelected",
            };
            var newEditSelectedMouseDown = new GraphicsBuffer(selTarget, selSize, 4)
            {
                name = "GaussianSplatSelectedInit",
            };
            var newEditDeleted = new GraphicsBuffer(selTarget, selSize, 4)
            {
                name = "GaussianSplatDeleted",
            };

            ClearGraphicsBuffer(newEditSelected);
            ClearGraphicsBuffer(newEditSelectedMouseDown);
            ClearGraphicsBuffer(newEditDeleted);

            return (newEditSelected, newEditSelectedMouseDown, newEditDeleted);
        }

        private void CopyExistingData(
            (
                GraphicsBuffer newPosData,
                GraphicsBuffer newOtherData,
                GraphicsBuffer newSHData,
                RenderTexture newColorData,
                GraphicsBuffer newGpuView
            ) newBuffers,
            (
                GraphicsBuffer newEditSelected,
                GraphicsBuffer newEditSelectedMouseDown,
                GraphicsBuffer newEditDeleted
            ) newEditBuffers,
            int newSplatCount
        )
        {
            var (newPosData, newOtherData, newSHData, newColorData, newGpuView) = newBuffers;
            var (newEditSelected, newEditSelectedMouseDown, newEditDeleted) = newEditBuffers;

            if (!IsSortFree)
                InitSortBuffers(newSplatCount);
            EditCopySplats(
                transform,
                newPosData,
                newOtherData,
                newSHData,
                newColorData,
                newEditDeleted,
                newSplatCount,
                0,
                0,
                m_SplatCount
            );
        }

        private void ReplaceBuffers(
            (
                GraphicsBuffer newPosData,
                GraphicsBuffer newOtherData,
                GraphicsBuffer newSHData,
                RenderTexture newColorData,
                GraphicsBuffer newGpuView
            ) newBuffers,
            (
                GraphicsBuffer newEditSelected,
                GraphicsBuffer newEditSelectedMouseDown,
                GraphicsBuffer newEditDeleted
            ) newEditBuffers,
            int newSplatCount
        )
        {
            var (newPosData, newOtherData, newSHData, newColorData, newGpuView) = newBuffers;
            var (newEditSelected, newEditSelectedMouseDown, newEditDeleted) = newEditBuffers;

            DisposeOldBuffers();

            m_GpuPosData = newPosData;
            m_GpuOtherData = newOtherData;
            m_GpuSHData = newSHData;
            m_GpuColorData = newColorData;
            m_GpuView = newGpuView;
            m_GpuEditSelected = newEditSelected;
            m_GpuEditSelectedMouseDown = newEditSelectedMouseDown;
            m_GpuEditDeleted = newEditDeleted;

            DisposeBuffer(ref m_GpuEditPosMouseDown);
            DisposeBuffer(ref m_GpuEditOtherMouseDown);

            m_SplatCount = newSplatCount;
            editModified = true;
        }

        private void DisposeOldBuffers()
        {
            m_GpuPosData.Dispose();
            m_GpuOtherData.Dispose();
            m_GpuSHData.Dispose();
            DestroyImmediate(m_GpuColorData);
            m_GpuView.Dispose();

            m_GpuEditSelected?.Dispose();
            m_GpuEditSelectedMouseDown?.Dispose();
            m_GpuEditDeleted?.Dispose();
        }
        #endregion

        #region Splat Copying
        public void EditCopySplatsInto(
            GaussianSplatRenderer dst,
            int copySrcStartIndex,
            int copyDstStartIndex,
            int copyCount
        )
        {
            if (dst == null)
            {
                Debug.LogError("Destination renderer is null");
                return;
            }

            EditCopySplats(
                dst.transform,
                dst.m_GpuPosData,
                dst.m_GpuOtherData,
                dst.m_GpuSHData,
                dst.m_GpuColorData,
                dst.m_GpuEditDeleted,
                dst.splatCount,
                copySrcStartIndex,
                copyDstStartIndex,
                copyCount
            );
            dst.editModified = true;
        }
        #endregion

        #region Splat Copying Implementation
        public void EditCopySplats(
            Transform dstTransform,
            GraphicsBuffer dstPos,
            GraphicsBuffer dstOther,
            GraphicsBuffer dstSH,
            Texture dstColor,
            GraphicsBuffer dstEditDeleted,
            int dstSize,
            int copySrcStartIndex,
            int copyDstStartIndex,
            int copyCount
        )
        {
            if (!EnsureEditingBuffers())
                return;

            var copyMatrix = CalculateCopyMatrix(dstTransform);
            var copyParams = CalculateCopyParameters(
                copySrcStartIndex,
                copyDstStartIndex,
                copyCount,
                dstSize
            );

            using var cmb = new CommandBuffer { name = "SplatCopy" };
            SetAssetDataOnCS(cmb, KernelIndices.CopySplats);
            SetCopyParameters(
                cmb,
                dstPos,
                dstOther,
                dstSH,
                dstColor,
                dstEditDeleted,
                copyParams,
                copyMatrix
            );
            DispatchUtilsAndExecute(cmb, KernelIndices.CopySplats, copyCount);
        }

        private (Matrix4x4 copyMatrix, Quaternion copyRot, Vector3 copyScale) CalculateCopyMatrix(
            Transform dstTransform
        )
        {
            var copyMatrix = dstTransform.worldToLocalMatrix * transform.localToWorldMatrix;
            var copyRot = copyMatrix.rotation;
            var copyScale = copyMatrix.lossyScale;

            return (copyMatrix, copyRot, copyScale);
        }

        private (
            int dstSize,
            int copySrcStartIndex,
            int copyDstStartIndex,
            int copyCount
        ) CalculateCopyParameters(
            int copySrcStartIndex,
            int copyDstStartIndex,
            int copyCount,
            int dstSize
        )
        {
            return (dstSize, copySrcStartIndex, copyDstStartIndex, copyCount);
        }

        private void SetCopyParameters(
            CommandBuffer cmb,
            GraphicsBuffer dstPos,
            GraphicsBuffer dstOther,
            GraphicsBuffer dstSH,
            Texture dstColor,
            GraphicsBuffer dstEditDeleted,
            (int dstSize, int copySrcStartIndex, int copyDstStartIndex, int copyCount) copyParams,
            (Matrix4x4 copyMatrix, Quaternion copyRot, Vector3 copyScale) transformData
        )
        {
            var (dstSize, copySrcStartIndex, copyDstStartIndex, copyCount) = copyParams;
            var (copyMatrix, copyRot, copyScale) = transformData;

            cmb.SetComputeBufferParam(
                m_CSSplatUtilities,
                (int)KernelIndices.CopySplats,
                "_CopyDstPos",
                dstPos
            );
            cmb.SetComputeBufferParam(
                m_CSSplatUtilities,
                (int)KernelIndices.CopySplats,
                "_CopyDstOther",
                dstOther
            );
            cmb.SetComputeBufferParam(
                m_CSSplatUtilities,
                (int)KernelIndices.CopySplats,
                "_CopyDstSH",
                dstSH
            );
            cmb.SetComputeTextureParam(
                m_CSSplatUtilities,
                (int)KernelIndices.CopySplats,
                "_CopyDstColor",
                dstColor
            );
            cmb.SetComputeBufferParam(
                m_CSSplatUtilities,
                (int)KernelIndices.CopySplats,
                "_CopyDstEditDeleted",
                dstEditDeleted
            );

            cmb.SetComputeIntParam(m_CSSplatUtilities, "_CopyDstSize", dstSize);
            cmb.SetComputeIntParam(m_CSSplatUtilities, "_CopySrcStartIndex", copySrcStartIndex);
            cmb.SetComputeIntParam(m_CSSplatUtilities, "_CopyDstStartIndex", copyDstStartIndex);
            cmb.SetComputeIntParam(m_CSSplatUtilities, "_CopyCount", copyCount);

            cmb.SetComputeVectorParam(
                m_CSSplatUtilities,
                "_CopyTransformRotation",
                new Vector4(copyRot.x, copyRot.y, copyRot.z, copyRot.w)
            );
            cmb.SetComputeVectorParam(m_CSSplatUtilities, "_CopyTransformScale", copyScale);
            cmb.SetComputeMatrixParam(m_CSSplatUtilities, "_CopyTransformMatrix", copyMatrix);
        }
        #endregion

        #region Utility Methods
        private void DispatchUtilsAndExecute(CommandBuffer cmb, KernelIndices kernel, int count)
        {
            m_CSSplatUtilities.GetKernelThreadGroupSizes((int)kernel, out uint gsX, out _, out _);
            cmb.DispatchCompute(
                m_CSSplatUtilities,
                (int)kernel,
                (int)((count + gsX - 1) / gsX),
                1,
                1
            );
            Graphics.ExecuteCommandBuffer(cmb);
        }

        public GraphicsBuffer GpuEditDeleted => m_GpuEditDeleted;

        public (
            int indexCount,
            int instanceCount,
            MeshTopology topology,
            Material displayMaterial
        ) GetRenderParameters()
        {
            EnsureSortFreeReady();

            return m_CurrentRenderMode switch
            {
                RenderMode.DebugBoxes => (36, splatCount, MeshTopology.Points, m_MatDebugBoxes),
                RenderMode.DebugChunkBounds => (
                    36,
                    m_GpuChunksValid ? m_GpuChunks.count : 0,
                    MeshTopology.Points,
                    m_MatDebugBoxes
                ),
                RenderMode.DebugPoints => (6, splatCount, MeshTopology.Triangles, m_MatDebugPoints),
                RenderMode.Splats => (
                    6,
                    splatCount,
                    MeshTopology.Triangles,
                    IsSortFreeRenderingActive ? m_MatSplatsSortFree : m_MatSplats
                ),
                RenderMode.DebugPointIndices => (
                    6,
                    splatCount,
                    MeshTopology.Triangles,
                    m_MatDebugPoints
                ),
                _ => throw new ArgumentOutOfRangeException(),
            };
        }
        #endregion
    }
}
