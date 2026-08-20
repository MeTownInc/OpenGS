// SPDX-License-Identifier: MIT

using System;
using Unity.Collections.LowLevel.Unsafe;
using Unity.Mathematics;
using UnityEngine;
using UnityEngine.Experimental.Rendering;

namespace GaussianSplatting.Runtime
{
    public class GaussianSplatAsset : ScriptableObject
    {
        #region Constants
        public const int kCurrentVersion = 2023_10_20;

        public const int kChunkSize = 256;

        public const int kTextureWidth = 2048;

        public const int kMaxSplats = 8_600_000;

        public const int kOpacitySHDataStride = 80;
        #endregion

        #region Serialized Fields
        [SerializeField]
        private int m_FormatVersion;

        [SerializeField]
        private int m_SplatCount;

        [SerializeField]
        private Vector3 m_BoundsMin;

        [SerializeField]
        private Vector3 m_BoundsMax;

        [SerializeField]
        private Hash128 m_DataHash;
        #endregion

        #region Public Properties
        public int formatVersion => m_FormatVersion;

        public int splatCount => m_SplatCount;

        public Vector3 boundsMin => m_BoundsMin;

        public Vector3 boundsMax => m_BoundsMax;

        public Hash128 dataHash => m_DataHash;
        #endregion

        #region Enums
        public enum VectorFormat
        {
            Float32,
            Norm16,
            Norm11,
            Norm6,
        }

        public enum ColorFormat
        {
            Float32x4,
            Float16x4,
            Norm8x4,
            BC7,
        }

        public enum SHFormat
        {
            Float32,
            Float16,
            Norm11,
            Norm6,
            Cluster64k,
            Cluster32k,
            Cluster16k,
            Cluster8k,
            Cluster4k,
        }
        #endregion

        #region Data Structures
        public struct SHTableItemFloat32
        {
            public float3 sh1,
                sh2,
                sh3,
                sh4,
                sh5,
                sh6,
                sh7,
                sh8,
                sh9,
                shA,
                shB,
                shC,
                shD,
                shE,
                shF;

            public float3 shPadding;
        }

        public struct SHTableItemFloat16
        {
            public half3 sh1,
                sh2,
                sh3,
                sh4,
                sh5,
                sh6,
                sh7,
                sh8,
                sh9,
                shA,
                shB,
                shC,
                shD,
                shE,
                shF;

            public half3 shPadding;
        }

        public struct SHTableItemNorm11
        {
            public uint sh1,
                sh2,
                sh3,
                sh4,
                sh5,
                sh6,
                sh7,
                sh8,
                sh9,
                shA,
                shB,
                shC,
                shD,
                shE,
                shF;
        }

        public struct SHTableItemNorm6
        {
            public ushort sh1,
                sh2,
                sh3,
                sh4,
                sh5,
                sh6,
                sh7,
                sh8,
                sh9,
                shA,
                shB,
                shC,
                shD,
                shE,
                shF;

            public ushort shPadding;
        }

        public struct ChunkInfo
        {
            public uint colR,
                colG,
                colB,
                colA;

            public float2 posX,
                posY,
                posZ;

            public uint sclX,
                sclY,
                sclZ;

            public uint shR,
                shG,
                shB;
        }

        [Serializable]
        public struct CameraInfo
        {
            public Vector3 pos;

            public Vector3 axisX,
                axisY,
                axisZ;

            public float fov;
        }
        #endregion

        #region Format Utilities
        public static int GetVectorSize(VectorFormat fmt)
        {
            return fmt switch
            {
                VectorFormat.Float32 => 12,
                VectorFormat.Norm16 => 6,
                VectorFormat.Norm11 => 4,
                VectorFormat.Norm6 => 2,
                _ => throw new ArgumentOutOfRangeException(nameof(fmt), fmt, null),
            };
        }

        public static int GetColorSize(ColorFormat fmt)
        {
            return fmt switch
            {
                ColorFormat.Float32x4 => 16,
                ColorFormat.Float16x4 => 8,
                ColorFormat.Norm8x4 => 4,
                ColorFormat.BC7 => 1,
                _ => throw new ArgumentOutOfRangeException(nameof(fmt), fmt, null),
            };
        }

        public static int GetSHCount(SHFormat fmt, int splatCount)
        {
            return fmt switch
            {
                SHFormat.Float32 => splatCount,
                SHFormat.Float16 => splatCount,
                SHFormat.Norm11 => splatCount,
                SHFormat.Norm6 => splatCount,
                SHFormat.Cluster64k => 64 * 1024,
                SHFormat.Cluster32k => 32 * 1024,
                SHFormat.Cluster16k => 16 * 1024,
                SHFormat.Cluster8k => 8 * 1024,
                SHFormat.Cluster4k => 4 * 1024,
                _ => throw new ArgumentOutOfRangeException(nameof(fmt), fmt, null),
            };
        }

        public static (int, int) CalcTextureSize(int splatCount)
        {
            int width = kTextureWidth;
            int height = math.max(1, (splatCount + width - 1) / width);

            int blockHeight = 16;
            height = (height + blockHeight - 1) / blockHeight * blockHeight;
            return (width, height);
        }

        /// <returns>GraphicsFormat</returns>
        public static GraphicsFormat ColorFormatToGraphics(ColorFormat format)
        {
            return format switch
            {
                ColorFormat.Float32x4 => GraphicsFormat.R32G32B32A32_SFloat,
                ColorFormat.Float16x4 => GraphicsFormat.R16G16B16A16_SFloat,
                ColorFormat.Norm8x4 => GraphicsFormat.R8G8B8A8_UNorm,
                ColorFormat.BC7 => GraphicsFormat.RGBA_BC7_UNorm,
                _ => throw new ArgumentOutOfRangeException(nameof(format), format, null),
            };
        }

        public static int GetOtherSizeNoSHIndex(VectorFormat scaleFormat)
        {
            return 4 + GetVectorSize(scaleFormat);
        }
        #endregion

        #region Data Size Calculations
        public static long CalcPosDataSize(int splatCount, VectorFormat formatPos)
        {
            return splatCount * GetVectorSize(formatPos);
        }

        public static long CalcOtherDataSize(int splatCount, VectorFormat formatScale)
        {
            return splatCount * GetOtherSizeNoSHIndex(formatScale);
        }

        public static long CalcColorDataSize(int splatCount, ColorFormat formatColor)
        {
            var (width, height) = CalcTextureSize(splatCount);
            return width * height * GetColorSize(formatColor);
        }

        public static long CalcSHDataSize(int splatCount, SHFormat formatSh)
        {
            int shCount = GetSHCount(formatSh, splatCount);
            return formatSh switch
            {
                SHFormat.Float32 => shCount * UnsafeUtility.SizeOf<SHTableItemFloat32>(),
                SHFormat.Float16 => shCount * UnsafeUtility.SizeOf<SHTableItemFloat16>(),
                SHFormat.Norm11 => shCount * UnsafeUtility.SizeOf<SHTableItemNorm11>(),
                SHFormat.Norm6 => shCount * UnsafeUtility.SizeOf<SHTableItemNorm6>(),
                _ => shCount * UnsafeUtility.SizeOf<SHTableItemFloat16>() + splatCount * 2,
            };
        }

        public static long CalcChunkDataSize(int splatCount)
        {
            int chunkCount = (splatCount + kChunkSize - 1) / kChunkSize;
            return chunkCount * UnsafeUtility.SizeOf<ChunkInfo>();
        }
        #endregion

        #region Asset Data Fields
        [SerializeField]
        private VectorFormat m_PosFormat = VectorFormat.Norm11;

        [SerializeField]
        private VectorFormat m_ScaleFormat = VectorFormat.Norm11;

        [SerializeField]
        private SHFormat m_SHFormat = SHFormat.Norm11;

        [SerializeField]
        private ColorFormat m_ColorFormat;

        [SerializeField]
        private TextAsset m_PosData;

        [SerializeField]
        private TextAsset m_ColorData;

        [SerializeField]
        private TextAsset m_OtherData;

        [SerializeField]
        private TextAsset m_SHData;

        [SerializeField]
        private TextAsset m_ChunkData;

        [SerializeField]
        private TextAsset m_OpacitySHData;

        [SerializeField]
        private float m_SortFreeSigma;

        [SerializeField]
        private float m_SortFreeBackgroundWeight;

        [SerializeField]
        private bool m_IsSortFree;

        [SerializeField]
        private CameraInfo[] m_Cameras;

        [System.NonSerialized]
        byte[] m_RuntimePosBytes;

        [System.NonSerialized]
        byte[] m_RuntimeOtherBytes;

        [System.NonSerialized]
        byte[] m_RuntimeColorBytes;

        [System.NonSerialized]
        byte[] m_RuntimeSHBytes;

        [System.NonSerialized]
        byte[] m_RuntimeChunkBytes;

        [System.NonSerialized]
        byte[] m_RuntimeOpacitySHBytes;
        #endregion

        #region Asset Data Properties
        public VectorFormat posFormat => m_PosFormat;

        public VectorFormat scaleFormat => m_ScaleFormat;

        public SHFormat shFormat => m_SHFormat;

        public ColorFormat colorFormat => m_ColorFormat;

        public TextAsset posData => m_PosData;

        public TextAsset colorData => m_ColorData;

        public TextAsset otherData => m_OtherData;

        public TextAsset shData => m_SHData;

        public TextAsset chunkData => m_ChunkData;

        public TextAsset opacitySHData => m_OpacitySHData;
        public float sortFreeSigma => m_SortFreeSigma;
        public float sortFreeBackgroundWeight => m_SortFreeBackgroundWeight;
        public bool isSortFree => m_IsSortFree;
        public long expectedOpacitySHDataSize => (long)m_SplatCount * kOpacitySHDataStride;
        public long opacitySHDataSize =>
            m_OpacitySHData != null
                ? m_OpacitySHData.dataSize
                : (m_RuntimeOpacitySHBytes?.LongLength ?? 0);
        public bool hasValidOpacitySHData => opacitySHDataSize == expectedOpacitySHDataSize;

        public CameraInfo[] cameras => m_Cameras;
        #endregion

        #region Asset Management Methods
        public void Initialize(
            int splats,
            VectorFormat formatPos,
            VectorFormat formatScale,
            ColorFormat formatColor,
            SHFormat formatSh,
            Vector3 bMin,
            Vector3 bMax,
            CameraInfo[] cameraInfos
        )
        {
            m_SplatCount = splats;
            m_FormatVersion = kCurrentVersion;
            m_PosFormat = formatPos;
            m_ScaleFormat = formatScale;
            m_ColorFormat = formatColor;
            m_SHFormat = formatSh;
            m_Cameras = cameraInfos;
            m_BoundsMin = bMin;
            m_BoundsMax = bMax;
        }

        public void SetDataHash(Hash128 hash)
        {
            m_DataHash = hash;
        }

        public void SetAssetFiles(
            TextAsset dataChunk,
            TextAsset dataPos,
            TextAsset dataOther,
            TextAsset dataColor,
            TextAsset dataSh
        )
        {
            m_ChunkData = dataChunk;
            m_PosData = dataPos;
            m_OtherData = dataOther;
            m_ColorData = dataColor;
            m_SHData = dataSh;
        }

        public void SetSortFreeData(TextAsset opacitySHData, float sigma, float backgroundWeight)
        {
            m_OpacitySHData = opacitySHData;
            m_SortFreeSigma = sigma;
            m_SortFreeBackgroundWeight = backgroundWeight;
            m_IsSortFree = true;
            ValidateSortFreeData();
        }

        public void ValidateSortFreeData()
        {
            if (!m_IsSortFree)
                return;

            if (m_OpacitySHData == null && m_RuntimeOpacitySHBytes == null)
                throw new InvalidOperationException(
                    "Sort-Free Gaussian asset is missing opacity SH data."
                );

            long actualSize = opacitySHDataSize;
            long expectedSize = expectedOpacitySHDataSize;
            if (actualSize != expectedSize)
            {
                throw new InvalidOperationException(
                    $"Invalid Sort-Free opacity SH data size: expected {expectedSize} bytes "
                        + $"({m_SplatCount} splats × {kOpacitySHDataStride}), but got {actualSize} bytes."
                );
            }
        }

        public void SetRuntimeBytes(
            byte[] pos,
            byte[] other,
            byte[] color,
            byte[] sh,
            byte[] chunk,
            byte[] opacitySH = null,
            bool isSortFree = false,
            float sortFreeSigma = 1f,
            float sortFreeBackgroundWeight = 0f
        )
        {
            m_RuntimePosBytes = pos;
            m_RuntimeOtherBytes = other;
            m_RuntimeColorBytes = color;
            m_RuntimeSHBytes = sh;
            m_RuntimeChunkBytes = chunk;
            m_RuntimeOpacitySHBytes = opacitySH;
            m_IsSortFree = isSortFree;
            m_SortFreeSigma = sortFreeSigma;
            m_SortFreeBackgroundWeight = sortFreeBackgroundWeight;

            if (m_IsSortFree)
                ValidateSortFreeData();
        }

        public bool hasPosData => m_PosData != null || m_RuntimePosBytes != null;
        public bool hasOtherData => m_OtherData != null || m_RuntimeOtherBytes != null;
        public bool hasSHData => m_SHData != null || m_RuntimeSHBytes != null;
        public bool hasColorData => m_ColorData != null || m_RuntimeColorBytes != null;
        public bool hasChunkData =>
            (m_ChunkData != null && m_ChunkData.dataSize > 0)
            || (m_RuntimeChunkBytes != null && m_RuntimeChunkBytes.Length > 0);

        public long posDataSize =>
            m_PosData != null ? m_PosData.dataSize : (m_RuntimePosBytes?.Length ?? 0);
        public long otherDataSize =>
            m_OtherData != null ? m_OtherData.dataSize : (m_RuntimeOtherBytes?.Length ?? 0);
        public long shDataSize =>
            m_SHData != null ? m_SHData.dataSize : (m_RuntimeSHBytes?.Length ?? 0);
        public long colorDataSize =>
            m_ColorData != null ? m_ColorData.dataSize : (m_RuntimeColorBytes?.Length ?? 0);
        public long chunkDataSize =>
            m_ChunkData != null ? m_ChunkData.dataSize : (m_RuntimeChunkBytes?.Length ?? 0);

        public void SetBufferData(GraphicsBuffer buffer, DataKind kind)
        {
            TextAsset ta = kind switch
            {
                DataKind.Position => m_PosData,
                DataKind.Other => m_OtherData,
                DataKind.SH => m_SHData,
                DataKind.Chunk => m_ChunkData,
                DataKind.OpacitySH => m_OpacitySHData,
                _ => null,
            };
            byte[] rt = kind switch
            {
                DataKind.Position => m_RuntimePosBytes,
                DataKind.Other => m_RuntimeOtherBytes,
                DataKind.SH => m_RuntimeSHBytes,
                DataKind.Chunk => m_RuntimeChunkBytes,
                DataKind.OpacitySH => m_RuntimeOpacitySHBytes,
                _ => null,
            };
            if (ta != null)
            {
                if (kind == DataKind.Chunk)
                    buffer.SetData(ta.GetData<ChunkInfo>());
                else
                    buffer.SetData(ta.GetData<uint>());
            }
            else if (rt != null)
            {
                using var na = new Unity.Collections.NativeArray<byte>(
                    rt,
                    Unity.Collections.Allocator.Temp
                );
                if (kind == DataKind.Chunk)
                    buffer.SetData(na.Reinterpret<ChunkInfo>(1));
                else
                    buffer.SetData(na.Reinterpret<uint>(1));
            }
        }

        public void SetColorPixelData(Texture2D tex)
        {
            if (m_ColorData != null)
                tex.SetPixelData(m_ColorData.GetData<byte>(), 0);
            else if (m_RuntimeColorBytes != null)
                tex.SetPixelData(m_RuntimeColorBytes, 0);
        }

        public enum DataKind
        {
            Position,
            Other,
            SH,
            Chunk,
            OpacitySH,
        }

        public byte[] GetRawBytes(DataKind kind)
        {
            TextAsset ta = kind switch
            {
                DataKind.Position => m_PosData,
                DataKind.Other => m_OtherData,
                DataKind.SH => m_SHData,
                DataKind.Chunk => m_ChunkData,
                DataKind.OpacitySH => m_OpacitySHData,
                _ => null,
            };
            byte[] rt = kind switch
            {
                DataKind.Position => m_RuntimePosBytes,
                DataKind.Other => m_RuntimeOtherBytes,
                DataKind.SH => m_RuntimeSHBytes,
                DataKind.Chunk => m_RuntimeChunkBytes,
                DataKind.OpacitySH => m_RuntimeOpacitySHBytes,
                _ => null,
            };
            if (ta != null)
                return ta.bytes;
            if (rt != null)
                return rt;
            return System.Array.Empty<byte>();
        }

        public byte[] GetColorRawBytes()
        {
            if (m_ColorData != null)
                return m_ColorData.bytes;
            if (m_RuntimeColorBytes != null)
                return m_RuntimeColorBytes;
            return System.Array.Empty<byte>();
        }

        #endregion
    }
}
