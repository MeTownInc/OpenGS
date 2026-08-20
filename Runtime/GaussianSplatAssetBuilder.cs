// SPDX-License-Identifier: MIT

using System;
using GaussianSplatting.Runtime.Utils;
using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
using Unity.Jobs;
using Unity.Mathematics;
using UnityEngine;
using UnityEngine.Experimental.Rendering;

namespace GaussianSplatting.Runtime
{
    public static class GaussianSplatAssetBuilder
    {
        const int kMortonBatchSize = 4096;
        const int kLinearizeBatchSize = 4096;
        const int kChunkBatchSize = 8;
        const int kDataCreationBatchSize = 8192;
        const int kDataAlignment = 8;
        const float kMortonScaler = (1 << 21) - 1;
        const float kScaleTransformExponent = 1.0f / 8.0f;
        const float kMinBoundsOffset = 1.0e-5f;
        const float kSH_C0 = 0.2820948f;

        struct InputSplatData
        {
            public Vector3 pos,
                nor,
                dc0;
            public Vector3 sh1,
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
            public float opacity;
            public Vector3 scale;
            public Quaternion rot;
        }

        public static GaussianSplatAsset BuildFromSharpOutputs(
            float[] positions,
            float[] scales,
            float[] quaternions,
            float[] colorsRgb,
            float[] opacities,
            out string error,
            float posScaleX = 1f,
            float posScaleY = 0.75f,
            float posScaleZ = 3f,
            float decimation = 0.5f,
            int imageWidth = 0,
            int imageHeight = 0,
            GaussianSplatAsset.VectorFormat formatPos = GaussianSplatAsset.VectorFormat.Norm11,
            GaussianSplatAsset.VectorFormat formatScale = GaussianSplatAsset.VectorFormat.Norm11,
            GaussianSplatAsset.ColorFormat formatColor = GaussianSplatAsset.ColorFormat.Norm8x4,
            GaussianSplatAsset.SHFormat formatSH = GaussianSplatAsset.SHFormat.Norm6
        )
        {
            error = null;
            if (
                positions == null
                || scales == null
                || quaternions == null
                || colorsRgb == null
                || opacities == null
            )
            {
                error = "Null input array";
                return null;
            }

            int n = positions.Length / 3;
            if (
                n == 0
                || scales.Length != n * 3
                || quaternions.Length != n * 4
                || colorsRgb.Length != n * 3
                || opacities.Length < n
            )
            {
                error =
                    $"Length mismatch: pos={positions.Length}, scl={scales.Length}, quat={quaternions.Length}, col={colorsRgb.Length}, opa={opacities.Length}";
                return null;
            }

            if (imageWidth > 0 && imageHeight > 0)
            {
                float aspectRatio = (float)imageWidth / imageHeight;
                posScaleX = aspectRatio;
                posScaleY = 0.75f / aspectRatio;
            }

            int[] indices = null;
            if (decimation < 1f && decimation > 0f)
            {
                indices = DecimateByImportance(n, scales, opacities, decimation);
                n = indices.Length;
            }

            var inputSplats = new NativeArray<InputSplatData>(n, Allocator.TempJob);
            try
            {
                FillInputSplats(
                    inputSplats,
                    n,
                    positions,
                    scales,
                    quaternions,
                    colorsRgb,
                    opacities,
                    indices,
                    posScaleX,
                    posScaleY,
                    posScaleZ
                );
                return BuildAsset(
                    inputSplats,
                    n,
                    formatPos,
                    formatScale,
                    formatColor,
                    formatSH,
                    out error
                );
            }
            finally
            {
                inputSplats.Dispose();
            }
        }

        static GaussianSplatAsset BuildAsset(
            NativeArray<InputSplatData> inputSplats,
            int splatCount,
            GaussianSplatAsset.VectorFormat formatPos,
            GaussianSplatAsset.VectorFormat formatScale,
            GaussianSplatAsset.ColorFormat formatColor,
            GaussianSplatAsset.SHFormat formatSH,
            out string error
        )
        {
            error = null;
            try
            {
                float3 boundsMin,
                    boundsMax;
                CalcBounds(inputSplats, out boundsMin, out boundsMax);
                ReorderMorton(inputSplats, boundsMin, boundsMax);
                LinearizeData(inputSplats);

                bool useChunks =
                    formatPos != GaussianSplatAsset.VectorFormat.Float32
                    || formatScale != GaussianSplatAsset.VectorFormat.Float32
                    || formatColor != GaussianSplatAsset.ColorFormat.Float32x4
                    || formatSH != GaussianSplatAsset.SHFormat.Float32;

                byte[] chunkBytes = null;
                if (useChunks)
                    chunkBytes = CreateChunkData(inputSplats);

                byte[] posBytes = CreatePositionsData(inputSplats, formatPos);
                byte[] otherBytes = CreateOtherData(inputSplats, formatScale);
                byte[] colorBytes = CreateColorData(inputSplats, splatCount, formatColor);
                byte[] shBytes = CreateSHData(inputSplats, formatSH);

                var asset = ScriptableObject.CreateInstance<GaussianSplatAsset>();
                asset.Initialize(
                    splatCount,
                    formatPos,
                    formatScale,
                    formatColor,
                    formatSH,
                    boundsMin,
                    boundsMax,
                    null
                );
                asset.SetRuntimeBytes(posBytes, otherBytes, colorBytes, shBytes, chunkBytes);
                asset.SetDataHash(new Hash128((uint)splatCount, (uint)asset.formatVersion, 0, 0));
                return asset;
            }
            catch (Exception ex)
            {
                error = ex.Message;
                return null;
            }
        }

        #region Fill Input Splats (same conversion as: inference_onnx.py export_ply)
        static float LinearToSrgb(float linear)
        {
            if (linear <= 0.0031308f)
                return linear * 12.92f;
            return 1.055f * Mathf.Pow(linear, 1f / 2.4f) - 0.055f;
        }

        static Vector3 LinearToSrgbVec(float r, float g, float b)
        {
            return new Vector3(LinearToSrgb(r), LinearToSrgb(g), LinearToSrgb(b));
        }

        static float InverseSigmoid(float x)
        {
            x = Mathf.Clamp(x, 1e-7f, 1f - 1e-7f);
            return Mathf.Log(x / (1f - x));
        }

        static void FillInputSplats(
            NativeArray<InputSplatData> dst,
            int n,
            float[] pos,
            float[] singularValues,
            float[] quat,
            float[] colLinear,
            float[] opa,
            int[] indices,
            float sx,
            float sy,
            float sz
        )
        {
            for (int ii = 0; ii < n; ii++)
            {
                int i = indices != null ? indices[ii] : ii;
                int p = i * 3,
                    q = i * 4,
                    c = i * 3;
                Vector3 position = new Vector3(pos[p] * sx, -pos[p + 1] * sy, pos[p + 2] * sz);
                Vector3 nor = Vector3.zero;
                float cr = Mathf.Clamp01(colLinear[c]);
                float cg = Mathf.Clamp01(colLinear[c + 1]);
                float cb = Mathf.Clamp01(colLinear[c + 2]);
                Vector3 srgb = LinearToSrgbVec(cr, cg, cb);
                Vector3 dc0 = new Vector3(
                    (srgb.x - 0.5f) / kSH_C0,
                    (srgb.y - 0.5f) / kSH_C0,
                    (srgb.z - 0.5f) / kSH_C0
                );
                float op = opa[i];
                float opacityLogit = InverseSigmoid(op);
                float s0 = Mathf.Max(singularValues[p], 1e-10f);
                float s1 = Mathf.Max(singularValues[p + 1], 1e-10f);
                float s2 = Mathf.Max(singularValues[p + 2], 1e-10f);
                Vector3 scaleLog = new Vector3(Mathf.Log(s0), Mathf.Log(s1), Mathf.Log(s2));
                Quaternion rot = new Quaternion(quat[q + 1], quat[q + 2], quat[q + 3], quat[q]);
                dst[ii] = new InputSplatData
                {
                    pos = position,
                    nor = nor,
                    dc0 = dc0,
                    opacity = opacityLogit,
                    scale = scaleLog,
                    rot = rot,
                };
            }
        }

        static int[] DecimateByImportance(
            int n,
            float[] singularValues,
            float[] opacities,
            float decimation
        )
        {
            float[] imp = new float[n];
            for (int i = 0; i < n; i++)
            {
                float sx = Mathf.Max(singularValues[i * 3], 1e-10f);
                float sy = Mathf.Max(singularValues[i * 3 + 1], 1e-10f);
                float sz = Mathf.Max(singularValues[i * 3 + 2], 1e-10f);
                float scaleProduct = sx * sy * sz;
                float op = opacities[i];
                imp[i] = -scaleProduct;
            }
            int[] order = new int[n];
            for (int i = 0; i < n; i++)
                order[i] = i;
            Array.Sort(order, (a, b) => imp[b].CompareTo(imp[a]));
            int keep = Mathf.Max(1, (int)(n * decimation));
            int[] result = new int[keep];
            Array.Copy(order, result, keep);
            Array.Sort(result);
            return result;
        }
        #endregion

        #region Bounds & Morton
        static unsafe void CalcBounds(
            NativeArray<InputSplatData> data,
            out float3 bMin,
            out float3 bMax
        )
        {
            bMin = float.PositiveInfinity;
            bMax = float.NegativeInfinity;
            for (int i = 0; i < data.Length; i++)
            {
                float3 p = data[i].pos;
                bMin = math.min(bMin, p);
                bMax = math.max(bMax, p);
            }
        }

        struct ReorderMortonJob : IJobParallelFor
        {
            public float3 m_BoundsMin;
            public float3 m_InvBoundsSize;

            [ReadOnly]
            public NativeArray<InputSplatData> m_SplatData;
            public NativeArray<(ulong, int)> m_Order;

            public void Execute(int index)
            {
                float3 p =
                    ((float3)m_SplatData[index].pos - m_BoundsMin)
                    * m_InvBoundsSize
                    * kMortonScaler;
                m_Order[index] = (GaussianUtils.MortonEncode3((uint3)p), index);
            }
        }

        struct OrderComparer : System.Collections.Generic.IComparer<(ulong, int)>
        {
            public int Compare((ulong, int) a, (ulong, int) b) =>
                a.Item1 < b.Item1 ? -1
                : a.Item1 > b.Item1 ? 1
                : a.Item2 - b.Item2;
        }

        static void ReorderMorton(NativeArray<InputSplatData> data, float3 bMin, float3 bMax)
        {
            float3 size = bMax - bMin;
            size = math.max(size, 1e-10f);
            var job = new ReorderMortonJob
            {
                m_SplatData = data,
                m_BoundsMin = bMin,
                m_InvBoundsSize = 1f / size,
                m_Order = new NativeArray<(ulong, int)>(data.Length, Allocator.TempJob),
            };
            job.Schedule(data.Length, kMortonBatchSize).Complete();
            var orderArr = job.m_Order.ToArray();
            Array.Sort(orderArr, new OrderComparer());
            var copy = new NativeArray<InputSplatData>(data, Allocator.TempJob);
            for (int i = 0; i < data.Length; i++)
                data[i] = copy[orderArr[i].Item2];
            copy.Dispose();
            job.m_Order.Dispose();
        }
        #endregion

        #region Linearize
        struct LinearizeDataJob : IJobParallelFor
        {
            public NativeArray<InputSplatData> splatData;

            public void Execute(int index)
            {
                var s = splatData[index];
                var q = s.rot;
                var qq = GaussianUtils.NormalizeSwizzleRotation(new float4(q.x, q.y, q.z, q.w));
                qq = GaussianUtils.PackSmallest3Rotation(qq);
                s.rot = new Quaternion(qq.x, qq.y, qq.z, qq.w);
                s.scale = GaussianUtils.LinearScale(s.scale);
                s.dc0 = math.saturate(GaussianUtils.SH0ToColor(s.dc0));
                s.opacity = math.saturate(GaussianUtils.Sigmoid(s.opacity));
                splatData[index] = s;
            }
        }

        static void LinearizeData(NativeArray<InputSplatData> data)
        {
            new LinearizeDataJob { splatData = data }
                .Schedule(data.Length, kLinearizeBatchSize)
                .Complete();
        }
        #endregion

        #region Chunk Data
        struct CalcChunkDataJob : IJobParallelFor
        {
            [NativeDisableParallelForRestriction]
            public NativeArray<InputSplatData> splatData;
            public NativeArray<GaussianSplatAsset.ChunkInfo> chunks;

            public void Execute(int chunkIdx)
            {
                float3 cMinPos = float.PositiveInfinity,
                    cMaxPos = float.NegativeInfinity;
                float3 cMinScl = float.PositiveInfinity,
                    cMaxScl = float.NegativeInfinity;
                float4 cMinCol = float.PositiveInfinity,
                    cMaxCol = float.NegativeInfinity;
                float3 cMinSH = float.PositiveInfinity,
                    cMaxSH = float.NegativeInfinity;

                int begin = math.min(chunkIdx * GaussianSplatAsset.kChunkSize, splatData.Length);
                int end = math.min(begin + GaussianSplatAsset.kChunkSize, splatData.Length);

                for (int i = begin; i < end; i++)
                {
                    var s = splatData[i];
                    s.scale = math.pow(s.scale, kScaleTransformExponent);
                    s.opacity = GaussianUtils.SquareCentered01(s.opacity);
                    splatData[i] = s;

                    cMinPos = math.min(cMinPos, (float3)s.pos);
                    cMaxPos = math.max(cMaxPos, (float3)s.pos);
                    cMinScl = math.min(cMinScl, (float3)s.scale);
                    cMaxScl = math.max(cMaxScl, (float3)s.scale);
                    float4 colOpa = new float4(s.dc0, s.opacity);
                    cMinCol = math.min(cMinCol, colOpa);
                    cMaxCol = math.max(cMaxCol, colOpa);
                    float3[] shs =
                    {
                        s.sh1,
                        s.sh2,
                        s.sh3,
                        s.sh4,
                        s.sh5,
                        s.sh6,
                        s.sh7,
                        s.sh8,
                        s.sh9,
                        s.shA,
                        s.shB,
                        s.shC,
                        s.shD,
                        s.shE,
                        s.shF,
                    };
                    for (int j = 0; j < shs.Length; j++)
                    {
                        cMinSH = math.min(cMinSH, shs[j]);
                        cMaxSH = math.max(cMaxSH, shs[j]);
                    }
                }

                cMaxPos = math.max(cMaxPos, cMinPos + kMinBoundsOffset);
                cMaxScl = math.max(cMaxScl, cMinScl + kMinBoundsOffset);
                cMaxCol = math.max(cMaxCol, cMinCol + kMinBoundsOffset);
                cMaxSH = math.max(cMaxSH, cMinSH + kMinBoundsOffset);

                GaussianSplatAsset.ChunkInfo info = default;
                info.posX = new float2(cMinPos.x, cMaxPos.x);
                info.posY = new float2(cMinPos.y, cMaxPos.y);
                info.posZ = new float2(cMinPos.z, cMaxPos.z);
                info.sclX = math.f32tof16(cMinScl.x) | (math.f32tof16(cMaxScl.x) << 16);
                info.sclY = math.f32tof16(cMinScl.y) | (math.f32tof16(cMaxScl.y) << 16);
                info.sclZ = math.f32tof16(cMinScl.z) | (math.f32tof16(cMaxScl.z) << 16);
                info.colR = math.f32tof16(cMinCol.x) | (math.f32tof16(cMaxCol.x) << 16);
                info.colG = math.f32tof16(cMinCol.y) | (math.f32tof16(cMaxCol.y) << 16);
                info.colB = math.f32tof16(cMinCol.z) | (math.f32tof16(cMaxCol.z) << 16);
                info.colA = math.f32tof16(cMinCol.w) | (math.f32tof16(cMaxCol.w) << 16);
                info.shR = math.f32tof16(cMinSH.x) | (math.f32tof16(cMaxSH.x) << 16);
                info.shG = math.f32tof16(cMinSH.y) | (math.f32tof16(cMaxSH.y) << 16);
                info.shB = math.f32tof16(cMinSH.z) | (math.f32tof16(cMaxSH.z) << 16);
                chunks[chunkIdx] = info;

                for (int i = begin; i < end; i++)
                {
                    var s = splatData[i];
                    s.pos = ((float3)s.pos - cMinPos) / (cMaxPos - cMinPos);
                    s.scale = ((float3)s.scale - cMinScl) / (cMaxScl - cMinScl);
                    s.dc0 = ((float3)s.dc0 - cMinCol.xyz) / (cMaxCol.xyz - cMinCol.xyz);
                    s.opacity = (s.opacity - cMinCol.w) / (cMaxCol.w - cMinCol.w);
                    s.sh1 = ((float3)s.sh1 - cMinSH) / (cMaxSH - cMinSH);
                    s.sh2 = ((float3)s.sh2 - cMinSH) / (cMaxSH - cMinSH);
                    s.sh3 = ((float3)s.sh3 - cMinSH) / (cMaxSH - cMinSH);
                    s.sh4 = ((float3)s.sh4 - cMinSH) / (cMaxSH - cMinSH);
                    s.sh5 = ((float3)s.sh5 - cMinSH) / (cMaxSH - cMinSH);
                    s.sh6 = ((float3)s.sh6 - cMinSH) / (cMaxSH - cMinSH);
                    s.sh7 = ((float3)s.sh7 - cMinSH) / (cMaxSH - cMinSH);
                    s.sh8 = ((float3)s.sh8 - cMinSH) / (cMaxSH - cMinSH);
                    s.sh9 = ((float3)s.sh9 - cMinSH) / (cMaxSH - cMinSH);
                    s.shA = ((float3)s.shA - cMinSH) / (cMaxSH - cMinSH);
                    s.shB = ((float3)s.shB - cMinSH) / (cMaxSH - cMinSH);
                    s.shC = ((float3)s.shC - cMinSH) / (cMaxSH - cMinSH);
                    s.shD = ((float3)s.shD - cMinSH) / (cMaxSH - cMinSH);
                    s.shE = ((float3)s.shE - cMinSH) / (cMaxSH - cMinSH);
                    s.shF = ((float3)s.shF - cMinSH) / (cMaxSH - cMinSH);
                    splatData[i] = s;
                }
            }
        }

        static byte[] CreateChunkData(NativeArray<InputSplatData> data)
        {
            int count =
                (data.Length + GaussianSplatAsset.kChunkSize - 1) / GaussianSplatAsset.kChunkSize;
            var chunks = new NativeArray<GaussianSplatAsset.ChunkInfo>(count, Allocator.TempJob);
            new CalcChunkDataJob { splatData = data, chunks = chunks }
                .Schedule(count, kChunkBatchSize)
                .Complete();
            var bytes = chunks
                .Reinterpret<byte>(UnsafeUtility.SizeOf<GaussianSplatAsset.ChunkInfo>())
                .ToArray();
            chunks.Dispose();
            return bytes;
        }
        #endregion

        #region Encoding Helpers
        static int NextMultipleOf(int size, int mult) => (size + mult - 1) / mult * mult;

        static ulong EncodeFloat3ToNorm16(float3 v) =>
            (ulong)(v.x * 65535.5f)
            | ((ulong)(v.y * 65535.5f) << 16)
            | ((ulong)(v.z * 65535.5f) << 32);

        static uint EncodeFloat3ToNorm11(float3 v) =>
            (uint)(v.x * 2047.5f) | ((uint)(v.y * 1023.5f) << 11) | ((uint)(v.z * 2047.5f) << 21);

        static ushort EncodeFloat3ToNorm655(float3 v) =>
            (ushort)(
                (uint)(v.x * 63.5f) | ((uint)(v.y * 31.5f) << 6) | ((uint)(v.z * 31.5f) << 11)
            );

        static ushort EncodeFloat3ToNorm565(float3 v) =>
            (ushort)(
                (uint)(v.x * 31.5f) | ((uint)(v.y * 63.5f) << 5) | ((uint)(v.z * 31.5f) << 11)
            );

        static uint EncodeQuatToNorm10(float4 v) =>
            (uint)(v.x * 1023.5f)
            | ((uint)(v.y * 1023.5f) << 10)
            | ((uint)(v.z * 1023.5f) << 20)
            | ((uint)(v.w * 3.5f) << 30);

        static unsafe void EmitEncodedVector(
            float3 v,
            byte* ptr,
            GaussianSplatAsset.VectorFormat fmt
        )
        {
            switch (fmt)
            {
                case GaussianSplatAsset.VectorFormat.Float32:
                    *(float*)ptr = v.x;
                    *(float*)(ptr + 4) = v.y;
                    *(float*)(ptr + 8) = v.z;
                    break;
                case GaussianSplatAsset.VectorFormat.Norm16:
                    ulong e16 = EncodeFloat3ToNorm16(math.saturate(v));
                    *(uint*)ptr = (uint)e16;
                    *(ushort*)(ptr + 4) = (ushort)(e16 >> 32);
                    break;
                case GaussianSplatAsset.VectorFormat.Norm11:
                    *(uint*)ptr = EncodeFloat3ToNorm11(math.saturate(v));
                    break;
                case GaussianSplatAsset.VectorFormat.Norm6:
                    *(ushort*)ptr = EncodeFloat3ToNorm655(math.saturate(v));
                    break;
            }
        }
        #endregion

        #region Create Data Bytes
        struct CreatePosJob : IJobParallelFor
        {
            [ReadOnly]
            public NativeArray<InputSplatData> m_Input;
            public GaussianSplatAsset.VectorFormat m_Fmt;
            public int m_FmtSize;

            [NativeDisableParallelForRestriction]
            public NativeArray<byte> m_Output;

            public unsafe void Execute(int i)
            {
                EmitEncodedVector(
                    m_Input[i].pos,
                    (byte*)m_Output.GetUnsafePtr() + i * m_FmtSize,
                    m_Fmt
                );
            }
        }

        static byte[] CreatePositionsData(
            NativeArray<InputSplatData> input,
            GaussianSplatAsset.VectorFormat fmt
        )
        {
            int fmtSize = GaussianSplatAsset.GetVectorSize(fmt);
            int len = NextMultipleOf(input.Length * fmtSize, kDataAlignment);
            var data = new NativeArray<byte>(len, Allocator.TempJob);
            new CreatePosJob
            {
                m_Input = input,
                m_Fmt = fmt,
                m_FmtSize = fmtSize,
                m_Output = data,
            }
                .Schedule(input.Length, kDataCreationBatchSize)
                .Complete();
            var bytes = data.ToArray();
            data.Dispose();
            return bytes;
        }

        struct CreateOtherJob : IJobParallelFor
        {
            [ReadOnly]
            public NativeArray<InputSplatData> m_Input;
            public GaussianSplatAsset.VectorFormat m_ScaleFmt;
            public int m_FmtSize;

            [NativeDisableParallelForRestriction]
            public NativeArray<byte> m_Output;

            public unsafe void Execute(int i)
            {
                byte* ptr = (byte*)m_Output.GetUnsafePtr() + i * m_FmtSize;
                var rotQ = m_Input[i].rot;
                *(uint*)ptr = EncodeQuatToNorm10(new float4(rotQ.x, rotQ.y, rotQ.z, rotQ.w));
                EmitEncodedVector(m_Input[i].scale, ptr + 4, m_ScaleFmt);
            }
        }

        static byte[] CreateOtherData(
            NativeArray<InputSplatData> input,
            GaussianSplatAsset.VectorFormat scaleFmt
        )
        {
            int fmtSize = GaussianSplatAsset.GetOtherSizeNoSHIndex(scaleFmt);
            int len = NextMultipleOf(input.Length * fmtSize, kDataAlignment);
            var data = new NativeArray<byte>(len, Allocator.TempJob);
            new CreateOtherJob
            {
                m_Input = input,
                m_ScaleFmt = scaleFmt,
                m_FmtSize = fmtSize,
                m_Output = data,
            }
                .Schedule(input.Length, kDataCreationBatchSize)
                .Complete();
            var bytes = data.ToArray();
            data.Dispose();
            return bytes;
        }

        static int SplatIndexToTextureIndex(uint idx)
        {
            uint2 xy = GaussianUtils.DecodeMorton2D_16x16(idx);
            uint width = GaussianSplatAsset.kTextureWidth / 16;
            idx >>= 8;
            uint x = (idx % width) * 16 + xy.x;
            uint y = (idx / width) * 16 + xy.y;
            return (int)(y * GaussianSplatAsset.kTextureWidth + x);
        }

        struct CreateColorJobGather : IJobParallelFor
        {
            [ReadOnly]
            public NativeArray<InputSplatData> m_Input;

            [NativeDisableParallelForRestriction]
            public NativeArray<float4> m_Output;

            public void Execute(int index)
            {
                var s = m_Input[index];
                m_Output[SplatIndexToTextureIndex((uint)index)] = new float4(
                    s.dc0.x,
                    s.dc0.y,
                    s.dc0.z,
                    s.opacity
                );
            }
        }

        static byte[] CreateColorData(
            NativeArray<InputSplatData> input,
            int splatCount,
            GaussianSplatAsset.ColorFormat fmt
        )
        {
            var (w, h) = GaussianSplatAsset.CalcTextureSize(splatCount);
            var raw = new NativeArray<float4>(w * h, Allocator.TempJob);
            new CreateColorJobGather { m_Input = input, m_Output = raw }
                .Schedule(input.Length, kDataCreationBatchSize)
                .Complete();

            var gfx = GaussianSplatAsset.ColorFormatToGraphics(fmt);
            int dstSize = (int)GraphicsFormatUtility.ComputeMipmapSize(w, h, gfx);
            byte[] result;

            if (fmt == GaussianSplatAsset.ColorFormat.Float32x4)
            {
                result = raw.Reinterpret<byte>(UnsafeUtility.SizeOf<float4>()).ToArray();
            }
            else if (fmt == GaussianSplatAsset.ColorFormat.Float16x4)
            {
                var dst = new NativeArray<byte>(dstSize, Allocator.TempJob);
                new ConvertColorJob
                {
                    width = w,
                    inputData = raw,
                    outputData = dst,
                    format = fmt,
                    bpp = 8,
                }
                    .Schedule(h, 1)
                    .Complete();
                result = dst.ToArray();
                dst.Dispose();
            }
            else // Norm8x4
            {
                var dst = new NativeArray<byte>(dstSize, Allocator.TempJob);
                new ConvertColorJob
                {
                    width = w,
                    inputData = raw,
                    outputData = dst,
                    format = fmt,
                    bpp = 4,
                }
                    .Schedule(h, 1)
                    .Complete();
                result = dst.ToArray();
                dst.Dispose();
            }

            raw.Dispose();
            return result;
        }

        struct ConvertColorJob : IJobParallelFor
        {
            public int width;

            [ReadOnly]
            public NativeArray<float4> inputData;

            [NativeDisableParallelForRestriction]
            public NativeArray<byte> outputData;
            public GaussianSplatAsset.ColorFormat format;
            public int bpp;

            public unsafe void Execute(int y)
            {
                int src = y * width;
                byte* dst = (byte*)outputData.GetUnsafePtr() + y * width * bpp;
                for (int x = 0; x < width; x++)
                {
                    float4 pix = inputData[src];
                    switch (format)
                    {
                        case GaussianSplatAsset.ColorFormat.Float32x4:
                            *(float4*)dst = pix;
                            break;
                        case GaussianSplatAsset.ColorFormat.Float16x4:
                            *(half4*)dst = new half4(pix);
                            break;
                        case GaussianSplatAsset.ColorFormat.Norm8x4:
                            pix = math.saturate(pix);
                            *(uint*)dst =
                                (uint)(pix.x * 255.5f)
                                | ((uint)(pix.y * 255.5f) << 8)
                                | ((uint)(pix.z * 255.5f) << 16)
                                | ((uint)(pix.w * 255.5f) << 24);
                            break;
                    }
                    src++;
                    dst += bpp;
                }
            }
        }

        struct CreateSHJob : IJobParallelFor
        {
            [ReadOnly]
            public NativeArray<InputSplatData> m_Input;
            public GaussianSplatAsset.SHFormat m_Fmt;
            public NativeArray<byte> m_Output;

            public unsafe void Execute(int index)
            {
                var s = m_Input[index];
                switch (m_Fmt)
                {
                    case GaussianSplatAsset.SHFormat.Float16:
                    {
                        GaussianSplatAsset.SHTableItemFloat16 r;
                        r.sh1 = new half3(s.sh1);
                        r.sh2 = new half3(s.sh2);
                        r.sh3 = new half3(s.sh3);
                        r.sh4 = new half3(s.sh4);
                        r.sh5 = new half3(s.sh5);
                        r.sh6 = new half3(s.sh6);
                        r.sh7 = new half3(s.sh7);
                        r.sh8 = new half3(s.sh8);
                        r.sh9 = new half3(s.sh9);
                        r.shA = new half3(s.shA);
                        r.shB = new half3(s.shB);
                        r.shC = new half3(s.shC);
                        r.shD = new half3(s.shD);
                        r.shE = new half3(s.shE);
                        r.shF = new half3(s.shF);
                        r.shPadding = default;
                        ((GaussianSplatAsset.SHTableItemFloat16*)m_Output.GetUnsafePtr())[index] =
                            r;
                        break;
                    }
                    case GaussianSplatAsset.SHFormat.Norm11:
                    {
                        GaussianSplatAsset.SHTableItemNorm11 r;
                        r.sh1 = EncodeFloat3ToNorm11(s.sh1);
                        r.sh2 = EncodeFloat3ToNorm11(s.sh2);
                        r.sh3 = EncodeFloat3ToNorm11(s.sh3);
                        r.sh4 = EncodeFloat3ToNorm11(s.sh4);
                        r.sh5 = EncodeFloat3ToNorm11(s.sh5);
                        r.sh6 = EncodeFloat3ToNorm11(s.sh6);
                        r.sh7 = EncodeFloat3ToNorm11(s.sh7);
                        r.sh8 = EncodeFloat3ToNorm11(s.sh8);
                        r.sh9 = EncodeFloat3ToNorm11(s.sh9);
                        r.shA = EncodeFloat3ToNorm11(s.shA);
                        r.shB = EncodeFloat3ToNorm11(s.shB);
                        r.shC = EncodeFloat3ToNorm11(s.shC);
                        r.shD = EncodeFloat3ToNorm11(s.shD);
                        r.shE = EncodeFloat3ToNorm11(s.shE);
                        r.shF = EncodeFloat3ToNorm11(s.shF);
                        ((GaussianSplatAsset.SHTableItemNorm11*)m_Output.GetUnsafePtr())[index] = r;
                        break;
                    }
                    case GaussianSplatAsset.SHFormat.Norm6:
                    {
                        GaussianSplatAsset.SHTableItemNorm6 r;
                        r.sh1 = EncodeFloat3ToNorm565(s.sh1);
                        r.sh2 = EncodeFloat3ToNorm565(s.sh2);
                        r.sh3 = EncodeFloat3ToNorm565(s.sh3);
                        r.sh4 = EncodeFloat3ToNorm565(s.sh4);
                        r.sh5 = EncodeFloat3ToNorm565(s.sh5);
                        r.sh6 = EncodeFloat3ToNorm565(s.sh6);
                        r.sh7 = EncodeFloat3ToNorm565(s.sh7);
                        r.sh8 = EncodeFloat3ToNorm565(s.sh8);
                        r.sh9 = EncodeFloat3ToNorm565(s.sh9);
                        r.shA = EncodeFloat3ToNorm565(s.shA);
                        r.shB = EncodeFloat3ToNorm565(s.shB);
                        r.shC = EncodeFloat3ToNorm565(s.shC);
                        r.shD = EncodeFloat3ToNorm565(s.shD);
                        r.shE = EncodeFloat3ToNorm565(s.shE);
                        r.shF = EncodeFloat3ToNorm565(s.shF);
                        r.shPadding = default;
                        ((GaussianSplatAsset.SHTableItemNorm6*)m_Output.GetUnsafePtr())[index] = r;
                        break;
                    }
                    case GaussianSplatAsset.SHFormat.Float32:
                    {
                        GaussianSplatAsset.SHTableItemFloat32 r;
                        r.sh1 = s.sh1;
                        r.sh2 = s.sh2;
                        r.sh3 = s.sh3;
                        r.sh4 = s.sh4;
                        r.sh5 = s.sh5;
                        r.sh6 = s.sh6;
                        r.sh7 = s.sh7;
                        r.sh8 = s.sh8;
                        r.sh9 = s.sh9;
                        r.shA = s.shA;
                        r.shB = s.shB;
                        r.shC = s.shC;
                        r.shD = s.shD;
                        r.shE = s.shE;
                        r.shF = s.shF;
                        r.shPadding = default;
                        ((GaussianSplatAsset.SHTableItemFloat32*)m_Output.GetUnsafePtr())[index] =
                            r;
                        break;
                    }
                }
            }
        }

        static byte[] CreateSHData(
            NativeArray<InputSplatData> input,
            GaussianSplatAsset.SHFormat fmt
        )
        {
            int dataLen = (int)GaussianSplatAsset.CalcSHDataSize(input.Length, fmt);
            var data = new NativeArray<byte>(dataLen, Allocator.TempJob);
            new CreateSHJob
            {
                m_Input = input,
                m_Fmt = fmt,
                m_Output = data,
            }
                .Schedule(input.Length, kDataCreationBatchSize)
                .Complete();
            var bytes = data.ToArray();
            data.Dispose();
            return bytes;
        }
        #endregion
    }
}
