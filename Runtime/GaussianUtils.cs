// SPDX-License-Identifier: MIT

using Unity.Mathematics;

namespace GaussianSplatting.Runtime
{
    public static class GaussianUtils
    {
        #region Constants
        private const float kSH_C0 = 0.2820948f;

        private const ulong kMorton21BitMask = 0x1fffff;

        private const ulong kMortonMask1 = 0x1f00000000ffffUL;
        private const ulong kMortonMask2 = 0x1f0000ff0000ffUL;
        private const ulong kMortonMask3 = 0x100f00f00f00f00fUL;
        private const ulong kMortonMask4 = 0x10c30c30c30c30c3UL;
        private const ulong kMortonMask5 = 0x1249249249249249UL;

        private const uint kMorton2DMask1 = 0xFF;
        private const uint kMorton2DMask2 = 0xFE;
        private const uint kMorton2DMask3 = 0x5555;
        private const uint kMorton2DMask4 = 0x3333;
        private const uint kMorton2DMask5 = 0x0f0f;
        private const uint kMorton2DMask6 = 0xF;
        #endregion

        #region Mathematical Functions
        public static float Sigmoid(float v)
        {
            return math.rcp(1.0f + math.exp(-v));
        }

        public static float3 SH0ToColor(float3 dc0)
        {
            return dc0 * kSH_C0 + 0.5f;
        }

        public static float3 LinearScale(float3 logScale)
        {
            return math.abs(math.exp(logScale));
        }
        #endregion

        #region Centered Square Functions
        public static float SquareCentered01(float x)
        {
            x -= 0.5f;
            x *= x * math.sign(x);
            return x * 2.0f + 0.5f;
        }

        public static float InvSquareCentered01(float x)
        {
            x -= 0.5f;
            x *= 0.5f;
            x = math.sqrt(math.abs(x)) * math.sign(x);
            return x + 0.5f;
        }
        #endregion

        #region Quaternion Functions
        public static float4 NormalizeSwizzleRotation(float4 wxyz)
        {
            return math.normalize(wxyz).yzwx;
        }

        public static float4 PackSmallest3Rotation(float4 q)
        {
            var (index, swizzledQ) = FindLargestComponentAndSwizzle(q);
            var normalizedComponents = NormalizeQuaternionComponents(swizzledQ);

            return new float4(normalizedComponents, index / 3.0f);
        }

        private static (int index, float4 swizzledQ) FindLargestComponentAndSwizzle(float4 q)
        {
            var absQ = math.abs(q);
            var index = FindLargestComponentIndex(absQ);
            var swizzledQ = SwizzleQuaternion(q, index);

            return (index, swizzledQ);
        }

        private static int FindLargestComponentIndex(float4 absQ)
        {
            int index = 0;
            float maxV = absQ.x;

            if (absQ.y > maxV)
            {
                index = 1;
                maxV = absQ.y;
            }
            if (absQ.z > maxV)
            {
                index = 2;
                maxV = absQ.z;
            }
            if (absQ.w > maxV)
            {
                index = 3;
                maxV = absQ.w;
            }

            return index;
        }

        private static float4 SwizzleQuaternion(float4 q, int index)
        {
            return index switch
            {
                0 => q.yzwx,
                1 => q.xzwy,
                2 => q.xywz,
                _ => q,
            };
        }

        private static float3 NormalizeQuaternionComponents(float4 q)
        {
            var three = q.xyz * (q.w >= 0 ? 1 : -1);
            three = (three * math.SQRT2) * 0.5f + 0.5f;
            return three;
        }
        #endregion

        #region Morton Code Functions
        public static ulong MortonEncode3(uint3 v)
        {
            return (MortonPart1By2(v.z) << 2) | (MortonPart1By2(v.y) << 1) | MortonPart1By2(v.x);
        }

        public static uint2 DecodeMorton2D_16x16(uint t)
        {
            t = ApplyMorton2DTransforms(t);
            return ExtractMorton2DCoordinates(t);
        }

        private static ulong MortonPart1By2(ulong x)
        {
            x &= kMorton21BitMask;
            x = ApplyMortonMasks(x);
            return x;
        }

        private static ulong ApplyMortonMasks(ulong x)
        {
            x = (x ^ (x << 32)) & kMortonMask1;
            x = (x ^ (x << 16)) & kMortonMask2;
            x = (x ^ (x << 8)) & kMortonMask3;
            x = (x ^ (x << 4)) & kMortonMask4;
            x = (x ^ (x << 2)) & kMortonMask5;
            return x;
        }

        private static uint ApplyMorton2DTransforms(uint t)
        {
            t = (t & kMorton2DMask1) | ((t & kMorton2DMask2) << 7); // -EAFBGCHEAFBGCHD
            t &= kMorton2DMask3; // -E-F-G-H-A-B-C-D
            t = (t ^ (t >> 1)) & kMorton2DMask4; // --EF--GH--AB--CD
            t = (t ^ (t >> 2)) & kMorton2DMask5; // ----EFGH----ABCD
            return t;
        }

        private static uint2 ExtractMorton2DCoordinates(uint t)
        {
            return new uint2(t & kMorton2DMask6, t >> 8); // --------EFGHABCD
        }
        #endregion
    }
}
