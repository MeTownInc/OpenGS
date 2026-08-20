Shader "Hidden/DepthGradientURP"
{
    SubShader
    {
        Tags
        {
            // "RenderPipeline" = "UniversalPipeline"
            "LightMode" = "SRPDefaultUnlit"
        }

        Pass
        {
            Name "FilterDepth"
            ZTest Always
            ZWrite Off
            Cull Off

            HLSLPROGRAM
            #pragma vertex Vert
            #pragma fragment frag

            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
            #include "Packages/com.unity.render-pipelines.core/Runtime/Utilities/Blit.hlsl"

            float4 GaussianFilter(float2 uv, float sigma, int kernelRadius)
            {
                float2 delta = _BlitTexture_TexelSize.xy;
                float4 colorSum = 0;
                float weightSum = 0;

                for (int y = -kernelRadius; y <= kernelRadius; y++)
                {
                    for (int x = -kernelRadius; x <= kernelRadius; x++)
                    {
                        float2 offset = float2(x, y) * delta;
                        float4 sample = SAMPLE_TEXTURE2D(_BlitTexture, sampler_LinearClamp, uv + offset);
                        float dist = x * x + y * y;
                        float weight = exp(-dist / (2.0 * sigma * sigma));

                        colorSum += sample * weight;
                        weightSum += weight;
                    }
                }

                return colorSum / weightSum;
            }

            float4 BiraterialFilter(float2 uv, float sigmaSpatial, float sigmaRange, int kernelRadius)
            {
                float4 center = SAMPLE_TEXTURE2D(_BlitTexture, sampler_LinearClamp, uv);
                float2 delta = _BlitTexture_TexelSize.xy;
                float4 colorSum = 0;
                float weightSum = 0;

                for (int y = -kernelRadius; y <= kernelRadius; y++)
                {
                    for (int x = -kernelRadius; x <= kernelRadius; x++)
                    {
                        float2 offset = float2(x, y) * delta;
                        float4 sample = SAMPLE_TEXTURE2D(_BlitTexture, sampler_LinearClamp, uv + offset);

                        float spatialDist = x * x + y * y;
                        float spatialWeight = exp(-spatialDist / (2.0 * sigmaSpatial * sigmaSpatial));

                        float4 diff = (sample - center) * 0.001;
                        float rangeDist = dot(diff, diff);
                        float rangeWeight = exp(-rangeDist / (2.0 * sigmaRange * sigmaRange));

                        float weight = spatialWeight * rangeWeight;
                        colorSum += sample * weight;
                        weightSum += weight;
                    }
                }

                return colorSum / weightSum;
            }

            float4 frag(Varyings i) : SV_Target
            {
                float2 uv = i.texcoord;
                float4 center = SAMPLE_TEXTURE2D(_BlitTexture, sampler_LinearClamp, uv);

                if (center.a < 0.5)
                {
                    discard;
                }

                // return GaussianFilter(uv, 1, 3);
                return BiraterialFilter(uv, 3.0, 1, 3);
                return SAMPLE_TEXTURE2D(_BlitTexture, sampler_LinearClamp, uv);
            }
            ENDHLSL

        }

        Pass
        {
            Name "DepthGradient"
            ZTest Always
            ZWrite Off
            Cull Off

            HLSLPROGRAM
            #pragma vertex Vert
            #pragma fragment frag

            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
            #include "Packages/com.unity.render-pipelines.core/Runtime/Utilities/Blit.hlsl"

            float GetDepth(float2 uv)
            {
                float4 t = SAMPLE_TEXTURE2D(_BlitTexture, sampler_LinearClamp, uv);

                if (t.a == 0)
                {
                    return 0;
                }

                return t.r / t.a;
            }

            float4 frag(Varyings i) : SV_Target
            {
                float2 uv = i.texcoord;
                float2 d = _BlitTexture_TexelSize.xy;

                float z = GetDepth(uv);

                float leftZ = GetDepth(uv + float2(d.x, 0));
                float rightZ = GetDepth(uv - float2(d.x, 0));
                float upZ = GetDepth(uv + float2(0, d.y));
                float downZ = GetDepth(uv - float2(0, d.y));


                float3 va = float3(2, 0, rightZ - leftZ);
                float3 vb = float3(0, 2, downZ - upZ);

                float3 normal = normalize(cross(va, vb));

                // return float4(normal * 0.5 + 0.5, 1);

                float3 worldNormal = mul((float3x3)unity_MatrixInvV, normal);

                return float4(worldNormal * 0.5 + 0.5, 1);
            }
            ENDHLSL

        }
    }
}
