// SPDX-License-Identifier: MIT
Shader "Hidden/Gaussian Splatting/Composite"
{
    SubShader
    {
        Pass
        {
            ZWrite Off
            ZTest Always
            Cull Off
            Blend SrcAlpha OneMinusSrcAlpha

            HLSLPROGRAM
            #pragma vertex Vert
            #pragma fragment frag
            #pragma require compute
            #pragma use_dxc

            #pragma multi_compile _ _MAIN_LIGHT_SHADOWS
            #pragma multi_compile _ _MAIN_LIGHT_SHADOWS_CASCADE
            #pragma multi_compile _ _SHADOWS_SOFT
            #pragma multi_compile _ _ADDITIONAL_LIGHTS
            #pragma multi_compile _ _ADDITIONAL_LIGHT_SHADOWS
            #pragma multi_compile_fragment _ _SCREEN_SPACE_OCCLUSION

            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
            #include "Packages/com.unity.render-pipelines.core/Runtime/Utilities/Blit.hlsl"
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Lighting.hlsl"

            TEXTURE2D(_FilteredDepth);
            TEXTURE2D(_PseudoNormal);
            TEXTURE2D(_SceneDepth);
            TEXTURE2D(_GaussianSplatRT);
            int _CompositeMode;
            float _DepthBias;
            int _UseSortFree;
            float _SortFreeBackgroundWeight;
            float _SortFreeExposure;

            float3 DecomposeDigit(float value, float digit)
            {
                float b = value % digit;
                value = trunc(value / digit);
                float g = value % digit;
                value = trunc(value / digit);
                float r = value % digit;

                return float3(r, g, b);
            }

            float phi(float dot)
            {
                if (dot < 0)
                {
                    return 0;
                }
                else if (dot > 1)
                {
                    return 1;
                }

                return sqrt(1 - (dot - 1) * (dot - 1));
            }

            float bezier1D(float t, float a, float b, float c, float d)
            {
                float u = 1 - t;
                return u * u * u * a + 3 * u * u * t * b + 3 * u * t * t * c + t * t * t * d;
            }

            float phi2(float dot, float2 p0, float2 p1, float2 p2, float2 p3)
            {
                float lo = 0;
                float hi = 1;
                float t = 0;
                for (int i = 0; i < 50; i++)
                {
                    t = (lo + hi) / 2;
                    float xt = bezier1D(t, p0.x, p1.x, p2.x, p3.x);
                    if (xt < dot)
                    {
                        lo = t;
                    }
                    else
                    {
                        hi = t;
                    }
                }

                return bezier1D(t, p0.y, p1.y, p2.y, p3.y);
            }

            float4 frag(Varyings i) : SV_Target
            {
                if (_UseSortFree != 0)
                {
                    // The additive pass stores sum(color * weight) in RGB and sum(weight) in A.
                    // This pass uses standard alpha blending, so return the Gaussian-only average
                    // as an unpremultiplied color and encode the learned background weight in alpha.

                    float4 accumulated = SAMPLE_TEXTURE2D(_BlitTexture, sampler_PointClamp, i.texcoord);
                    float accumulatedWeight = max(accumulated.a, 0.0);
                    if (accumulatedWeight <= 1e-6)
                        return float4(0, 0, 0, 0);

                    float totalWeight = max(accumulatedWeight + max(_SortFreeBackgroundWeight, 0.0), 1e-6);
                    float3 gaussianAverage = accumulated.rgb / accumulatedWeight;
                    float outputAlpha = saturate(accumulatedWeight / totalWeight);

                    return float4(Gamma22ToLinear(saturate(gaussianAverage)), outputAlpha);
                }

                float4 sampledColor = SAMPLE_TEXTURE2D(_BlitTexture, sampler_PointClamp, i.texcoord);

                if (sampledColor.a == 0)
                {
                    discard;
                }


                float4 sampledFilteredDepth = SAMPLE_TEXTURE2D(_FilteredDepth, sampler_PointClamp, i.texcoord);
                float depth = sampledFilteredDepth.g / sampledFilteredDepth.a;

                float4 clipPos = mul(UNITY_MATRIX_P, float4(0, 0, -depth, 1));
                float deviceDepth = clipPos.z / clipPos.w;

                float sceneDeviceDepth = SAMPLE_TEXTURE2D(_SceneDepth, sampler_PointClamp, i.texcoord).r;
                #if UNITY_REVERSED_Z
                    if (deviceDepth < sceneDeviceDepth) discard;
                #else
                    if (deviceDepth > sceneDeviceDepth) discard;
                #endif

                float4 color = float4(Gamma22ToLinear(sampledColor.rgb / sampledColor.a), sampledColor.a);

                if (_CompositeMode == 0) // OriginColor
                {
                    return color;
                }


                if (_CompositeMode == 1) // Translucent
                {
                    return float4(color.rgb, 0.2);
                }

                float digit = 10;

                if (_CompositeMode == 2) // Depth
                {
                    return float4(DecomposeDigit(depth, digit) / digit, 1);
                }

                float3 positionWS = ComputeWorldSpacePosition(i.texcoord, deviceDepth, UNITY_MATRIX_I_VP);

                float4 shadowCoord = TransformWorldToShadowCoord(positionWS);
                shadowCoord.z += _DepthBias;

                Light mainLight = GetMainLight(shadowCoord);

                float3 normalColor = SAMPLE_TEXTURE2D(_PseudoNormal, sampler_PointClamp, i.texcoord).rgb;

                if (_CompositeMode == 3) // Normal
                {
                    return float4(normalColor, 1.0);
                }

                float3 normal = normalize(normalColor * 2 - 1);

                if (_CompositeMode == 4) // NormalShading
                {
                    float NdotL = saturate(dot(normal, mainLight.direction));
                    float3 lighting = mainLight.color * NdotL;
                    return float4(color.rgb * lighting, color.a);
                }

                if (_CompositeMode == 5) // Shadow
                {
                    float3 lighting = mainLight.color;
                    lighting *= mainLight.shadowAttenuation;
                    return float4(color.rgb * lighting, color.a);
                }

                float NdotL = saturate(dot(normal, mainLight.direction));

                // float3 lighting = mainLight.color * phi2(NdotL, float2(0, 0), float2(0.8, 0.8), float2(0.5, 0.9), float2(1, 1));
                float3 lighting = mainLight.color * phi(NdotL);
                // float3 lighting = mainLight.color * NdotL;
                lighting *= mainLight.shadowAttenuation;
                // lighting *= mainLight.distanceAttenuation;

                float3 ambient = SampleSH(normal);

                // return float4(ambient, 1);

                float3 finalColor = color.rgb * (lighting + ambient);

                if (_CompositeMode == 6) // Relighting
                {
                    return float4(finalColor, color.a);
                }

                return float4(0, 0, 0, 1);
            }
            ENDHLSL
        }
    }
}
