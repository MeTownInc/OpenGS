// SPDX-License-Identifier: MIT
Shader "Gaussian Splatting/Render Splats"
{
    SubShader
    {
        Tags
        {
            "RenderType"="Transparent" "Queue"="Transparent"
        }

        Pass
        {
            Name "ColorPass"

            ZWrite Off
            ZTest Always
            Blend OneMinusDstAlpha One
            Cull Off

            HLSLPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma require compute
            #pragma use_dxc

            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
            #include "GaussianSplatting.hlsl"

            StructuredBuffer<uint> _OrderBuffer;

            struct v2f
            {
                half4 col : COLOR0;
                float2 pos : TEXCOORD0;
                float4 vertex : SV_POSITION;
            };

            StructuredBuffer<SplatViewData> _SplatViewData;
            ByteAddressBuffer _SplatSelectedBits;
            uint _SplatBitsValid;

            v2f vert(uint vtxID : SV_VertexID, uint instID : SV_InstanceID)
            {
                v2f o = (v2f)0;
                instID = _OrderBuffer[instID];
                SplatViewData view = _SplatViewData[instID];
                float4 centerClipPos = view.pos;
                bool behindCam = centerClipPos.w <= 0;
                if (behindCam)
                {
                    o.vertex = asfloat(0x7fc00000);
                    // NaN discards the primitive
                }
                else
                {
                    float4 screenParams = GetScaledScreenParams();

                    o.col.r = f16tof32(view.color.x >> 16);
                    o.col.g = f16tof32(view.color.x);
                    o.col.b = f16tof32(view.color.y >> 16);
                    o.col.a = f16tof32(view.color.y);

                    uint idx = vtxID;
                    float2 quadPos = float2(idx & 1, (idx >> 1) & 1) * 2.0 - 1.0;
                    quadPos *= 2;

                    o.pos = quadPos;

                    float2 deltaScreenPos = (quadPos.x * view.axis1 + quadPos.y * view.axis2) * 2 / screenParams.xy;
                    o.vertex = centerClipPos;
                    o.vertex.xy += deltaScreenPos * centerClipPos.w;

                    // is this splat selected?
                    if (_SplatBitsValid)
                    {
                        uint wordIdx = instID / 32;
                        uint bitIdx = instID & 31;
                        uint selVal = _SplatSelectedBits.Load(wordIdx * 4);
                        if (selVal & (1 << bitIdx))
                        {
                            o.col.a = -1;
                        }
                    }
                }
                FlipProjectionIfBackbuffer(o.vertex);
                return o;
            }

            half4 frag(v2f i) : SV_Target
            {
                float power = -dot(i.pos, i.pos);
                half alpha = exp(power);
                if (i.col.a >= 0)
                {
                    alpha = saturate(alpha * i.col.a);
                }
                else
                {
                    // "selected" splat: magenta outline, increase opacity, magenta tint
                    half3 selectedColor = half3(1, 0, 1);
                    if (alpha > 7.0 / 255.0)
                    {
                        if (alpha < 10.0 / 255.0)
                        {
                            alpha = 1;
                            i.col.rgb = selectedColor;
                        }
                        alpha = saturate(alpha + 0.3);
                    }
                    i.col.rgb = lerp(i.col.rgb, selectedColor, 0.5);
                }

                if (alpha < 1.0 / 255.0)
                    discard;

                half4 res = half4(i.col.rgb * alpha, alpha);
                return res;
            }
            ENDHLSL
        }

        Pass
        {
            Name "DepthPrepass"

            ZWrite Off
            ZTest Always
            Blend OneMinusDstAlpha One
            Cull Off

            HLSLPROGRAM
            #pragma vertex vertDepth
            #pragma fragment fragDepth
            #pragma require compute
            #pragma use_dxc

            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
            #include "GaussianSplatting.hlsl"

            StructuredBuffer<uint> _OrderBuffer;
            StructuredBuffer<SplatViewData> _SplatViewData;
            ByteAddressBuffer _SplatSelectedBits;
            uint _SplatBitsValid;

            struct v2f_depth
            {
                half4 col : COLOR0;
                float2 pos : TEXCOORD0;
                float4 vertex : SV_POSITION;
            };

            struct PSOut
            {
                float4 depth : SV_Target0;
            };

            v2f_depth vertDepth(uint vtxID : SV_VertexID, uint instID : SV_InstanceID)
            {
                v2f_depth o = (v2f_depth)0;

                instID = _OrderBuffer[instID];
                SplatViewData view = _SplatViewData[instID];

                float4 centerClipPos = view.pos;
                if (centerClipPos.w <= 0)
                {
                    o.vertex = asfloat(0x7fc00000); // NaN discards primitive
                    return o;
                }

                float4 screenParams = GetScaledScreenParams();

                o.col.r = f16tof32(view.color.x >> 16);
                o.col.g = f16tof32(view.color.x);
                o.col.b = f16tof32(view.color.y >> 16);
                o.col.a = f16tof32(view.color.y);

                uint idx = vtxID;
                float2 quadPos = float2(idx & 1, (idx >> 1) & 1) * 2.0 - 1.0;
                quadPos *= 2.0;
                o.pos = quadPos;

                float2 deltaScreenPos = (quadPos.x * view.axis1 + quadPos.y * view.axis2) * 2.0 / screenParams.xy;

                o.vertex = centerClipPos;
                o.vertex.xy += deltaScreenPos * centerClipPos.w;

                FlipProjectionIfBackbuffer(o.vertex);

                return o;
            }

            PSOut fragDepth(v2f_depth i)
            {
                PSOut o;

                float power = -dot(i.pos, i.pos);
                float alpha = exp(power);
                alpha = saturate(alpha * i.col.a);

                if (alpha < 1.0 / 255.0)
                    discard;

                float4 screenParams = GetScaledScreenParams();

                float depth = i.vertex.w;

                // cot(fov/2)
                float cot = unity_CameraProjection[1][1];

                float depth2px = screenParams.y;

                o.depth = float4(
                    depth * depth2px * alpha,
                    depth * alpha,
                    i.col.a,
                    alpha
                );

                return o;
            }
            ENDHLSL
        }

        Pass
        {
            Name "Shadow"
            Tags
            {
                "LightMode" = "ShadowCaster"
            }

            ZWrite Off
            Blend OneMinusDstAlpha One
            Cull Off

            HLSLPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma require compute
            #pragma use_dxc

            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
            #include "GaussianSplatting.hlsl"

            StructuredBuffer<uint> _OrderBuffer;
            float4 _GSShadowMapParams;

            struct v2f
            {
                half4 col : COLOR0;
                float2 pos : TEXCOORD0;
                float4 vertex : SV_POSITION;
            };

            StructuredBuffer<SplatViewData> _SplatViewData;
            ByteAddressBuffer _SplatSelectedBits;
            uint _SplatBitsValid;

            v2f vert(uint vtxID : SV_VertexID, uint instID : SV_InstanceID)
            {
                v2f o = (v2f)0;
                instID = _OrderBuffer[instID];
                SplatViewData view = _SplatViewData[instID];
                float4 centerClipPos = view.pos;
                bool behindCam = centerClipPos.w <= 0;
                if (behindCam)
                {
                    o.vertex = asfloat(0x7fc00000);
                    // NaN discards the primitive
                }
                else
                {
                    float4 screenParams = _GSShadowMapParams;

                    o.col.r = f16tof32(view.color.x >> 16);
                    o.col.g = f16tof32(view.color.x);
                    o.col.b = f16tof32(view.color.y >> 16);
                    o.col.a = f16tof32(view.color.y);

                    uint idx = vtxID;
                    float2 quadPos = float2(idx & 1, (idx >> 1) & 1) * 2.0 - 1.0;
                    quadPos *= 2;

                    o.pos = quadPos;

                    float2 deltaScreenPos = (quadPos.x * view.axis1 + quadPos.y * view.axis2) * 2 / screenParams.xy;
                    o.vertex = centerClipPos;
                    o.vertex.xy += deltaScreenPos * centerClipPos.w;

                    // is this splat selected?
                    if (_SplatBitsValid)
                    {
                        uint wordIdx = instID / 32;
                        uint bitIdx = instID & 31;
                        uint selVal = _SplatSelectedBits.Load(wordIdx * 4);
                        if (selVal & (1 << bitIdx))
                        {
                            o.col.a = -1;
                        }
                    }
                }
                FlipProjectionIfBackbuffer(o.vertex);
                return o;
            }

            half4 frag(v2f i) : SV_Target
            {
                float power = -dot(i.pos, i.pos);
                float alpha = exp(power);
                alpha = saturate(alpha * i.col.a);

                if (alpha < 1.0 / 255.0)
                    discard;

                float4 screenParams = _GSShadowMapParams;

                float4 res = float4(
                    i.vertex.z * alpha,
                    0,
                    i.col.a,
                    alpha
                );

                return res;
            }
            ENDHLSL
        }
    }
}
