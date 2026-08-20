// SPDX-License-Identifier: MIT
Shader "Hidden/Gaussian Splatting/Shadow Composite"
{
    SubShader
    {
        Pass
        {
            ZWrite On
            ZTest LEqual
            Cull Off
            ColorMask 0

            HLSLPROGRAM
            #pragma vertex Vert
            #pragma fragment frag
            #pragma require compute
            #pragma use_dxc

            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
            #include "Packages/com.unity.render-pipelines.core/Runtime/Utilities/Blit.hlsl"

            float frag(Varyings i) : SV_Depth
            {
                float4 sampledColor = SAMPLE_TEXTURE2D(_BlitTexture, sampler_PointClamp, i.texcoord);

                if (sampledColor.a < 0.5)
                    discard;

                return sampledColor.r / sampledColor.a;
            }
            ENDHLSL
        }
    }
}
