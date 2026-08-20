using GaussianSplatting.Runtime;
using UnityEditor;

namespace GaussianSplatting.Editor.Utils
{
    public class RenderTextureDebug
    {
        [MenuItem("Tools/Gaussian Splats/Debug/Dump RenderTexture %#D")]
        public static void RequestDump()
        {
            GaussianSplatURPFeature.DumpFlag = true;
        }
    }
}
