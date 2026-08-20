using System.IO;
using UnityEngine;

namespace GaussianSplatting.Runtime.Utils
{
    public class RenderTextureDebugger
    {
        public static void DumpFloatRT(RenderTexture rt, string fileName)
        {
            var tex = new Texture2D(rt.width, rt.height, TextureFormat.RGBAFloat, false);

            var previous = RenderTexture.active;
            RenderTexture.active = rt;

            tex.ReadPixels(new Rect(0, 0, rt.width, rt.height), 0, 0);
            tex.Apply();

            RenderTexture.active = previous;

            var rawData = tex.GetRawTextureData();

            var path = Path.Combine(Application.dataPath, fileName + ".bin");
            File.WriteAllBytes(path, rawData);

            Object.DestroyImmediate(tex);
            Debug.Log($"Float RT Dumped (Raw): {path} | Size: {rawData.Length} bytes");
        }
    }
}
