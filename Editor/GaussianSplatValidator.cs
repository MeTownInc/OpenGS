// SPDX-License-Identifier: MIT

using System.IO;
using GaussianSplatting.Runtime;
using Unity.Burst;
using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
using Unity.Jobs;
using Unity.Mathematics;
using UnityEditor;
using UnityEngine;
using UnityEngine.Experimental.Rendering;

namespace GaussianSplatting.Editor
{
    [BurstCompile]
    public static class GaussianSplatValidator
    {
        #region Constants
        private const int kDiffScale = 5;

        private const int kDiffThreshold = 3 * kDiffScale;

        private const float kPSNRThreshold = 90.0f;

        private const int kDiffPixelThreshold = 50;

        private const string kRefImagesPath = "../../docs/RefImages/";

        private const string kAssetsPath = "Assets/GaussianAssets/";

        private const string kOutputPath = "../../Shot-";
        #endregion

        #region Data Structures
        struct RefItem
        {
            public string assetPath;

            public int cameraIndex;

            public float fov;
        }
        #endregion

        #region Menu Items
        [MenuItem("Tools/Gaussian Splats/Debug/Validate Render against SBIR")]
        public static void ValidateSBIR()
        {
            ValidateImpl("SBIR");
        }

        [MenuItem("Tools/Gaussian Splats/Debug/Validate Render against D3D12")]
        public static void ValidateD3D12()
        {
            ValidateImpl("D3D12");
        }
        #endregion

        #region Validation Methods
        static unsafe void ValidateImpl(string refPrefix)
        {
            var gaussians = FindGaussianSplatRenderer();
            if (gaussians == null)
                return;

            var items = GetValidationItems();
            var cam = Camera.main;
            var (oldAsset, oldCamPos, oldCamRot, oldCamFov) = SaveCameraState(gaussians, cam);

            try
            {
                ProcessValidationItems(refPrefix, items, gaussians, cam);
            }
            finally
            {
                RestoreCameraState(gaussians, cam, oldAsset, oldCamPos, oldCamRot, oldCamFov);
                EditorUtility.ClearProgressBar();
            }
        }

        private static GaussianSplatRenderer FindGaussianSplatRenderer()
        {
            var gaussians =
                Object.FindObjectOfType(typeof(GaussianSplatRenderer)) as GaussianSplatRenderer;
            if (gaussians == null)
            {
                Debug.LogError("No GaussianSplatRenderer object found");
            }
            return gaussians;
        }

        private static RefItem[] GetValidationItems()
        {
            return new RefItem[]
            {
                new()
                {
                    assetPath = "bicycle",
                    cameraIndex = 0,
                    fov = 39.09651f,
                },
                new()
                {
                    assetPath = "truck",
                    cameraIndex = 30,
                    fov = 50,
                },
                new()
                {
                    assetPath = "garden",
                    cameraIndex = 30,
                    fov = 47,
                },
            };
        }

        /// <param name="gaussians">Gaussian Splat Renderer</param>
        private static (
            GaussianSplatAsset oldAsset,
            Vector3 oldCamPos,
            Quaternion oldCamRot,
            float oldCamFov
        ) SaveCameraState(GaussianSplatRenderer gaussians, Camera cam)
        {
            return (
                gaussians.asset,
                cam.transform.localPosition,
                cam.transform.localRotation,
                cam.fieldOfView
            );
        }

        /// <param name="gaussians">Gaussian Splat Renderer</param>
        private static void RestoreCameraState(
            GaussianSplatRenderer gaussians,
            Camera cam,
            GaussianSplatAsset oldAsset,
            Vector3 oldCamPos,
            Quaternion oldCamRot,
            float oldCamFov
        )
        {
            cam.targetTexture = null;
            gaussians.Asset = oldAsset;
            gaussians.Update();
            cam.transform.localPosition = oldCamPos;
            cam.transform.localRotation = oldCamRot;
            cam.fieldOfView = oldCamFov;
        }

        /// <param name="gaussians">Gaussian Splat Renderer</param>
        private static unsafe void ProcessValidationItems(
            string refPrefix,
            RefItem[] items,
            GaussianSplatRenderer gaussians,
            Camera cam
        )
        {
            for (var index = 0; index < items.Length; index++)
            {
                var item = items[index];
                EditorUtility.DisplayProgressBar(
                    "Validating Gaussian splat rendering",
                    item.assetPath,
                    (float)index / items.Length
                );

                ProcessValidationItem(refPrefix, item, gaussians, cam);
            }
        }

        /// <param name="gaussians">Gaussian Splat Renderer</param>
        private static unsafe void ProcessValidationItem(
            string refPrefix,
            RefItem item,
            GaussianSplatRenderer gaussians,
            Camera cam
        )
        {
            var gs = LoadValidationAsset(item);
            if (gs == null)
                return;

            var refImageFile = GetRefImagePath(refPrefix, item);
            if (!File.Exists(refImageFile))
            {
                Debug.LogError(
                    $"Did not find reference image for validation item {item.assetPath} at {refImageFile}"
                );
                return;
            }

            var (compareTexture, renderTarget, captureTexture, diffPixels) = SetupRendering(
                item,
                cam,
                refImageFile
            );

            try
            {
                RenderAndCompare(
                    gaussians,
                    gs,
                    item,
                    cam,
                    renderTarget,
                    captureTexture,
                    compareTexture,
                    diffPixels,
                    refPrefix
                );
            }
            finally
            {
                CleanupRendering(compareTexture, renderTarget, captureTexture, diffPixels);
            }
        }

        private static GaussianSplatAsset LoadValidationAsset(RefItem item)
        {
            var path =
                $"{kAssetsPath}{item.assetPath}-point_cloud-iteration_30000-point_cloud.asset";
            var gs = AssetDatabase.LoadAssetAtPath<GaussianSplatAsset>(path);
            if (gs == null)
            {
                Debug.LogError(
                    $"Did not find asset for validation item {item.assetPath} at {path}"
                );
            }
            return gs;
        }

        private static string GetRefImagePath(string refPrefix, RefItem item)
        {
            return $"{kRefImagesPath}{refPrefix}_{item.assetPath}{item.cameraIndex}.png";
        }

        private static (
            Texture2D compareTexture,
            RenderTexture renderTarget,
            Texture2D captureTexture,
            NativeArray<Color32> diffPixels
        ) SetupRendering(RefItem item, Camera cam, string refImageFile)
        {
            var compareTexture = new Texture2D(
                4,
                4,
                GraphicsFormat.R8G8B8A8_SRGB,
                TextureCreationFlags.None
            );
            byte[] refImageBytes = File.ReadAllBytes(refImageFile);
            ImageConversion.LoadImage(compareTexture, refImageBytes, false);

            int width = compareTexture.width;
            int height = compareTexture.height;

            var renderTarget = RenderTexture.GetTemporary(
                width,
                height,
                24,
                GraphicsFormat.R8G8B8A8_SRGB
            );
            cam.targetTexture = renderTarget;
            cam.fieldOfView = item.fov;

            var captureTexture = new Texture2D(
                width,
                height,
                GraphicsFormat.R8G8B8A8_SRGB,
                TextureCreationFlags.None
            );
            NativeArray<Color32> diffPixels = new(width * height, Allocator.Persistent);

            return (compareTexture, renderTarget, captureTexture, diffPixels);
        }

        /// <param name="gaussians">Gaussian Splat Renderer</param>
        /// <param name="gs">Gaussian Splat Asset</param>
        private static unsafe void RenderAndCompare(
            GaussianSplatRenderer gaussians,
            GaussianSplatAsset gs,
            RefItem item,
            Camera cam,
            RenderTexture renderTarget,
            Texture2D captureTexture,
            Texture2D compareTexture,
            NativeArray<Color32> diffPixels,
            string refPrefix
        )
        {
            gaussians.Asset = gs;
            gaussians.Update();
            gaussians.ActivateCamera(item.cameraIndex);
            cam.Render();
            Graphics.SetRenderTarget(renderTarget);
            captureTexture.ReadPixels(
                new Rect(0, 0, compareTexture.width, compareTexture.height),
                0,
                0
            );

            var (psnr, rmse, errorsCount) = CompareImages(
                compareTexture,
                captureTexture,
                diffPixels
            );
            HandleComparisonResult(
                refPrefix,
                item,
                psnr,
                rmse,
                errorsCount,
                compareTexture,
                captureTexture,
                diffPixels
            );
        }

        private static unsafe (float psnr, float rmse, int errorsCount) CompareImages(
            Texture2D compareTexture,
            Texture2D captureTexture,
            NativeArray<Color32> diffPixels
        )
        {
            NativeArray<Color32> refPixels = compareTexture.GetPixelData<Color32>(0);
            NativeArray<Color32> gotPixels = captureTexture.GetPixelData<Color32>(0);

            float psnr = 0,
                rmse = 0;
            int errorsCount = 0;

            DiffImagesJob difJob = new DiffImagesJob();
            difJob.difPixels = diffPixels;
            difJob.refPixels = refPixels;
            difJob.gotPixels = gotPixels;
            difJob.psnrPtr = &psnr;
            difJob.rmsePtr = &rmse;
            difJob.difPixCount = &errorsCount;
            difJob.Schedule().Complete();

            return (psnr, rmse, errorsCount);
        }

        private static unsafe void HandleComparisonResult(
            string refPrefix,
            RefItem item,
            float psnr,
            float rmse,
            int errorsCount,
            Texture2D compareTexture,
            Texture2D captureTexture,
            NativeArray<Color32> diffPixels
        )
        {
            if (errorsCount > kDiffPixelThreshold || psnr < kPSNRThreshold)
            {
                Debug.LogWarning(
                    $"{refPrefix} {item.assetPath} cam {item.cameraIndex}: RMSE {rmse:F2} PSNR {psnr:F2} diff pixels {errorsCount:N0}"
                );

                SaveComparisonImages(refPrefix, item, diffPixels, compareTexture, captureTexture);
            }
            else
            {
                DeleteComparisonImages(refPrefix, item);
            }
        }

        private static unsafe void SaveComparisonImages(
            string refPrefix,
            RefItem item,
            NativeArray<Color32> diffPixels,
            Texture2D compareTexture,
            Texture2D captureTexture
        )
        {
            string pathDif =
                $"{kOutputPath}{refPrefix}-{item.assetPath}{item.cameraIndex}-diff.png";
            string pathRef = $"{kOutputPath}{refPrefix}-{item.assetPath}{item.cameraIndex}-ref.png";
            string pathGot = $"{kOutputPath}{refPrefix}-{item.assetPath}{item.cameraIndex}-got.png";

            SaveImageAsPNG(diffPixels, pathDif, compareTexture.width, compareTexture.height);
            SaveImageAsPNG(
                compareTexture.GetPixelData<Color32>(0),
                pathRef,
                compareTexture.width,
                compareTexture.height
            );
            SaveImageAsPNG(
                captureTexture.GetPixelData<Color32>(0),
                pathGot,
                captureTexture.width,
                captureTexture.height
            );
        }

        private static unsafe void SaveImageAsPNG(
            NativeArray<Color32> pixels,
            string path,
            int width,
            int height
        )
        {
            NativeArray<byte> pngBytes = ImageConversion.EncodeNativeArrayToPNG(
                pixels,
                GraphicsFormat.R8G8B8A8_SRGB,
                (uint)width,
                (uint)height
            );
            File.WriteAllBytes(path, pngBytes.ToArray());
            pngBytes.Dispose();
        }

        private static void DeleteComparisonImages(string refPrefix, RefItem item)
        {
            string pathDif =
                $"{kOutputPath}{refPrefix}-{item.assetPath}{item.cameraIndex}-diff.png";
            string pathRef = $"{kOutputPath}{refPrefix}-{item.assetPath}{item.cameraIndex}-ref.png";
            string pathGot = $"{kOutputPath}{refPrefix}-{item.assetPath}{item.cameraIndex}-got.png";

            File.Delete(pathDif);
            File.Delete(pathRef);
            File.Delete(pathGot);
        }

        private static void CleanupRendering(
            Texture2D compareTexture,
            RenderTexture renderTarget,
            Texture2D captureTexture,
            NativeArray<Color32> diffPixels
        )
        {
            diffPixels.Dispose();
            RenderTexture.ReleaseTemporary(renderTarget);
            Object.DestroyImmediate(captureTexture);
            Object.DestroyImmediate(compareTexture);
        }
        #endregion

        #region Job Structures
        [BurstCompile]
        struct DiffImagesJob : IJob
        {
            public NativeArray<Color32> refPixels;

            public NativeArray<Color32> gotPixels;

            public NativeArray<Color32> difPixels;

            [NativeDisableUnsafePtrRestriction]
            public unsafe float* rmsePtr;

            [NativeDisableUnsafePtrRestriction]
            public unsafe float* psnrPtr;

            [NativeDisableUnsafePtrRestriction]
            public unsafe int* difPixCount;

            public unsafe void Execute()
            {
                *difPixCount = 0;
                double sumSqDif = 0;

                for (int i = 0; i < refPixels.Length; ++i)
                {
                    ProcessPixel(i, ref sumSqDif);
                }

                CalculateMetrics(sumSqDif);
            }

            private unsafe void ProcessPixel(int i, ref double sumSqDif)
            {
                Color32 cref = refPixels[i];
                cref = new Color32(cref.g, cref.b, cref.a, 255);
                refPixels[i] = cref;

                Color32 cgot = gotPixels[i];
                cgot.a = 255;
                gotPixels[i] = cgot;

                Color32 cdif = CalculatePixelDifference(cref, cgot);
                sumSqDif += cdif.r * cdif.r + cdif.g * cdif.g + cdif.b * cdif.b;

                ApplyDiffScaling(ref cdif);
                difPixels[i] = cdif;

                if (IsPixelDifferent(cdif))
                {
                    (*difPixCount)++;
                }
            }

            private static Color32 CalculatePixelDifference(Color32 cref, Color32 cgot)
            {
                return new Color32(
                    (byte)math.abs(cref.r - cgot.r),
                    (byte)math.abs(cref.g - cgot.g),
                    (byte)math.abs(cref.b - cgot.b),
                    255
                );
            }

            private static void ApplyDiffScaling(ref Color32 cdif)
            {
                cdif.r = (byte)math.min(255, cdif.r * kDiffScale);
                cdif.g = (byte)math.min(255, cdif.g * kDiffScale);
                cdif.b = (byte)math.min(255, cdif.b * kDiffScale);
            }

            private static bool IsPixelDifferent(Color32 cdif)
            {
                return cdif.r >= kDiffThreshold
                    || cdif.g >= kDiffThreshold
                    || cdif.b >= kDiffThreshold;
            }

            private unsafe void CalculateMetrics(double sumSqDif)
            {
                double meanSqDif = sumSqDif / (refPixels.Length * 3);
                double rmse = math.sqrt(meanSqDif);
                double psnr = 20.0 * math.log10(255.0) - 10.0 * math.log10(rmse * rmse);

                *rmsePtr = (float)rmse;
                *psnrPtr = (float)psnr;
            }
        }
        #endregion
    }
}
