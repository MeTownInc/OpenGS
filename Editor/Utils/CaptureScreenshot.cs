// SPDX-License-Identifier: MIT

using System.IO;
using UnityEditor;
using UnityEngine;

namespace GaussianSplatting.Editor.Utils
{
    public class CaptureScreenshot : MonoBehaviour
    {
        #region Constants
        private const string SCREENSHOT_NAME_PATTERN = "Shot-{0:0000}.png";

        private const int MAX_ATTEMPTS = 10000;
        #endregion

        #region Menu Items
        [MenuItem("Tools/Gaussian Splats/Debug/Capture Screenshot %g")]
        public static void CaptureShot()
        {
            try
            {
                string screenshotPath = GenerateUniqueFilePath();
                if (string.IsNullOrEmpty(screenshotPath))
                {
                    Debug.LogError("[CaptureScreenshot] Cannot create valid file path.");
                    return;
                }

                ScreenCapture.CaptureScreenshot(screenshotPath);
                Debug.Log($"[CaptureScreenshot] Screenshot captured: {screenshotPath}");
            }
            catch (System.Exception e)
            {
                Debug.LogError(
                    $"[CaptureScreenshot] Error occurred while capturing the screenshot: {e.Message}"
                );
            }
        }
        #endregion

        #region Private Methods
        private static string GenerateUniqueFilePath()
        {
            try
            {
                for (int counter = 0; counter < MAX_ATTEMPTS; counter++)
                {
                    string fileName = string.Format(SCREENSHOT_NAME_PATTERN, counter);

                    if (!File.Exists(fileName))
                    {
                        return fileName;
                    }
                }

                Debug.LogWarning(
                    $"[CaptureScreenshot] Could not find a unique file path after {MAX_ATTEMPTS} attempts."
                );
                return null;
            }
            catch (System.Exception e)
            {
                Debug.LogError(
                    $"[CaptureScreenshot] Error occurred while creating a valid file path: {e.Message}"
                );
                return null;
            }
        }
        #endregion
    }
}
