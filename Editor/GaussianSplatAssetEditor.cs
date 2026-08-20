// SPDX-License-Identifier: MIT

using GaussianSplatting.Runtime;
using Unity.Collections.LowLevel.Unsafe;
using UnityEditor;
using UnityEngine;

namespace GaussianSplatting.Editor
{
    [CustomEditor(typeof(GaussianSplatAsset))]
    [CanEditMultipleObjects]
    public class GaussianSplatAssetEditor : UnityEditor.Editor
    {
        #region Constants
        private const float kVersionMismatchColorMultiplier = 0.5f;
        #endregion

        #region Unity Editor Lifecycle
        public override void OnInspectorGUI()
        {
            var gs = target as GaussianSplatAsset;
            if (!gs)
                return;

            using var _ = new EditorGUI.DisabledScope(true);

            if (targets.Length == 1)
                DrawSingleAssetGUI(gs);
            else
                DrawMultipleAssetsGUI();
        }
        #endregion

        #region GUI Drawing Methods
        /// <param name="gs">Gaussian Splat Asset</param>
        private static void DrawSingleAssetGUI(GaussianSplatAsset gs)
        {
            DrawBasicInfo(gs);
            DrawMemoryUsage(gs);
            DrawBoundsInfo(gs);
            DrawDataHash(gs);
        }

        private void DrawMultipleAssetsGUI()
        {
            int totalCount = CalculateTotalSplatCount();
            EditorGUILayout.TextField("Total Splats", $"{totalCount:N0}");
        }

        /// <param name="gs">Gaussian Splat Asset</param>
        private static void DrawBasicInfo(GaussianSplatAsset gs)
        {
            var splatCount = gs.splatCount;
            EditorGUILayout.TextField("Splats", $"{splatCount:N0}");

            DrawVersionInfo(gs);
        }

        /// <param name="gs">Gaussian Splat Asset</param>
        private static void DrawVersionInfo(GaussianSplatAsset gs)
        {
            var prevBackColor = GUI.backgroundColor;
            if (gs.formatVersion != GaussianSplatAsset.kCurrentVersion)
                GUI.backgroundColor *= kVersionMismatchColorMultiplier;

            EditorGUILayout.IntField("Version", gs.formatVersion);
            GUI.backgroundColor = prevBackColor;
        }

        /// <param name="gs">Gaussian Splat Asset</param>
        private static void DrawMemoryUsage(GaussianSplatAsset gs)
        {
            var (sizePos, sizeOther, sizeCol, sizeSH, sizeChunk) = CalculateDataSizes(gs);
            long totalSize = sizePos + sizeOther + sizeSH + sizeCol + sizeChunk;

            EditorGUILayout.TextField("Memory", EditorUtility.FormatBytes(totalSize));
            EditorGUI.indentLevel++;

            EditorGUILayout.TextField(
                "Positions",
                $"{EditorUtility.FormatBytes(sizePos)}  ({gs.posFormat})"
            );
            EditorGUILayout.TextField(
                "Other",
                $"{EditorUtility.FormatBytes(sizeOther)}  ({gs.scaleFormat})"
            );
            EditorGUILayout.TextField(
                "Base color",
                $"{EditorUtility.FormatBytes(sizeCol)}  ({gs.colorFormat})"
            );
            EditorGUILayout.TextField(
                "SHs",
                $"{EditorUtility.FormatBytes(sizeSH)}  ({gs.shFormat})"
            );
            EditorGUILayout.TextField(
                "Chunks",
                $"{EditorUtility.FormatBytes(sizeChunk)}  ({UnsafeUtility.SizeOf<GaussianSplatAsset.ChunkInfo>()} B/chunk)"
            );

            EditorGUI.indentLevel--;
        }

        /// <param name="gs">Gaussian Splat Asset</param>
        private static void DrawBoundsInfo(GaussianSplatAsset gs)
        {
            EditorGUILayout.Vector3Field("Bounds Min", gs.boundsMin);
            EditorGUILayout.Vector3Field("Bounds Max", gs.boundsMax);
        }

        /// <param name="gs">Gaussian Splat Asset</param>
        private static void DrawDataHash(GaussianSplatAsset gs)
        {
            EditorGUILayout.TextField("Data Hash", gs.dataHash.ToString());
        }
        #endregion

        #region Utility Methods
        private int CalculateTotalSplatCount()
        {
            int totalCount = 0;
            foreach (var tgt in targets)
            {
                var gss = tgt as GaussianSplatAsset;
                if (gss)
                {
                    totalCount += gss.splatCount;
                }
            }
            return totalCount;
        }

        /// <param name="gs">Gaussian Splat Asset</param>
        private static (
            long sizePos,
            long sizeOther,
            long sizeCol,
            long sizeSH,
            long sizeChunk
        ) CalculateDataSizes(GaussianSplatAsset gs)
        {
            long sizePos = gs.posData?.dataSize ?? 0;
            long sizeOther = gs.otherData?.dataSize ?? 0;
            long sizeCol = gs.colorData?.dataSize ?? 0;
            long sizeSH = GaussianSplatAsset.CalcSHDataSize(gs.splatCount, gs.shFormat);
            long sizeChunk = gs.chunkData?.dataSize ?? 0;

            return (sizePos, sizeOther, sizeCol, sizeSH, sizeChunk);
        }
        #endregion
    }
}
