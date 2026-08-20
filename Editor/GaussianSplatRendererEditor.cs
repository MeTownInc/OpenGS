// SPDX-License-Identifier: MIT

using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using GaussianSplatting.Runtime;
using GaussianSplatting.Runtime.Utils;
using Unity.Collections.LowLevel.Unsafe;
using Unity.Mathematics;
using UnityEditor;
using UnityEditor.EditorTools;
using UnityEngine;
using GaussianSplatRenderer = GaussianSplatting.Runtime.GaussianSplatRenderer;

namespace GaussianSplatting.Editor
{
    [CustomEditor(typeof(GaussianSplatRenderer))]
    [CanEditMultipleObjects]
    public class GaussianSplatRendererEditor : UnityEditor.Editor
    {
        #region Constants
        private const string kPrefExportBake = "nesnausk.GaussianSplatting.ExportBakeTransform";

        private const int kEditStatsUpdateInterval = 10;

        private const float kCutoutDefaultScale = 0.25f;

        private const float kFrameBoundsShrinkRatio = 0.7f;
        #endregion

        #region Serialized Properties
        SerializedProperty m_PropAsset;

        SerializedProperty m_PropSplatScale;

        SerializedProperty m_PropOpacityScale;

        SerializedProperty m_PropSHOrder;

        SerializedProperty m_PropSHOnly;

        SerializedProperty m_PropSortNthFrame;

        SerializedProperty m_PropRenderMode;

        SerializedProperty m_PropPointDisplaySize;

        SerializedProperty m_PropCutouts;

        SerializedProperty m_PropShaderSplats;

        SerializedProperty m_PropShaderSplatsSortFree;

        SerializedProperty m_PropShaderDebugPoints;

        SerializedProperty m_PropShaderDebugBoxes;
        SerializedProperty m_PropGradientDepth;

        SerializedProperty m_PropCSSplatUtilities;
        #endregion

        #region Private Fields
        bool m_ResourcesExpanded = false;

        int m_CameraIndex = 0;

        bool m_ExportBakeTransform;

        static int s_EditStatsUpdateCounter = 0;

        static HashSet<GaussianSplatRendererEditor> s_AllEditors = new();
        #endregion

        #region Static Methods
        public static void BumpGUICounter()
        {
            ++s_EditStatsUpdateCounter;
        }

        public static void RepaintAll()
        {
            foreach (var e in s_AllEditors)
                e.Repaint();
        }
        #endregion

        #region Unity Editor Lifecycle
        public void OnEnable()
        {
            m_ExportBakeTransform = EditorPrefs.GetBool(kPrefExportBake, false);

            InitializeSerializedProperties();
            s_AllEditors.Add(this);
        }

        public void OnDisable()
        {
            s_AllEditors.Remove(this);
        }

        private void InitializeSerializedProperties()
        {
            m_PropAsset = serializedObject.FindProperty("m_Asset");
            m_PropSplatScale = serializedObject.FindProperty("m_SplatScale");
            m_PropOpacityScale = serializedObject.FindProperty("m_OpacityScale");
            m_PropSHOrder = serializedObject.FindProperty("m_SHOrder");
            m_PropSHOnly = serializedObject.FindProperty("m_SHOnly");
            m_PropSortNthFrame = serializedObject.FindProperty("m_SortNthFrame");
            m_PropRenderMode = serializedObject.FindProperty("m_CurrentRenderMode");
            m_PropPointDisplaySize = serializedObject.FindProperty("m_PointDisplaySize");
            m_PropCutouts = serializedObject.FindProperty("m_Cutouts");
            m_PropShaderSplats = serializedObject.FindProperty("m_ShaderSplats");
            m_PropShaderSplatsSortFree = serializedObject.FindProperty("m_ShaderSplatsSortFree");
            m_PropShaderDebugPoints = serializedObject.FindProperty("m_ShaderDebugPoints");
            m_PropShaderDebugBoxes = serializedObject.FindProperty("m_ShaderDebugBoxes");
            m_PropGradientDepth = serializedObject.FindProperty("m_ShaderGradientDepth");
            m_PropCSSplatUtilities = serializedObject.FindProperty("m_CSSplatUtilities");
        }
        #endregion

        #region GUI Drawing Methods
        public override void OnInspectorGUI()
        {
            var gs = target as GaussianSplatRenderer;
            if (!gs)
                return;

            serializedObject.Update();

            DrawDataAssetSection(gs);
            DrawRenderOptionsSection();
            DrawDebuggingSection();
            DrawResourcesSection();

            bool validAndEnabled = ValidateRenderer(gs);
            if (validAndEnabled)
            {
                if (targets.Length == 1)
                {
                    DrawCameraSection(gs);
                    DrawEditSection(gs);
                }
                else
                {
                    DrawMultiEditSection();
                }
            }

            serializedObject.ApplyModifiedProperties();
        }

        /// <param name="gs">Gaussian Splat Renderer</param>
        private void DrawDataAssetSection(GaussianSplatRenderer gs)
        {
            GUILayout.Label("Data Asset", EditorStyles.boldLabel);
            EditorGUILayout.PropertyField(m_PropAsset);

            if (!gs.HasValidAsset)
            {
                var msg =
                    gs.asset != null && gs.asset.formatVersion != GaussianSplatAsset.kCurrentVersion
                        ? "Gaussian Splat asset version is not compatible, please recreate the asset"
                        : "Gaussian Splat asset is not assigned or is empty";
                EditorGUILayout.HelpBox(msg, MessageType.Error);
            }
        }

        private void DrawRenderOptionsSection()
        {
            EditorGUILayout.Space();
            GUILayout.Label("Render Options", EditorStyles.boldLabel);
            EditorGUILayout.PropertyField(m_PropSplatScale);
            EditorGUILayout.PropertyField(m_PropOpacityScale);
            EditorGUILayout.PropertyField(m_PropSHOrder);
            EditorGUILayout.PropertyField(m_PropSHOnly);
            EditorGUILayout.PropertyField(m_PropSortNthFrame);
        }

        private void DrawDebuggingSection()
        {
            EditorGUILayout.Space();
            GUILayout.Label("Debugging Tweaks", EditorStyles.boldLabel);
            EditorGUILayout.PropertyField(m_PropRenderMode);
            if (
                m_PropRenderMode.intValue
                is (int)GaussianSplatRenderer.RenderMode.DebugPoints
                    or (int)GaussianSplatRenderer.RenderMode.DebugPointIndices
            )
                EditorGUILayout.PropertyField(m_PropPointDisplaySize);
        }

        private void DrawResourcesSection()
        {
            EditorGUILayout.Space();
            m_ResourcesExpanded = EditorGUILayout.Foldout(
                m_ResourcesExpanded,
                "Resources",
                true,
                EditorStyles.foldoutHeader
            );
            if (m_ResourcesExpanded)
            {
                EditorGUILayout.PropertyField(m_PropShaderSplats);
                EditorGUILayout.PropertyField(m_PropShaderSplatsSortFree);
                EditorGUILayout.PropertyField(m_PropShaderDebugPoints);
                EditorGUILayout.PropertyField(m_PropShaderDebugBoxes);
                EditorGUILayout.PropertyField(m_PropGradientDepth);
                EditorGUILayout.PropertyField(m_PropCSSplatUtilities);
            }
        }

        /// <param name="gs">Gaussian Splat Renderer</param>
        private bool ValidateRenderer(GaussianSplatRenderer gs)
        {
            bool validAndEnabled =
                gs && gs.enabled && gs.gameObject.activeInHierarchy && gs.HasValidAsset;
            if (validAndEnabled && !gs.HasValidRenderSetup)
            {
                EditorGUILayout.HelpBox("Shader resources are not set up", MessageType.Error);
                validAndEnabled = false;
            }
            return validAndEnabled;
        }
        #endregion

        #region Camera Management
        /// <param name="gs">Gaussian Splat Renderer</param>
        private void DrawCameraSection(GaussianSplatRenderer gs)
        {
            var asset = gs.asset;
            var cameras = asset.cameras;
            if (cameras != null && cameras.Length != 0)
            {
                EditorGUILayout.Space();
                GUILayout.Label("Cameras", EditorStyles.boldLabel);
                var camIndex = EditorGUILayout.IntSlider(
                    "Camera",
                    m_CameraIndex,
                    0,
                    cameras.Length - 1
                );
                camIndex = math.clamp(camIndex, 0, cameras.Length - 1);
                if (camIndex != m_CameraIndex)
                {
                    m_CameraIndex = camIndex;
                    gs.ActivateCamera(camIndex);
                }
            }
        }
        #endregion

        #region Multi-Edit Management
        private void DrawMultiEditSection()
        {
            DrawSeparator();
            CountTargetSplats(out var totalSplats, out var totalObjects);
            EditorGUILayout.LabelField("Total Objects", $"{totalObjects}");
            EditorGUILayout.LabelField("Total Splats", $"{totalSplats:N0}");

            if (ValidateMergeOperation(totalSplats))
            {
                if (GUILayout.Button($"Merge into {target.name}"))
                {
                    MergeSplatObjects();
                }
            }
        }

        private bool ValidateMergeOperation(int totalSplats)
        {
            if (totalSplats > GaussianSplatAsset.kMaxSplats)
            {
                EditorGUILayout.HelpBox(
                    $"Can't merge, too many splats (max. supported {GaussianSplatAsset.kMaxSplats:N0})",
                    MessageType.Warning
                );
                return false;
            }

            var targetGs = (GaussianSplatRenderer)target;
            if (!targetGs || !targetGs.HasValidAsset || !targetGs.isActiveAndEnabled)
            {
                EditorGUILayout.HelpBox(
                    $"Can't merge into {target.name} (no asset or disable)",
                    MessageType.Warning
                );
                return false;
            }

            foreach (var obj in targets)
            {
                var gs = obj as GaussianSplatRenderer;
                if (gs != null && gs.IsSortFree)
                {
                    EditorGUILayout.HelpBox(
                        "Sort-Free GS splat merge/copy is disabled because opacity-SH copying is not implemented.",
                        MessageType.Info
                    );
                    return false;
                }
            }

            if (targetGs.asset.chunkData != null)
            {
                EditorGUILayout.HelpBox(
                    $"Can't merge into {target.name} (needs to use Very High quality preset)",
                    MessageType.Warning
                );
                return false;
            }

            return true;
        }

        private void CountTargetSplats(out int totalSplats, out int totalObjects)
        {
            totalObjects = 0;
            totalSplats = 0;
            foreach (var obj in targets)
            {
                var gs = obj as GaussianSplatRenderer;
                if (!gs || !gs.HasValidAsset || !gs.isActiveAndEnabled)
                    continue;
                ++totalObjects;
                totalSplats += gs.splatCount;
            }
        }

        private void MergeSplatObjects()
        {
            CountTargetSplats(out var totalSplats, out _);
            if (totalSplats > GaussianSplatAsset.kMaxSplats)
                return;
            var targetGs = (GaussianSplatRenderer)target;

            int copyDstOffset = targetGs.splatCount;
            targetGs.EditSetSplatCount(totalSplats);
            foreach (var obj in targets)
            {
                var gs = obj as GaussianSplatRenderer;
                if (!gs || !gs.HasValidAsset || !gs.isActiveAndEnabled)
                    continue;
                if (gs == targetGs)
                    continue;
                gs.EditCopySplatsInto(targetGs, 0, copyDstOffset, gs.splatCount);
                copyDstOffset += gs.splatCount;
                gs.gameObject.SetActive(false);
            }
            Debug.Assert(
                copyDstOffset == totalSplats,
                $"Merge count mismatch, {copyDstOffset} vs {totalSplats}"
            );
            Selection.activeObject = targetGs;
        }
        #endregion

        #region Edit Management
        /// <param name="gs">Gaussian Splat Renderer</param>
        private void DrawEditSection(GaussianSplatRenderer gs)
        {
            ++s_EditStatsUpdateCounter;

            DrawSeparator();
            if (gs.IsSortFree)
            {
                EditorGUILayout.HelpBox(
                    "Sort-Free GS editing, cutouts, and splat copying are disabled because opacity-SH editing is not implemented.",
                    MessageType.Info
                );
                DrawExportControls(gs);
                DrawEditStats(gs);
                return;
            }

            DrawEditTools(gs);
            DrawCutoutControls(gs);
            DrawExportControls(gs);
            DrawEditStats(gs);
        }

        /// <param name="gs">Gaussian Splat Renderer</param>
        private void DrawEditTools(GaussianSplatRenderer gs)
        {
            bool wasToolActive = ToolManager.activeContextType == typeof(GaussianToolContext);
            GUILayout.BeginHorizontal();
            bool isToolActive = GUILayout.Toggle(wasToolActive, "Edit", EditorStyles.miniButton);

            using (new EditorGUI.DisabledScope(!gs.editModified))
            {
                if (GUILayout.Button("Reset", GUILayout.ExpandWidth(false)))
                {
                    if (
                        EditorUtility.DisplayDialog(
                            "Reset Splat Modifications?",
                            $"This will reset edits of {gs.name} to match the {gs.asset.name} asset. Continue?",
                            "Yes, reset",
                            "Cancel"
                        )
                    )
                    {
                        gs.enabled = false;
                        gs.enabled = true;
                    }
                }
            }
            GUILayout.EndHorizontal();

            HandleToolContextSwitch(wasToolActive, isToolActive, gs);
        }

        /// <param name="gs">Gaussian Splat Renderer</param>
        private void HandleToolContextSwitch(
            bool wasToolActive,
            bool isToolActive,
            GaussianSplatRenderer gs
        )
        {
            if (!wasToolActive && isToolActive)
            {
                ToolManager.SetActiveContext<GaussianToolContext>();
                if (Tools.current == Tool.View)
                    Tools.current = Tool.Move;
            }

            if (wasToolActive && !isToolActive)
            {
                ToolManager.SetActiveContext<GameObjectToolContext>();
            }

            if (isToolActive && gs.asset.chunkData != null)
            {
                EditorGUILayout.HelpBox(
                    "Splat move/rotate/scale tools need Very High splat quality preset",
                    MessageType.Warning
                );
            }
        }

        /// <param name="gs">Gaussian Splat Renderer</param>
        private void DrawCutoutControls(GaussianSplatRenderer gs)
        {
            EditorGUILayout.Space();
            GUILayout.BeginHorizontal();

            if (GUILayout.Button("Add Cutout"))
            {
                AddCutout(gs);
            }
            if (GUILayout.Button("Use All Cutouts"))
            {
                UseAllCutouts(gs);
            }
            if (GUILayout.Button("No Cutouts"))
            {
                ClearCutouts(gs);
            }
            GUILayout.EndHorizontal();
            EditorGUILayout.PropertyField(m_PropCutouts);
        }

        /// <param name="gs">Gaussian Splat Renderer</param>
        private void AddCutout(GaussianSplatRenderer gs)
        {
            GaussianCutout cutout = ObjectFactory
                .CreateGameObject("GSCutout", typeof(GaussianCutout))
                .GetComponent<GaussianCutout>();
            Transform cutoutTr = cutout.transform;
            cutoutTr.SetParent(gs.transform, false);
            cutoutTr.localScale = (gs.asset.boundsMax - gs.asset.boundsMin) * kCutoutDefaultScale;
            var cutouts = gs.Cutouts ?? Array.Empty<GaussianCutout>();
            ArrayUtility.Add(ref cutouts, cutout);
            gs.Cutouts = cutouts;
            gs.UpdateEditCountsAndBounds();
            EditorUtility.SetDirty(gs);
            Selection.activeGameObject = cutout.gameObject;
        }

        /// <param name="gs">Gaussian Splat Renderer</param>
        private void UseAllCutouts(GaussianSplatRenderer gs)
        {
            gs.Cutouts = FindObjectsByType<GaussianCutout>(FindObjectsSortMode.InstanceID);
            gs.UpdateEditCountsAndBounds();
            EditorUtility.SetDirty(gs);
        }

        /// <param name="gs">Gaussian Splat Renderer</param>
        private void ClearCutouts(GaussianSplatRenderer gs)
        {
            gs.Cutouts = Array.Empty<GaussianCutout>();
            gs.UpdateEditCountsAndBounds();
            EditorUtility.SetDirty(gs);
        }

        /// <param name="gs">Gaussian Splat Renderer</param>
        private void DrawExportControls(GaussianSplatRenderer gs)
        {
            var asset = gs.asset;
            EditorGUILayout.Space();
            bool isSortFree = asset != null && asset.isSortFree;
            using (new EditorGUI.DisabledScope(isSortFree))
            {
                EditorGUI.BeginChangeCheck();
                m_ExportBakeTransform = EditorGUILayout.Toggle(
                    "Export in world space",
                    m_ExportBakeTransform
                );
                if (EditorGUI.EndChangeCheck())
                {
                    EditorPrefs.SetBool(kPrefExportBake, m_ExportBakeTransform);
                }

                if (GUILayout.Button("Export PLY"))
                    ExportPlyFile(gs, m_ExportBakeTransform);
            }

            if (isSortFree)
            {
                EditorGUILayout.HelpBox(
                    "PLY Export is available only for Original 3DGS assets. "
                        + "Sort-Free GS opacity-SH data cannot be exported by this editor tool.",
                    MessageType.Info
                );
            }

            if (GUILayout.Button("Save Asset (.asset)"))
                SaveAssetToProject(gs);

            DrawQualityWarning(asset);
        }

        static void SaveAssetToProject(GaussianSplatRenderer gs)
        {
            if (gs == null || gs.asset == null)
                return;
            string path = EditorUtility.SaveFilePanelInProject(
                "Save Gaussian Splat Asset",
                $"{gs.asset.name}_baked",
                "asset",
                "Select where to save the asset (Assets or Other directory)"
            );
            if (string.IsNullOrEmpty(path))
                return;

            try
            {
                string folder = System.IO.Path.GetDirectoryName(path);
                string baseName = System.IO.Path.GetFileNameWithoutExtension(path);

                string posPath = $"{folder}/{baseName}_pos.bytes";
                string otherPath = $"{folder}/{baseName}_oth.bytes";
                string colorPath = $"{folder}/{baseName}_col.bytes";
                string shPath = $"{folder}/{baseName}_shs.bytes";
                string chunkPath = $"{folder}/{baseName}_chk.bytes";
                string opacityShPath = $"{folder}/{baseName}_osh.bytes";

                System.IO.File.WriteAllBytes(
                    posPath,
                    gs.asset.GetRawBytes(GaussianSplatAsset.DataKind.Position)
                );
                System.IO.File.WriteAllBytes(
                    otherPath,
                    gs.asset.GetRawBytes(GaussianSplatAsset.DataKind.Other)
                );
                System.IO.File.WriteAllBytes(colorPath, gs.asset.GetColorRawBytes());
                System.IO.File.WriteAllBytes(
                    shPath,
                    gs.asset.GetRawBytes(GaussianSplatAsset.DataKind.SH)
                );
                byte[] chunk = gs.asset.GetRawBytes(GaussianSplatAsset.DataKind.Chunk);
                bool hasChunk = chunk != null && chunk.Length > 0;
                if (hasChunk)
                    System.IO.File.WriteAllBytes(chunkPath, chunk);
                bool isSortFree = gs.asset.isSortFree;
                if (isSortFree)
                    System.IO.File.WriteAllBytes(
                        opacityShPath,
                        gs.asset.GetRawBytes(GaussianSplatAsset.DataKind.OpacitySH)
                    );

                AssetDatabase.Refresh();

                var newAsset = ScriptableObject.CreateInstance<GaussianSplatAsset>();
                newAsset.Initialize(
                    gs.asset.splatCount,
                    gs.asset.posFormat,
                    gs.asset.scaleFormat,
                    gs.asset.colorFormat,
                    gs.asset.shFormat,
                    gs.asset.boundsMin,
                    gs.asset.boundsMax,
                    null
                );

                newAsset.SetAssetFiles(
                    hasChunk ? AssetDatabase.LoadAssetAtPath<TextAsset>(chunkPath) : null,
                    AssetDatabase.LoadAssetAtPath<TextAsset>(posPath),
                    AssetDatabase.LoadAssetAtPath<TextAsset>(otherPath),
                    AssetDatabase.LoadAssetAtPath<TextAsset>(colorPath),
                    AssetDatabase.LoadAssetAtPath<TextAsset>(shPath)
                );
                if (isSortFree)
                {
                    newAsset.SetSortFreeData(
                        AssetDatabase.LoadAssetAtPath<TextAsset>(opacityShPath),
                        gs.asset.sortFreeSigma,
                        gs.asset.sortFreeBackgroundWeight
                    );
                }
                newAsset.SetDataHash(
                    new Hash128((uint)gs.asset.splatCount, (uint)newAsset.formatVersion, 0, 0)
                );

                AssetDatabase.CreateAsset(newAsset, path);
                AssetDatabase.SaveAssets();

                Debug.Log($"Saved Asset: {path} (splatCount={newAsset.splatCount})");
                EditorGUIUtility.PingObject(newAsset);
            }
            catch (System.Exception e)
            {
                Debug.LogError($"Failed to save asset: {e.Message}\n{e.StackTrace}");
            }
        }

        /// <param name="asset">Gaussian Splat Asset</param>
        private void DrawQualityWarning(GaussianSplatAsset asset)
        {
            if (
                asset.posFormat > GaussianSplatAsset.VectorFormat.Norm16
                || asset.scaleFormat > GaussianSplatAsset.VectorFormat.Norm16
                || asset.colorFormat > GaussianSplatAsset.ColorFormat.Float16x4
                || asset.shFormat > GaussianSplatAsset.SHFormat.Float16
            )
            {
                EditorGUILayout.HelpBox(
                    "It is recommended to use High or VeryHigh quality preset for editing splats, lower levels are lossy",
                    MessageType.Warning
                );
            }
        }

        /// <param name="gs">Gaussian Splat Renderer</param>
        private void DrawEditStats(GaussianSplatRenderer gs)
        {
            bool hasCutouts = gs.Cutouts != null && gs.Cutouts.Length != 0;
            bool modifiedOrHasCutouts = gs.editModified || hasCutouts;
            bool isToolActive = ToolManager.activeContextType == typeof(GaussianToolContext);
            bool displayEditStats = isToolActive || modifiedOrHasCutouts;

            EditorGUILayout.Space();
            EditorGUILayout.LabelField("Splats", $"{gs.splatCount:N0}");
            if (displayEditStats)
            {
                EditorGUILayout.LabelField("Cut", $"{gs.editCutSplats:N0}");
                EditorGUILayout.LabelField("Deleted", $"{gs.editDeletedSplats:N0}");
                EditorGUILayout.LabelField("Selected", $"{gs.editSelectedSplats:N0}");

                if (hasCutouts)
                {
                    UpdateEditStatsIfNeeded(gs);
                }
            }
        }

        /// <param name="gs">Gaussian Splat Renderer</param>
        private void UpdateEditStatsIfNeeded(GaussianSplatRenderer gs)
        {
            if (s_EditStatsUpdateCounter > kEditStatsUpdateInterval)
            {
                gs.UpdateEditCountsAndBounds();
                s_EditStatsUpdateCounter = 0;
            }
        }
        #endregion

        #region Utility Methods
        static void DrawSeparator()
        {
            EditorGUILayout.Space(12f, true);
            GUILayout.Box(
                GUIContent.none,
                "sv_iconselector_sep",
                GUILayout.Height(2),
                GUILayout.ExpandWidth(true)
            );
            EditorGUILayout.Space();
        }

        bool HasFrameBounds()
        {
            return true;
        }

        Bounds OnGetFrameBounds()
        {
            var gs = target as GaussianSplatRenderer;
            if (!gs || !gs.HasValidRenderSetup)
                return new Bounds(Vector3.zero, Vector3.one);

            Bounds bounds = default;
            bounds.SetMinMax(gs.asset.boundsMin, gs.asset.boundsMax);
            if (gs.editSelectedSplats > 0)
            {
                bounds = gs.editSelectedBounds;
            }
            bounds.extents *= kFrameBoundsShrinkRatio;
            return TransformBounds(gs.transform, bounds);
        }

        public static Bounds TransformBounds(Transform tr, Bounds bounds)
        {
            var center = tr.TransformPoint(bounds.center);

            var ext = bounds.extents;
            var axisX = tr.TransformVector(ext.x, 0, 0);
            var axisY = tr.TransformVector(0, ext.y, 0);
            var axisZ = tr.TransformVector(0, 0, ext.z);

            ext.x = Mathf.Abs(axisX.x) + Mathf.Abs(axisY.x) + Mathf.Abs(axisZ.x);
            ext.y = Mathf.Abs(axisX.y) + Mathf.Abs(axisY.y) + Mathf.Abs(axisZ.y);
            ext.z = Mathf.Abs(axisX.z) + Mathf.Abs(axisY.z) + Mathf.Abs(axisZ.z);

            return new Bounds { center = center, extents = ext };
        }
        #endregion

        #region PLY Export
        // Original 3DGS PLY binary layout: exactly 62 floats (248 bytes).
        // GaussianInputSplat also contains Sort-Free reader fields and must not be used here.
        private struct OriginalPlySplat
        {
            public Vector3 pos,
                nor,
                dc0;
            public Vector3 sh1,
                sh2,
                sh3,
                sh4,
                sh5,
                sh6,
                sh7,
                sh8,
                sh9,
                shA,
                shB,
                shC,
                shD,
                shE,
                shF;
            public float opacity;
            public Vector3 scale;
            public Quaternion rot;
        }

        /// <param name="gs">Gaussian Splat Renderer</param>
        static unsafe void ExportPlyFile(GaussianSplatRenderer gs, bool bakeTransform)
        {
            if (gs == null || gs.asset == null)
                return;

            if (gs.asset.isSortFree)
            {
                Debug.LogError(
                    "PLY Export is disabled for Sort-Free GS assets. "
                        + "This editor exporter supports Original 3DGS assets only.",
                    gs
                );
                return;
            }

            var path = EditorUtility.SaveFilePanel(
                "Export Gaussian Splat PLY file",
                "",
                $"{gs.asset.name}-edit.ply",
                "ply"
            );
            if (string.IsNullOrWhiteSpace(path))
                return;

            int kSplatSize = UnsafeUtility.SizeOf<OriginalPlySplat>();
            // if (kSplatSize != GaussianSplatRuntimeBuilder.VertexStride)
            //     throw new InvalidOperationException(
            //         $"Original PLY export stride must be {GaussianSplatRuntimeBuilder.VertexStride}, got {kSplatSize}."
            //     );
            using var gpuData = new GraphicsBuffer(
                GraphicsBuffer.Target.Structured,
                gs.splatCount,
                kSplatSize
            );

            if (!gs.EditExportData(gpuData, bakeTransform))
                return;

            var (data, deleted) = ExtractSplatData(gs, gpuData);
            int aliveCount = CountAliveSplats(data, deleted);

            WritePlyFile(path, data, deleted, aliveCount, kSplatSize);
            Debug.Log($"Exported PLY {path} with {aliveCount:N0} splats");
        }

        /// <param name="gs">Gaussian Splat Renderer</param>
        private static (OriginalPlySplat[] data, uint[] deleted) ExtractSplatData(
            GaussianSplatRenderer gs,
            GraphicsBuffer gpuData
        )
        {
            OriginalPlySplat[] data = new OriginalPlySplat[gpuData.count];
            gpuData.GetData(data);

            var gpuDeleted = gs.GpuEditDeleted;
            uint[] deleted = new uint[gpuDeleted.count];
            gpuDeleted.GetData(deleted);

            return (data, deleted);
        }

        private static int CountAliveSplats(OriginalPlySplat[] data, uint[] deleted)
        {
            int aliveCount = 0;
            for (int i = 0; i < data.Length; ++i)
            {
                int wordIdx = i >> 5;
                int bitIdx = i & 31;
                bool isDeleted = (deleted[wordIdx] & (1u << bitIdx)) != 0;
                bool isCutout = data[i].nor.sqrMagnitude > 0;
                if (!isDeleted && !isCutout)
                    ++aliveCount;
            }
            return aliveCount;
        }

        private static unsafe void WritePlyFile(
            string path,
            OriginalPlySplat[] data,
            uint[] deleted,
            int aliveCount,
            int kSplatSize
        )
        {
            using FileStream fs = new FileStream(path, FileMode.Create, FileAccess.Write);

            var header = GeneratePlyHeader(aliveCount);
            fs.Write(Encoding.UTF8.GetBytes(header));

            for (int i = 0; i < data.Length; ++i)
            {
                int wordIdx = i >> 5;
                int bitIdx = i & 31;
                bool isDeleted = (deleted[wordIdx] & (1u << bitIdx)) != 0;
                bool isCutout = data[i].nor.sqrMagnitude > 0;
                if (!isDeleted && !isCutout)
                {
                    var splat = data[i];
                    byte* ptr = (byte*)&splat;
                    fs.Write(new ReadOnlySpan<byte>(ptr, kSplatSize));
                }
            }
        }

        private static string GeneratePlyHeader(int aliveCount)
        {
            return $"ply\nformat binary_little_endian 1.0\nelement vertex {aliveCount}\nproperty float x\nproperty float y\nproperty float z\nproperty float nx\nproperty float ny\nproperty float nz\nproperty float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\nproperty float f_rest_0\nproperty float f_rest_1\nproperty float f_rest_2\nproperty float f_rest_3\nproperty float f_rest_4\nproperty float f_rest_5\nproperty float f_rest_6\nproperty float f_rest_7\nproperty float f_rest_8\nproperty float f_rest_9\nproperty float f_rest_10\nproperty float f_rest_11\nproperty float f_rest_12\nproperty float f_rest_13\nproperty float f_rest_14\nproperty float f_rest_15\nproperty float f_rest_16\nproperty float f_rest_17\nproperty float f_rest_18\nproperty float f_rest_19\nproperty float f_rest_20\nproperty float f_rest_21\nproperty float f_rest_22\nproperty float f_rest_23\nproperty float f_rest_24\nproperty float f_rest_25\nproperty float f_rest_26\nproperty float f_rest_27\nproperty float f_rest_28\nproperty float f_rest_29\nproperty float f_rest_30\nproperty float f_rest_31\nproperty float f_rest_32\nproperty float f_rest_33\nproperty float f_rest_34\nproperty float f_rest_35\nproperty float f_rest_36\nproperty float f_rest_37\nproperty float f_rest_38\nproperty float f_rest_39\nproperty float f_rest_40\nproperty float f_rest_41\nproperty float f_rest_42\nproperty float f_rest_43\nproperty float f_rest_44\nproperty float opacity\nproperty float scale_0\nproperty float scale_1\nproperty float scale_2\nproperty float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\nend_header\n";
        }
        #endregion
    }
}
