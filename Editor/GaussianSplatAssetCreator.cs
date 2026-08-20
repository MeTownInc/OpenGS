// SPDX-License-Identifier: MIT

using System;
using System.Collections.Generic;
using System.IO;
using GaussianSplatting.Editor.Utils;
using GaussianSplatting.Runtime;
using GaussianSplatting.Runtime.Utils;
using Unity.Burst;
using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
using Unity.Jobs;
using Unity.Mathematics;
using UnityEditor;
using UnityEngine;
using UnityEngine.Experimental.Rendering;
using InputSplatData = GaussianSplatting.Runtime.Utils.GaussianFileReader.GaussianInputSplat;

namespace GaussianSplatting.Editor
{
    [BurstCompile]
    public class GaussianSplatAssetCreator : EditorWindow
    {
        #region Constants
        private const string kProgressTitle = "Creating Gaussian Splat Asset";

        private const string kCamerasJson = "cameras.json";

        private const string kPrefQuality = "nesnausk.GaussianSplatting.CreatorQuality";

        private const string kPrefOutputFolder = "nesnausk.GaussianSplatting.CreatorOutputFolder";

        private const int kShDim = 15 * 3;

        private const int kBatchSize = 2048;

        private const float kSizeColWidth = 70;

        private const int kMortonBatchSize = 4096;

        private const int kLinearizeBatchSize = 4096;

        private const int kSHClusterBatchSize = 256;

        private const int kChunkBatchSize = 8;

        private const int kDataCreationBatchSize = 8192;

        private const int kColorDataBatchSize = 1;

        private const float kMortonScaler = (1 << 21) - 1;

        private const float kScaleTransformExponent = 1.0f / 8.0f;

        private const float kMinBoundsOffset = 1.0e-5f;

        private const int kBitShift16 = 16;

        private const int kBitShift8 = 8;

        private const int kBitShift32 = 32;

        private const int kDataAlignment = 8;
        #endregion

        #region Enums
        public enum DataQuality
        {
            VeryHigh,

            High,

            Medium,

            Low,

            VeryLow,

            Custom,
        }
        #endregion

        #region Serialized Fields
        private readonly FilePickerControl m_FilePicker = new();

        [SerializeField]
        private string m_InputFile;

        [SerializeField]
        private bool m_ImportCameras = true;

        [SerializeField]
        private string m_OutputFolder = "Assets/GaussianAssets";

        [SerializeField]
        private DataQuality m_Quality = DataQuality.Medium;

        [SerializeField]
        private GaussianSplatAsset.VectorFormat m_FormatPos;

        [SerializeField]
        private GaussianSplatAsset.VectorFormat m_FormatScale;

        [SerializeField]
        private GaussianSplatAsset.ColorFormat m_FormatColor;

        [SerializeField]
        private GaussianSplatAsset.SHFormat m_FormatSH;
        #endregion

        #region Private Fields
        private string m_ErrorMessage;

        private string m_PrevPlyPath;

        private int m_PrevVertexCount;

        private long m_PrevFileSize;
        #endregion

        #region Properties
        private bool isUsingChunks =>
            m_FormatPos != GaussianSplatAsset.VectorFormat.Float32
            || m_FormatScale != GaussianSplatAsset.VectorFormat.Float32
            || m_FormatColor != GaussianSplatAsset.ColorFormat.Float32x4
            || m_FormatSH != GaussianSplatAsset.SHFormat.Float32;
        #endregion

        #region Unity Lifecycle
        [MenuItem("Tools/Gaussian Splats/Create GaussianSplatAsset")]
        public static void Init()
        {
            var window = GetWindowWithRect<GaussianSplatAssetCreator>(
                new Rect(50, 50, 360, 340),
                false,
                "Gaussian Splat Creator",
                true
            );
            window.minSize = new Vector2(320, 320);
            window.maxSize = new Vector2(1500, 1500);
            window.Show();
        }

        private void Awake()
        {
            m_Quality = (DataQuality)EditorPrefs.GetInt(kPrefQuality, (int)DataQuality.Medium);
            m_OutputFolder = EditorPrefs.GetString(kPrefOutputFolder, "Assets/GaussianAssets");
        }

        private void OnEnable()
        {
            ApplyQualityLevel();
        }
        #endregion

        #region GUI Methods
        private void OnGUI()
        {
            DrawInputSection();
            DrawOutputSection();
            DrawQualitySection();
            DrawSizeInfoSection();
            DrawCreateButton();
            DrawErrorMessage();
        }

        private void DrawInputSection()
        {
            EditorGUILayout.Space();
            GUILayout.Label("Input data", EditorStyles.boldLabel);

            var rect = EditorGUILayout.GetControlRect(true);
            m_InputFile = m_FilePicker.PathFieldGUI(
                rect,
                new GUIContent("Input PLY File"),
                m_InputFile,
                "ply",
                "PointCloudFile"
            );
            m_ImportCameras = EditorGUILayout.Toggle("Import Cameras", m_ImportCameras);

            if (m_InputFile != m_PrevPlyPath && !string.IsNullOrWhiteSpace(m_InputFile))
            {
                try
                {
                    var metadata = GaussianFileReader.ReadMetadata(m_InputFile);
                    m_PrevVertexCount = metadata.SplatCount;
                    m_ErrorMessage = null;
                }
                catch (Exception ex)
                {
                    m_PrevVertexCount = 0;
                    m_ErrorMessage = $"Failed to read PLY header:\n{ex.Message}";
                }

                m_PrevFileSize = File.Exists(m_InputFile) ? new FileInfo(m_InputFile).Length : 0;

                m_PrevPlyPath = m_InputFile;
            }

            if (m_PrevVertexCount > 0)
                EditorGUILayout.LabelField(
                    "File Size",
                    $"{EditorUtility.FormatBytes(m_PrevFileSize)} - {m_PrevVertexCount:N0} splats"
                );
            else
                GUILayout.Space(EditorGUIUtility.singleLineHeight);
        }

        private void DrawOutputSection()
        {
            EditorGUILayout.Space();
            GUILayout.Label("Output", EditorStyles.boldLabel);

            var rect = EditorGUILayout.GetControlRect(true);
            string newOutputFolder = m_FilePicker.PathFieldGUI(
                rect,
                new GUIContent("Output Folder"),
                m_OutputFolder,
                null,
                "GaussianAssetOutputFolder"
            );
            if (newOutputFolder != m_OutputFolder)
            {
                m_OutputFolder = newOutputFolder;
                EditorPrefs.SetString(kPrefOutputFolder, m_OutputFolder);
            }
        }

        private void DrawQualitySection()
        {
            var newQuality = (DataQuality)EditorGUILayout.EnumPopup("Quality", m_Quality);
            if (newQuality != m_Quality)
            {
                m_Quality = newQuality;
                EditorPrefs.SetInt(kPrefQuality, (int)m_Quality);
                ApplyQualityLevel();
            }
        }

        private void DrawSizeInfoSection()
        {
            long sizePos = 0,
                sizeOther = 0,
                sizeCol = 0,
                sizeSHs = 0,
                totalSize = 0;
            if (m_PrevVertexCount > 0)
            {
                sizePos = GaussianSplatAsset.CalcPosDataSize(m_PrevVertexCount, m_FormatPos);
                sizeOther = GaussianSplatAsset.CalcOtherDataSize(m_PrevVertexCount, m_FormatScale);
                sizeCol = GaussianSplatAsset.CalcColorDataSize(m_PrevVertexCount, m_FormatColor);
                sizeSHs = GaussianSplatAsset.CalcSHDataSize(m_PrevVertexCount, m_FormatSH);
                long sizeChunk = isUsingChunks
                    ? GaussianSplatAsset.CalcChunkDataSize(m_PrevVertexCount)
                    : 0;
                totalSize = sizePos + sizeOther + sizeCol + sizeSHs + sizeChunk;
            }

            EditorGUI.BeginDisabledGroup(m_Quality != DataQuality.Custom);
            EditorGUI.indentLevel++;

            DrawVectorFormatSetting("Position", ref m_FormatPos, sizePos);
            DrawVectorFormatSetting("Scale", ref m_FormatScale, sizeOther);
            DrawColorFormatSetting("Color", ref m_FormatColor, sizeCol);
            DrawSHFormatSetting(sizeSHs);

            EditorGUI.indentLevel--;
            EditorGUI.EndDisabledGroup();

            if (totalSize > 0)
                EditorGUILayout.LabelField(
                    "Asset Size",
                    $"{EditorUtility.FormatBytes(totalSize)} - {(double)m_PrevFileSize / totalSize:F2}x smaller"
                );
            else
                GUILayout.Space(EditorGUIUtility.singleLineHeight);
        }

        private void DrawVectorFormatSetting(
            string label,
            ref GaussianSplatAsset.VectorFormat format,
            long size
        )
        {
            GUILayout.BeginHorizontal();
            format = (GaussianSplatAsset.VectorFormat)EditorGUILayout.EnumPopup(label, format);
            GUILayout.Label(
                size > 0 ? EditorUtility.FormatBytes(size) : string.Empty,
                GUILayout.Width(kSizeColWidth)
            );
            GUILayout.EndHorizontal();
        }

        private void DrawColorFormatSetting(
            string label,
            ref GaussianSplatAsset.ColorFormat format,
            long size
        )
        {
            GUILayout.BeginHorizontal();
            format = (GaussianSplatAsset.ColorFormat)EditorGUILayout.EnumPopup(label, format);
            GUILayout.Label(
                size > 0 ? EditorUtility.FormatBytes(size) : string.Empty,
                GUILayout.Width(kSizeColWidth)
            );
            GUILayout.EndHorizontal();
        }

        private void DrawSHFormatSetting(long size)
        {
            GUILayout.BeginHorizontal();
            m_FormatSH = (GaussianSplatAsset.SHFormat)EditorGUILayout.EnumPopup("SH", m_FormatSH);

            GUIContent shGC = new GUIContent();
            shGC.text = size > 0 ? EditorUtility.FormatBytes(size) : string.Empty;
            if (m_FormatSH >= GaussianSplatAsset.SHFormat.Cluster64k)
            {
                shGC.tooltip = "Note that SH clustering is not fast! (3-10 minutes for 6M splats)";
                shGC.image = EditorGUIUtility.IconContent("console.warnicon.sml").image;
            }
            GUILayout.Label(shGC, GUILayout.Width(kSizeColWidth));
            GUILayout.EndHorizontal();
        }

        private void DrawCreateButton()
        {
            EditorGUILayout.Space();
            GUILayout.BeginHorizontal();
            GUILayout.Space(30);
            if (GUILayout.Button("Create Asset"))
            {
                CreateAsset();
            }
            GUILayout.Space(30);
            GUILayout.EndHorizontal();
        }

        private void DrawErrorMessage()
        {
            if (!string.IsNullOrWhiteSpace(m_ErrorMessage))
            {
                EditorGUILayout.HelpBox(m_ErrorMessage, MessageType.Error);
            }
        }
        #endregion

        #region Quality Management
        private void ApplyQualityLevel()
        {
            switch (m_Quality)
            {
                case DataQuality.Custom:
                    break;

                case DataQuality.VeryLow:
                    m_FormatPos = GaussianSplatAsset.VectorFormat.Norm11;
                    m_FormatScale = GaussianSplatAsset.VectorFormat.Norm6;
                    m_FormatColor = GaussianSplatAsset.ColorFormat.BC7;
                    m_FormatSH = GaussianSplatAsset.SHFormat.Cluster4k;
                    break;

                case DataQuality.Low:
                    m_FormatPos = GaussianSplatAsset.VectorFormat.Norm11;
                    m_FormatScale = GaussianSplatAsset.VectorFormat.Norm6;
                    m_FormatColor = GaussianSplatAsset.ColorFormat.Norm8x4;
                    m_FormatSH = GaussianSplatAsset.SHFormat.Cluster16k;
                    break;

                case DataQuality.Medium:
                    m_FormatPos = GaussianSplatAsset.VectorFormat.Norm11;
                    m_FormatScale = GaussianSplatAsset.VectorFormat.Norm11;
                    m_FormatColor = GaussianSplatAsset.ColorFormat.Norm8x4;
                    m_FormatSH = GaussianSplatAsset.SHFormat.Norm6;
                    break;

                case DataQuality.High:
                    m_FormatPos = GaussianSplatAsset.VectorFormat.Norm16;
                    m_FormatScale = GaussianSplatAsset.VectorFormat.Norm16;
                    m_FormatColor = GaussianSplatAsset.ColorFormat.Float16x4;
                    m_FormatSH = GaussianSplatAsset.SHFormat.Norm11;
                    break;

                case DataQuality.VeryHigh:
                    m_FormatPos = GaussianSplatAsset.VectorFormat.Float32;
                    m_FormatScale = GaussianSplatAsset.VectorFormat.Float32;
                    m_FormatColor = GaussianSplatAsset.ColorFormat.Float32x4;
                    m_FormatSH = GaussianSplatAsset.SHFormat.Float32;
                    break;

                default:
                    throw new ArgumentOutOfRangeException(nameof(m_Quality), m_Quality, null);
            }
        }
        #endregion

        #region Utility Methods
        private static T CreateOrReplaceAsset<T>(T asset, string path)
            where T : UnityEngine.Object
        {
            T result = AssetDatabase.LoadAssetAtPath<T>(path);
            if (result == null)
            {
                AssetDatabase.CreateAsset(asset, path);
                result = asset;
            }
            else
            {
                if (typeof(Mesh).IsAssignableFrom(typeof(T)))
                {
                    (result as Mesh)?.Clear();
                }
                EditorUtility.CopySerialized(asset, result);
            }
            return result;
        }
        #endregion

        #region Asset Creation
        private unsafe void CreateAsset()
        {
            m_ErrorMessage = null;

            if (!ValidateInputs())
                return;

            Directory.CreateDirectory(m_OutputFolder);

            var (inputSplats, cameras, metadata) = LoadAndPreprocessData();
            if (!inputSplats.IsCreated || inputSplats.Length == 0)
            {
                EditorUtility.ClearProgressBar();
                return;
            }

            try
            {
                float sortFreeBackgroundWeight =
                    metadata.IsSortFree && metadata.HasInfo && inputSplats.Length > 0
                        ? inputSplats[0].sortFreeInfo
                        : 0.0f;
                float sortFreeSigma =
                    metadata.IsSortFree && metadata.HasInfo && inputSplats.Length > 1
                        ? inputSplats[1].sortFreeInfo
                        : 1.0f;

                var (boundsMin, boundsMax, splatSHIndices, clusteredSHs) = ProcessSplatData(
                    inputSplats
                );

                CreateAndSaveAsset(
                    inputSplats,
                    metadata,
                    sortFreeSigma,
                    sortFreeBackgroundWeight,
                    boundsMin,
                    boundsMax,
                    cameras,
                    splatSHIndices,
                    clusteredSHs
                );
            }
            finally
            {
                inputSplats.Dispose();
                EditorUtility.ClearProgressBar();
            }
        }

        private (
            NativeArray<InputSplatData> splats,
            GaussianSplatAsset.CameraInfo[] cameras,
            GaussianFileReader.GaussianPlyMetadata metadata
        ) LoadAndPreprocessData()
        {
            EditorUtility.DisplayProgressBar(kProgressTitle, "Reading data files", 0.0f);
            GaussianSplatAsset.CameraInfo[] cameras = LoadJsonCamerasFile(
                m_InputFile,
                m_ImportCameras
            );
            NativeArray<InputSplatData> inputSplats = LoadPLYSplatFile(
                m_InputFile,
                out GaussianFileReader.GaussianPlyMetadata metadata
            );
            return (inputSplats, cameras, metadata);
        }

        private unsafe (
            float3,
            float3,
            NativeArray<int>,
            NativeArray<GaussianSplatAsset.SHTableItemFloat16>
        ) ProcessSplatData(NativeArray<InputSplatData> inputSplats)
        {
            float3 boundsMin,
                boundsMax;
            CalculateBounds(inputSplats, out boundsMin, out boundsMax);

            EditorUtility.DisplayProgressBar(kProgressTitle, "Morton reordering", 0.05f);
            ReorderMorton(inputSplats, boundsMin, boundsMax);

            NativeArray<int> splatSHIndices = default;
            NativeArray<GaussianSplatAsset.SHTableItemFloat16> clusteredSHs = default;
            if (m_FormatSH >= GaussianSplatAsset.SHFormat.Cluster64k)
            {
                EditorUtility.DisplayProgressBar(kProgressTitle, "Cluster SHs", 0.2f);
                ClusterSHs(inputSplats, m_FormatSH, out clusteredSHs, out splatSHIndices);
            }

            return (boundsMin, boundsMax, splatSHIndices, clusteredSHs);
        }

        private unsafe void CreateAndSaveAsset(
            NativeArray<InputSplatData> inputSplats,
            GaussianFileReader.GaussianPlyMetadata metadata,
            float sortFreeSigma,
            float sortFreeBackgroundWeight,
            float3 boundsMin,
            float3 boundsMax,
            GaussianSplatAsset.CameraInfo[] cameras,
            NativeArray<int> splatSHIndices,
            NativeArray<GaussianSplatAsset.SHTableItemFloat16> clusteredSHs
        )
        {
            try
            {
                string baseName = Path.GetFileNameWithoutExtension(
                    FilePickerControl.PathToDisplayString(m_InputFile)
                );
                EditorUtility.DisplayProgressBar(kProgressTitle, "Creating data objects", 0.7f);
                GaussianSplatAsset asset = CreateGaussianSplatAsset(
                    inputSplats,
                    boundsMin,
                    boundsMax,
                    cameras,
                    baseName
                );

                var dataHash = new Hash128((uint)asset.splatCount, (uint)asset.formatVersion, 0, 0);
                string[] filePaths = GenerateFilePaths(baseName);

                LinearizeData(inputSplats);
                CreateDataFiles(
                    inputSplats,
                    metadata,
                    filePaths,
                    ref dataHash,
                    splatSHIndices,
                    clusteredSHs
                );
                asset.SetDataHash(dataHash);

                EditorUtility.DisplayProgressBar(kProgressTitle, "Initial texture import", 0.85f);
                AssetDatabase.Refresh(ImportAssetOptions.ForceUncompressedImport);

                EditorUtility.DisplayProgressBar(kProgressTitle, "Setup data onto asset", 0.95f);
                ConnectAssetFiles(
                    asset,
                    metadata,
                    sortFreeSigma,
                    sortFreeBackgroundWeight,
                    filePaths
                );

                var assetPath = $"{m_OutputFolder}/{baseName}.asset";
                var savedAsset = CreateOrReplaceAsset(asset, assetPath);

                EditorUtility.DisplayProgressBar(kProgressTitle, "Saving assets", 0.99f);
                AssetDatabase.SaveAssets();
                EditorUtility.ClearProgressBar();

                Selection.activeObject = savedAsset;
            }
            finally
            {
                if (splatSHIndices.IsCreated)
                    splatSHIndices.Dispose();
                if (clusteredSHs.IsCreated)
                    clusteredSHs.Dispose();
            }
        }

        private bool ValidateInputs()
        {
            if (string.IsNullOrWhiteSpace(m_InputFile))
            {
                m_ErrorMessage = "Please select an input PLY file to create Gaussian Splat asset";
                return false;
            }

            if (!File.Exists(m_InputFile))
            {
                m_ErrorMessage = $"Input PLY file not found: '{m_InputFile}'";
                return false;
            }

            if (string.IsNullOrWhiteSpace(m_OutputFolder) || !m_OutputFolder.StartsWith("Assets/"))
            {
                m_ErrorMessage =
                    $"Output folder must be within project directory (start with 'Assets/'), current: '{m_OutputFolder}'";
                return false;
            }

            return true;
        }

        private unsafe void CalculateBounds(
            NativeArray<InputSplatData> inputSplats,
            out float3 boundsMin,
            out float3 boundsMax
        )
        {
            boundsMin = default;
            boundsMax = default;

            fixed (float3* boundsMinPtr = &boundsMin)
            fixed (float3* boundsMaxPtr = &boundsMax)
            {
                var boundsJob = new CalcBoundsJob
                {
                    m_BoundsMin = boundsMinPtr,
                    m_BoundsMax = boundsMaxPtr,
                    m_SplatData = inputSplats,
                };
                boundsJob.Schedule().Complete();
            }
        }

        private GaussianSplatAsset CreateGaussianSplatAsset(
            NativeArray<InputSplatData> inputSplats,
            float3 boundsMin,
            float3 boundsMax,
            GaussianSplatAsset.CameraInfo[] cameras,
            string baseName
        )
        {
            GaussianSplatAsset asset = ScriptableObject.CreateInstance<GaussianSplatAsset>();
            asset.Initialize(
                inputSplats.Length,
                m_FormatPos,
                m_FormatScale,
                m_FormatColor,
                m_FormatSH,
                boundsMin,
                boundsMax,
                cameras
            );
            asset.name = baseName;
            return asset;
        }

        private string[] GenerateFilePaths(string baseName)
        {
            return new string[]
            {
                $"{m_OutputFolder}/{baseName}_chk.bytes",
                $"{m_OutputFolder}/{baseName}_pos.bytes",
                $"{m_OutputFolder}/{baseName}_oth.bytes",
                $"{m_OutputFolder}/{baseName}_col.bytes",
                $"{m_OutputFolder}/{baseName}_shs.bytes",
                $"{m_OutputFolder}/{baseName}_osh.bytes",
            };
        }

        private void CreateDataFiles(
            NativeArray<InputSplatData> inputSplats,
            GaussianFileReader.GaussianPlyMetadata metadata,
            string[] filePaths,
            ref Hash128 dataHash,
            NativeArray<int> splatSHIndices,
            NativeArray<GaussianSplatAsset.SHTableItemFloat16> clusteredSHs
        )
        {
            bool useChunks = isUsingChunks;
            if (useChunks)
                CreateChunkData(inputSplats, filePaths[0], ref dataHash);

            CreatePositionsData(inputSplats, filePaths[1], ref dataHash);
            CreateOtherData(inputSplats, filePaths[2], ref dataHash, splatSHIndices);
            CreateColorData(inputSplats, filePaths[3], ref dataHash);
            CreateSHData(inputSplats, filePaths[4], ref dataHash, clusteredSHs);

            if (metadata.IsSortFree)
                CreateOpacitySHData(inputSplats, filePaths[5], ref dataHash);
        }

        private void ConnectAssetFiles(
            GaussianSplatAsset asset,
            GaussianFileReader.GaussianPlyMetadata metadata,
            float sortFreeSigma,
            float sortFreeBackgroundWeight,
            string[] filePaths
        )
        {
            bool useChunks = isUsingChunks;
            asset.SetAssetFiles(
                useChunks ? AssetDatabase.LoadAssetAtPath<TextAsset>(filePaths[0]) : null,
                AssetDatabase.LoadAssetAtPath<TextAsset>(filePaths[1]),
                AssetDatabase.LoadAssetAtPath<TextAsset>(filePaths[2]),
                AssetDatabase.LoadAssetAtPath<TextAsset>(filePaths[3]),
                AssetDatabase.LoadAssetAtPath<TextAsset>(filePaths[4])
            );

            if (!metadata.IsSortFree)
                return;

            TextAsset opacitySHAsset = AssetDatabase.LoadAssetAtPath<TextAsset>(filePaths[5]);
            if (opacitySHAsset == null)
                throw new InvalidOperationException(
                    $"Failed to import Sort-Free opacity SH data: {filePaths[5]}"
                );

            asset.SetSortFreeData(opacitySHAsset, sortFreeSigma, sortFreeBackgroundWeight);
        }

        private struct OpacitySHData
        {
            public Vector4 sh0; // f_do_0, padding
            public Vector4 sh1; // f_ro_0 ~ 3
            public Vector4 sh2; // f_ro_4 ~ 7
            public Vector4 sh3; // f_ro_8 ~ 11
            public Vector4 sh4; // f_ro_12 ~ 14, padding
        }

        private void CreateOpacitySHData(
            NativeArray<InputSplatData> inputSplats,
            string filePath,
            ref Hash128 dataHash
        )
        {
            int stride = UnsafeUtility.SizeOf<OpacitySHData>();
            if (stride != GaussianSplatAsset.kOpacitySHDataStride)
            {
                throw new InvalidOperationException(
                    $"Unexpected opacity SH stride: expected {GaussianSplatAsset.kOpacitySHDataStride}, got {stride}."
                );
            }

            long expectedSize = (long)inputSplats.Length * stride;
            NativeArray<OpacitySHData> data = new NativeArray<OpacitySHData>(
                inputSplats.Length,
                Allocator.TempJob,
                NativeArrayOptions.UninitializedMemory
            );
            try
            {
                for (int i = 0; i < inputSplats.Length; ++i)
                {
                    InputSplatData splat = inputSplats[i];
                    data[i] = new OpacitySHData
                    {
                        sh0 = new Vector4(splat.opacitySH0, 0, 0, 0),
                        sh1 = splat.opacitySH1,
                        sh2 = splat.opacitySH2,
                        sh3 = splat.opacitySH3,
                        sh4 = new Vector4(
                            splat.opacitySH4.x,
                            splat.opacitySH4.y,
                            splat.opacitySH4.z,
                            0
                        ),
                    };
                }

                dataHash.Append(data);
                using var stream = new FileStream(filePath, FileMode.Create, FileAccess.Write);
                stream.Write(data.Reinterpret<byte>(stride));

                if (stream.Length != expectedSize)
                {
                    throw new InvalidOperationException(
                        $"Invalid generated opacity SH data size: expected {expectedSize} bytes, got {stream.Length} bytes."
                    );
                }
            }
            finally
            {
                data.Dispose();
            }
        }
        #endregion

        #region Data Loading
        private NativeArray<InputSplatData> LoadPLYSplatFile(
            string plyPath,
            out GaussianFileReader.GaussianPlyMetadata metadata
        )
        {
            metadata = default;
            try
            {
                NativeArray<InputSplatData> data = GaussianFileReader.ReadPly(
                    plyPath,
                    Allocator.Persistent,
                    out metadata
                );

                Debug.Log(
                    $"Loaded Gaussian PLY:\n"
                        + $"splats={metadata.SplatCount},\n"
                        + $"vertexStride={metadata.VertexStride},\n"
                        + $"colorSHDegree={metadata.ColorSHDegree},\n"
                        + $"sortFree={metadata.IsSortFree},\n"
                        + $"opacitySHDegree={metadata.OpacitySHDegree},\n"
                        + $"hasInfo={metadata.HasInfo}"
                );

                return data;
            }
            catch (Exception ex)
            {
                m_ErrorMessage = $"Failed to read Gaussian PLY file '{plyPath}':\n" + ex.Message;
                Debug.LogException(ex);
                return default;
            }
        }
        #endregion

        #region Job Structures
        [BurstCompile]
        private struct CalcBoundsJob : IJob
        {
            [NativeDisableUnsafePtrRestriction]
            public unsafe float3* m_BoundsMin;

            [NativeDisableUnsafePtrRestriction]
            public unsafe float3* m_BoundsMax;

            [ReadOnly]
            public NativeArray<InputSplatData> m_SplatData;

            public unsafe void Execute()
            {
                float3 boundsMin = float.PositiveInfinity;
                float3 boundsMax = float.NegativeInfinity;

                for (int i = 0; i < m_SplatData.Length; ++i)
                {
                    float3 pos = m_SplatData[i].pos;
                    boundsMin = math.min(boundsMin, pos);
                    boundsMax = math.max(boundsMax, pos);
                }

                *m_BoundsMin = boundsMin;
                *m_BoundsMax = boundsMax;
            }
        }
        #endregion

        #region Morton Reordering
        [BurstCompile]
        struct ReorderMortonJob : IJobParallelFor
        {
            const float kScaler = kMortonScaler;
            public float3 m_BoundsMin;
            public float3 m_InvBoundsSize;

            [ReadOnly]
            public NativeArray<InputSplatData> m_SplatData;
            public NativeArray<(ulong, int)> m_Order;

            public void Execute(int index)
            {
                float3 pos =
                    ((float3)m_SplatData[index].pos - m_BoundsMin) * m_InvBoundsSize * kScaler;
                uint3 ipos = (uint3)pos;
                ulong code = GaussianUtils.MortonEncode3(ipos);
                m_Order[index] = (code, index);
            }
        }

        struct OrderComparer : IComparer<(ulong, int)>
        {
            public int Compare((ulong, int) a, (ulong, int) b)
            {
                if (a.Item1 < b.Item1)
                    return -1;
                if (a.Item1 > b.Item1)
                    return +1;
                return a.Item2 - b.Item2;
            }
        }

        static void ReorderMorton(
            NativeArray<InputSplatData> splatData,
            float3 boundsMin,
            float3 boundsMax
        )
        {
            ReorderMortonJob order = new ReorderMortonJob
            {
                m_SplatData = splatData,
                m_BoundsMin = boundsMin,
                m_InvBoundsSize = 1.0f / (boundsMax - boundsMin),
                m_Order = new NativeArray<(ulong, int)>(splatData.Length, Allocator.TempJob),
            };
            order.Schedule(splatData.Length, kMortonBatchSize).Complete();
            order.m_Order.Sort(new OrderComparer());

            NativeArray<InputSplatData> copy = new(order.m_SplatData, Allocator.TempJob);
            for (int i = 0; i < copy.Length; ++i)
                order.m_SplatData[i] = copy[order.m_Order[i].Item2];
            copy.Dispose();

            order.m_Order.Dispose();
        }
        #endregion

        #region SH Clustering
        [BurstCompile]
        static unsafe void GatherSHs(int splatCount, InputSplatData* splatData, float* shData)
        {
            for (int i = 0; i < splatCount; ++i)
            {
                UnsafeUtility.MemCpy(shData, ((float*)splatData) + 9, 15 * 3 * sizeof(float));
                splatData++;
                shData += 15 * 3;
            }
        }

        [BurstCompile]
        struct ConvertSHClustersJob : IJobParallelFor
        {
            [ReadOnly]
            public NativeArray<float3> m_Input;
            public NativeArray<GaussianSplatAsset.SHTableItemFloat16> m_Output;

            public void Execute(int index)
            {
                var addr = index * 15;
                GaussianSplatAsset.SHTableItemFloat16 res;
                res.sh1 = new half3(m_Input[addr + 0]);
                res.sh2 = new half3(m_Input[addr + 1]);
                res.sh3 = new half3(m_Input[addr + 2]);
                res.sh4 = new half3(m_Input[addr + 3]);
                res.sh5 = new half3(m_Input[addr + 4]);
                res.sh6 = new half3(m_Input[addr + 5]);
                res.sh7 = new half3(m_Input[addr + 6]);
                res.sh8 = new half3(m_Input[addr + 7]);
                res.sh9 = new half3(m_Input[addr + 8]);
                res.shA = new half3(m_Input[addr + 9]);
                res.shB = new half3(m_Input[addr + 10]);
                res.shC = new half3(m_Input[addr + 11]);
                res.shD = new half3(m_Input[addr + 12]);
                res.shE = new half3(m_Input[addr + 13]);
                res.shF = new half3(m_Input[addr + 14]);
                res.shPadding = default;
                m_Output[index] = res;
            }
        }

        static bool ClusterSHProgress(float val)
        {
            EditorUtility.DisplayProgressBar(
                kProgressTitle,
                $"Cluster SHs ({val:P0})",
                0.2f + val * 0.5f
            );
            return true;
        }

        static unsafe void ClusterSHs(
            NativeArray<InputSplatData> splatData,
            GaussianSplatAsset.SHFormat format,
            out NativeArray<GaussianSplatAsset.SHTableItemFloat16> shs,
            out NativeArray<int> shIndices
        )
        {
            shs = default;
            shIndices = default;

            int shCount = GaussianSplatAsset.GetSHCount(format, splatData.Length);
            if (shCount >= splatData.Length) // no need to cluster, just use raw data
                return;

            const int kShDim = 15 * 3;
            const int kBatchSize = 2048;
            float passesOverData = format switch
            {
                GaussianSplatAsset.SHFormat.Cluster64k => 0.3f,
                GaussianSplatAsset.SHFormat.Cluster32k => 0.4f,
                GaussianSplatAsset.SHFormat.Cluster16k => 0.5f,
                GaussianSplatAsset.SHFormat.Cluster8k => 0.8f,
                GaussianSplatAsset.SHFormat.Cluster4k => 1.2f,
                _ => throw new ArgumentOutOfRangeException(nameof(format), format, null),
            };

            float t0 = Time.realtimeSinceStartup;
            NativeArray<float> shData = new(splatData.Length * kShDim, Allocator.Persistent);
            GatherSHs(
                splatData.Length,
                (InputSplatData*)splatData.GetUnsafeReadOnlyPtr(),
                (float*)shData.GetUnsafePtr()
            );

            NativeArray<float> shMeans = new(shCount * kShDim, Allocator.Persistent);
            shIndices = new(splatData.Length, Allocator.Persistent);

            KMeansClustering.Calculate(
                kShDim,
                shData,
                kBatchSize,
                passesOverData,
                ClusterSHProgress,
                shMeans,
                shIndices
            );
            shData.Dispose();

            shs = new NativeArray<GaussianSplatAsset.SHTableItemFloat16>(
                shCount,
                Allocator.Persistent
            );

            ConvertSHClustersJob job = new ConvertSHClustersJob
            {
                m_Input = shMeans.Reinterpret<float3>(4),
                m_Output = shs,
            };
            job.Schedule(shCount, kSHClusterBatchSize).Complete();
            shMeans.Dispose();
            float t1 = Time.realtimeSinceStartup;
            Debug.Log(
                $"GS: clustered {splatData.Length / 1000000.0:F2}M SHs into {shCount / 1024}K ({passesOverData:F1}pass/{kBatchSize}batch) in {t1 - t0:F0}s"
            );
        }
        #endregion

        #region Data Linearization
        [BurstCompile]
        struct LinearizeDataJob : IJobParallelFor
        {
            public NativeArray<InputSplatData> splatData;

            public void Execute(int index)
            {
                var splat = splatData[index];

                // rot
                var q = splat.rot;
                var qq = GaussianUtils.NormalizeSwizzleRotation(new float4(q.x, q.y, q.z, q.w));
                qq = GaussianUtils.PackSmallest3Rotation(qq);
                splat.rot = new Quaternion(qq.x, qq.y, qq.z, qq.w);

                // scale
                splat.scale = GaussianUtils.LinearScale(splat.scale);

                // color
                splat.dc0 = GaussianUtils.SH0ToColor(splat.dc0);
                splat.opacity = GaussianUtils.Sigmoid(splat.opacity);

                splatData[index] = splat;
            }
        }

        static void LinearizeData(NativeArray<InputSplatData> splatData)
        {
            LinearizeDataJob job = new LinearizeDataJob();
            job.splatData = splatData;
            job.Schedule(splatData.Length, kLinearizeBatchSize).Complete();
        }
        #endregion

        #region Chunk Data Processing
        [BurstCompile]
        struct CalcChunkDataJob : IJobParallelFor
        {
            [NativeDisableParallelForRestriction]
            public NativeArray<InputSplatData> splatData;
            public NativeArray<GaussianSplatAsset.ChunkInfo> chunks;

            public void Execute(int chunkIdx)
            {
                float3 chunkMinpos = float.PositiveInfinity;
                float3 chunkMinscl = float.PositiveInfinity;
                float4 chunkMincol = float.PositiveInfinity;
                float3 chunkMinshs = float.PositiveInfinity;
                float3 chunkMaxpos = float.NegativeInfinity;
                float3 chunkMaxscl = float.NegativeInfinity;
                float4 chunkMaxcol = float.NegativeInfinity;
                float3 chunkMaxshs = float.NegativeInfinity;

                int splatBegin = math.min(
                    chunkIdx * GaussianSplatAsset.kChunkSize,
                    splatData.Length
                );
                int splatEnd = math.min(
                    (chunkIdx + 1) * GaussianSplatAsset.kChunkSize,
                    splatData.Length
                );

                // calculate data bounds inside the chunk
                for (int i = splatBegin; i < splatEnd; ++i)
                {
                    InputSplatData s = splatData[i];

                    // transform scale to be more uniformly distributed
                    s.scale = math.pow(s.scale, kScaleTransformExponent);
                    // transform opacity to be more unformly distributed
                    s.opacity = GaussianUtils.SquareCentered01(s.opacity);
                    splatData[i] = s;

                    chunkMinpos = math.min(chunkMinpos, s.pos);
                    chunkMinscl = math.min(chunkMinscl, s.scale);
                    chunkMincol = math.min(chunkMincol, new float4(s.dc0, s.opacity));
                    chunkMinshs = math.min(chunkMinshs, s.sh1);
                    chunkMinshs = math.min(chunkMinshs, s.sh2);
                    chunkMinshs = math.min(chunkMinshs, s.sh3);
                    chunkMinshs = math.min(chunkMinshs, s.sh4);
                    chunkMinshs = math.min(chunkMinshs, s.sh5);
                    chunkMinshs = math.min(chunkMinshs, s.sh6);
                    chunkMinshs = math.min(chunkMinshs, s.sh7);
                    chunkMinshs = math.min(chunkMinshs, s.sh8);
                    chunkMinshs = math.min(chunkMinshs, s.sh9);
                    chunkMinshs = math.min(chunkMinshs, s.shA);
                    chunkMinshs = math.min(chunkMinshs, s.shB);
                    chunkMinshs = math.min(chunkMinshs, s.shC);
                    chunkMinshs = math.min(chunkMinshs, s.shD);
                    chunkMinshs = math.min(chunkMinshs, s.shE);
                    chunkMinshs = math.min(chunkMinshs, s.shF);

                    chunkMaxpos = math.max(chunkMaxpos, s.pos);
                    chunkMaxscl = math.max(chunkMaxscl, s.scale);
                    chunkMaxcol = math.max(chunkMaxcol, new float4(s.dc0, s.opacity));
                    chunkMaxshs = math.max(chunkMaxshs, s.sh1);
                    chunkMaxshs = math.max(chunkMaxshs, s.sh2);
                    chunkMaxshs = math.max(chunkMaxshs, s.sh3);
                    chunkMaxshs = math.max(chunkMaxshs, s.sh4);
                    chunkMaxshs = math.max(chunkMaxshs, s.sh5);
                    chunkMaxshs = math.max(chunkMaxshs, s.sh6);
                    chunkMaxshs = math.max(chunkMaxshs, s.sh7);
                    chunkMaxshs = math.max(chunkMaxshs, s.sh8);
                    chunkMaxshs = math.max(chunkMaxshs, s.sh9);
                    chunkMaxshs = math.max(chunkMaxshs, s.shA);
                    chunkMaxshs = math.max(chunkMaxshs, s.shB);
                    chunkMaxshs = math.max(chunkMaxshs, s.shC);
                    chunkMaxshs = math.max(chunkMaxshs, s.shD);
                    chunkMaxshs = math.max(chunkMaxshs, s.shE);
                    chunkMaxshs = math.max(chunkMaxshs, s.shF);
                }

                // make sure bounds are not zero
                chunkMaxpos = math.max(chunkMaxpos, chunkMinpos + kMinBoundsOffset);
                chunkMaxscl = math.max(chunkMaxscl, chunkMinscl + kMinBoundsOffset);
                chunkMaxcol = math.max(chunkMaxcol, chunkMincol + kMinBoundsOffset);
                chunkMaxshs = math.max(chunkMaxshs, chunkMinshs + kMinBoundsOffset);

                // store chunk info
                GaussianSplatAsset.ChunkInfo info = default;
                info.posX = new float2(chunkMinpos.x, chunkMaxpos.x);
                info.posY = new float2(chunkMinpos.y, chunkMaxpos.y);
                info.posZ = new float2(chunkMinpos.z, chunkMaxpos.z);
                info.sclX =
                    math.f32tof16(chunkMinscl.x) | (math.f32tof16(chunkMaxscl.x) << kBitShift16);
                info.sclY =
                    math.f32tof16(chunkMinscl.y) | (math.f32tof16(chunkMaxscl.y) << kBitShift16);
                info.sclZ =
                    math.f32tof16(chunkMinscl.z) | (math.f32tof16(chunkMaxscl.z) << kBitShift16);
                info.colR =
                    math.f32tof16(chunkMincol.x) | (math.f32tof16(chunkMaxcol.x) << kBitShift16);
                info.colG =
                    math.f32tof16(chunkMincol.y) | (math.f32tof16(chunkMaxcol.y) << kBitShift16);
                info.colB =
                    math.f32tof16(chunkMincol.z) | (math.f32tof16(chunkMaxcol.z) << kBitShift16);
                info.colA =
                    math.f32tof16(chunkMincol.w) | (math.f32tof16(chunkMaxcol.w) << kBitShift16);
                info.shR =
                    math.f32tof16(chunkMinshs.x) | (math.f32tof16(chunkMaxshs.x) << kBitShift16);
                info.shG =
                    math.f32tof16(chunkMinshs.y) | (math.f32tof16(chunkMaxshs.y) << kBitShift16);
                info.shB =
                    math.f32tof16(chunkMinshs.z) | (math.f32tof16(chunkMaxshs.z) << kBitShift16);
                chunks[chunkIdx] = info;

                // adjust data to be 0..1 within chunk bounds
                for (int i = splatBegin; i < splatEnd; ++i)
                {
                    InputSplatData s = splatData[i];
                    s.pos = ((float3)s.pos - chunkMinpos) / (chunkMaxpos - chunkMinpos);
                    s.scale = ((float3)s.scale - chunkMinscl) / (chunkMaxscl - chunkMinscl);
                    s.dc0 = ((float3)s.dc0 - chunkMincol.xyz) / (chunkMaxcol.xyz - chunkMincol.xyz);
                    s.opacity = (s.opacity - chunkMincol.w) / (chunkMaxcol.w - chunkMincol.w);
                    s.sh1 = ((float3)s.sh1 - chunkMinshs) / (chunkMaxshs - chunkMinshs);
                    s.sh2 = ((float3)s.sh2 - chunkMinshs) / (chunkMaxshs - chunkMinshs);
                    s.sh3 = ((float3)s.sh3 - chunkMinshs) / (chunkMaxshs - chunkMinshs);
                    s.sh4 = ((float3)s.sh4 - chunkMinshs) / (chunkMaxshs - chunkMinshs);
                    s.sh5 = ((float3)s.sh5 - chunkMinshs) / (chunkMaxshs - chunkMinshs);
                    s.sh6 = ((float3)s.sh6 - chunkMinshs) / (chunkMaxshs - chunkMinshs);
                    s.sh7 = ((float3)s.sh7 - chunkMinshs) / (chunkMaxshs - chunkMinshs);
                    s.sh8 = ((float3)s.sh8 - chunkMinshs) / (chunkMaxshs - chunkMinshs);
                    s.sh9 = ((float3)s.sh9 - chunkMinshs) / (chunkMaxshs - chunkMinshs);
                    s.shA = ((float3)s.shA - chunkMinshs) / (chunkMaxshs - chunkMinshs);
                    s.shB = ((float3)s.shB - chunkMinshs) / (chunkMaxshs - chunkMinshs);
                    s.shC = ((float3)s.shC - chunkMinshs) / (chunkMaxshs - chunkMinshs);
                    s.shD = ((float3)s.shD - chunkMinshs) / (chunkMaxshs - chunkMinshs);
                    s.shE = ((float3)s.shE - chunkMinshs) / (chunkMaxshs - chunkMinshs);
                    s.shF = ((float3)s.shF - chunkMinshs) / (chunkMaxshs - chunkMinshs);
                    splatData[i] = s;
                }
            }
        }

        static void CreateChunkData(
            NativeArray<InputSplatData> splatData,
            string filePath,
            ref Hash128 dataHash
        )
        {
            int chunkCount =
                (splatData.Length + GaussianSplatAsset.kChunkSize - 1)
                / GaussianSplatAsset.kChunkSize;
            CalcChunkDataJob job = new CalcChunkDataJob
            {
                splatData = splatData,
                chunks = new(chunkCount, Allocator.TempJob),
            };

            job.Schedule(chunkCount, kChunkBatchSize).Complete();

            dataHash.Append(ref job.chunks);

            using var fs = new FileStream(filePath, FileMode.Create, FileAccess.Write);
            fs.Write(
                job.chunks.Reinterpret<byte>(UnsafeUtility.SizeOf<GaussianSplatAsset.ChunkInfo>())
            );

            job.chunks.Dispose();
        }
        #endregion

        #region Color Data Processing
        [BurstCompile]
        struct ConvertColorJob : IJobParallelFor
        {
            public int width,
                height;

            [ReadOnly]
            public NativeArray<float4> inputData;

            [NativeDisableParallelForRestriction]
            public NativeArray<byte> outputData;
            public GaussianSplatAsset.ColorFormat format;
            public int formatBytesPerPixel;

            public unsafe void Execute(int y)
            {
                int srcIdx = y * width;
                byte* dstPtr = (byte*)outputData.GetUnsafePtr() + y * width * formatBytesPerPixel;
                for (int x = 0; x < width; ++x)
                {
                    float4 pix = inputData[srcIdx];

                    switch (format)
                    {
                        case GaussianSplatAsset.ColorFormat.Float32x4:
                            {
                                *(float4*)dstPtr = pix;
                            }
                            break;
                        case GaussianSplatAsset.ColorFormat.Float16x4:
                            {
                                half4 enc = new half4(pix);
                                *(half4*)dstPtr = enc;
                            }
                            break;
                        case GaussianSplatAsset.ColorFormat.Norm8x4:
                            {
                                pix = math.saturate(pix);
                                uint enc =
                                    (uint)(pix.x * 255.5f)
                                    | ((uint)(pix.y * 255.5f) << 8)
                                    | ((uint)(pix.z * 255.5f) << 16)
                                    | ((uint)(pix.w * 255.5f) << 24);
                                *(uint*)dstPtr = enc;
                            }
                            break;
                    }

                    srcIdx++;
                    dstPtr += formatBytesPerPixel;
                }
            }
        }

        #region Encoding Utilities
        static ulong EncodeFloat3ToNorm16(float3 v)
        {
            return (ulong)(v.x * 65535.5f)
                | ((ulong)(v.y * 65535.5f) << 16)
                | ((ulong)(v.z * 65535.5f) << 32);
        }

        static uint EncodeFloat3ToNorm11(float3 v)
        {
            return (uint)(v.x * 2047.5f)
                | ((uint)(v.y * 1023.5f) << 11)
                | ((uint)(v.z * 2047.5f) << 21);
        }

        static ushort EncodeFloat3ToNorm655(float3 v)
        {
            return (ushort)(
                (uint)(v.x * 63.5f) | ((uint)(v.y * 31.5f) << 6) | ((uint)(v.z * 31.5f) << 11)
            );
        }

        static ushort EncodeFloat3ToNorm565(float3 v)
        {
            return (ushort)(
                (uint)(v.x * 31.5f) | ((uint)(v.y * 63.5f) << 5) | ((uint)(v.z * 31.5f) << 11)
            );
        }

        static uint EncodeQuatToNorm10(float4 v)
        {
            return (uint)(v.x * 1023.5f)
                | ((uint)(v.y * 1023.5f) << 10)
                | ((uint)(v.z * 1023.5f) << 20)
                | ((uint)(v.w * 3.5f) << 30);
        }
        #endregion

        static unsafe void EmitEncodedVector(
            float3 v,
            byte* outputPtr,
            GaussianSplatAsset.VectorFormat format
        )
        {
            switch (format)
            {
                case GaussianSplatAsset.VectorFormat.Float32:
                    {
                        *(float*)outputPtr = v.x;
                        *(float*)(outputPtr + 4) = v.y;
                        *(float*)(outputPtr + 8) = v.z;
                    }
                    break;
                case GaussianSplatAsset.VectorFormat.Norm16:
                    {
                        ulong enc = EncodeFloat3ToNorm16(math.saturate(v));
                        *(uint*)outputPtr = (uint)enc;
                        *(ushort*)(outputPtr + 4) = (ushort)(enc >> 32);
                    }
                    break;
                case GaussianSplatAsset.VectorFormat.Norm11:
                    {
                        uint enc = EncodeFloat3ToNorm11(math.saturate(v));
                        *(uint*)outputPtr = enc;
                    }
                    break;
                case GaussianSplatAsset.VectorFormat.Norm6:
                    {
                        ushort enc = EncodeFloat3ToNorm655(math.saturate(v));
                        *(ushort*)outputPtr = enc;
                    }
                    break;
            }
        }
        #endregion

        #region Data Creation Jobs
        [BurstCompile]
        struct CreatePositionsDataJob : IJobParallelFor
        {
            [ReadOnly]
            public NativeArray<InputSplatData> m_Input;
            public GaussianSplatAsset.VectorFormat m_Format;
            public int m_FormatSize;

            [NativeDisableParallelForRestriction]
            public NativeArray<byte> m_Output;

            public unsafe void Execute(int index)
            {
                byte* outputPtr = (byte*)m_Output.GetUnsafePtr() + index * m_FormatSize;
                EmitEncodedVector(m_Input[index].pos, outputPtr, m_Format);
            }
        }

        [BurstCompile]
        struct CreateOtherDataJob : IJobParallelFor
        {
            [ReadOnly]
            public NativeArray<InputSplatData> m_Input;

            [NativeDisableContainerSafetyRestriction]
            [ReadOnly]
            public NativeArray<int> m_SplatSHIndices;
            public GaussianSplatAsset.VectorFormat m_ScaleFormat;
            public int m_FormatSize;

            [NativeDisableParallelForRestriction]
            public NativeArray<byte> m_Output;

            public unsafe void Execute(int index)
            {
                byte* outputPtr = (byte*)m_Output.GetUnsafePtr() + index * m_FormatSize;

                // rotation: 4 bytes
                {
                    Quaternion rotQ = m_Input[index].rot;
                    float4 rot = new float4(rotQ.x, rotQ.y, rotQ.z, rotQ.w);
                    uint enc = EncodeQuatToNorm10(rot);
                    *(uint*)outputPtr = enc;
                    outputPtr += 4;
                }

                // scale: 6, 4 or 2 bytes
                EmitEncodedVector(m_Input[index].scale, outputPtr, m_ScaleFormat);
                outputPtr += GaussianSplatAsset.GetVectorSize(m_ScaleFormat);

                // SH index
                if (m_SplatSHIndices.IsCreated)
                    *(ushort*)outputPtr = (ushort)m_SplatSHIndices[index];
            }
        }

        static int NextMultipleOf(int size, int multipleOf)
        {
            return (size + multipleOf - 1) / multipleOf * multipleOf;
        }

        void CreatePositionsData(
            NativeArray<InputSplatData> inputSplats,
            string filePath,
            ref Hash128 dataHash
        )
        {
            int dataLen = inputSplats.Length * GaussianSplatAsset.GetVectorSize(m_FormatPos);
            dataLen = NextMultipleOf(dataLen, kDataAlignment); // serialized as ulong
            NativeArray<byte> data = new(dataLen, Allocator.TempJob);

            CreatePositionsDataJob job = new CreatePositionsDataJob
            {
                m_Input = inputSplats,
                m_Format = m_FormatPos,
                m_FormatSize = GaussianSplatAsset.GetVectorSize(m_FormatPos),
                m_Output = data,
            };
            job.Schedule(inputSplats.Length, kDataCreationBatchSize).Complete();

            dataHash.Append(data);

            using var fs = new FileStream(filePath, FileMode.Create, FileAccess.Write);
            fs.Write(data);

            data.Dispose();
        }

        void CreateOtherData(
            NativeArray<InputSplatData> inputSplats,
            string filePath,
            ref Hash128 dataHash,
            NativeArray<int> splatSHIndices
        )
        {
            int formatSize = GaussianSplatAsset.GetOtherSizeNoSHIndex(m_FormatScale);
            if (splatSHIndices.IsCreated)
                formatSize += 2;
            int dataLen = inputSplats.Length * formatSize;

            dataLen = NextMultipleOf(dataLen, kDataAlignment); // serialized as ulong
            NativeArray<byte> data = new(dataLen, Allocator.TempJob);

            CreateOtherDataJob job = new CreateOtherDataJob
            {
                m_Input = inputSplats,
                m_SplatSHIndices = splatSHIndices,
                m_ScaleFormat = m_FormatScale,
                m_FormatSize = formatSize,
                m_Output = data,
            };
            job.Schedule(inputSplats.Length, kDataCreationBatchSize).Complete();

            dataHash.Append(data);

            using var fs = new FileStream(filePath, FileMode.Create, FileAccess.Write);
            fs.Write(data);

            data.Dispose();
        }

        static int SplatIndexToTextureIndex(uint idx)
        {
            uint2 xy = GaussianUtils.DecodeMorton2D_16x16(idx);
            uint width = GaussianSplatAsset.kTextureWidth / 16;
            idx >>= 8;
            uint x = (idx % width) * 16 + xy.x;
            uint y = (idx / width) * 16 + xy.y;
            return (int)(y * GaussianSplatAsset.kTextureWidth + x);
        }

        [BurstCompile]
        struct CreateColorDataJob : IJobParallelFor
        {
            [ReadOnly]
            public NativeArray<InputSplatData> m_Input;

            [NativeDisableParallelForRestriction]
            public NativeArray<float4> m_Output;

            public void Execute(int index)
            {
                var splat = m_Input[index];
                int i = SplatIndexToTextureIndex((uint)index);
                m_Output[i] = new float4(splat.dc0.x, splat.dc0.y, splat.dc0.z, splat.opacity);
            }
        }

        void CreateColorData(
            NativeArray<InputSplatData> inputSplats,
            string filePath,
            ref Hash128 dataHash
        )
        {
            var (width, height) = GaussianSplatAsset.CalcTextureSize(inputSplats.Length);
            NativeArray<float4> data = new(width * height, Allocator.TempJob);

            CreateColorDataJob job = new CreateColorDataJob();
            job.m_Input = inputSplats;
            job.m_Output = data;
            job.Schedule(inputSplats.Length, kDataCreationBatchSize).Complete();

            dataHash.Append(data);
            dataHash.Append((int)m_FormatColor);

            GraphicsFormat gfxFormat = GaussianSplatAsset.ColorFormatToGraphics(m_FormatColor);
            int dstSize = (int)GraphicsFormatUtility.ComputeMipmapSize(width, height, gfxFormat);

            if (GraphicsFormatUtility.IsCompressedFormat(gfxFormat))
            {
                Texture2D tex = new Texture2D(
                    width,
                    height,
                    GraphicsFormat.R32G32B32A32_SFloat,
                    TextureCreationFlags.DontInitializePixels
                        | TextureCreationFlags.DontUploadUponCreate
                );
                tex.SetPixelData(data, 0);
                EditorUtility.CompressTexture(
                    tex,
                    GraphicsFormatUtility.GetTextureFormat(gfxFormat),
                    100
                );
                NativeArray<byte> cmpData = tex.GetPixelData<byte>(0);
                using var fs = new FileStream(filePath, FileMode.Create, FileAccess.Write);
                fs.Write(cmpData);

                DestroyImmediate(tex);
            }
            else
            {
                ConvertColorJob jobConvert = new ConvertColorJob
                {
                    width = width,
                    height = height,
                    inputData = data,
                    format = m_FormatColor,
                    outputData = new NativeArray<byte>(dstSize, Allocator.TempJob),
                    formatBytesPerPixel = dstSize / width / height,
                };
                jobConvert.Schedule(height, kColorDataBatchSize).Complete();
                using var fs = new FileStream(filePath, FileMode.Create, FileAccess.Write);
                fs.Write(jobConvert.outputData);
                jobConvert.outputData.Dispose();
            }

            data.Dispose();
        }

        [BurstCompile]
        struct CreateSHDataJob : IJobParallelFor
        {
            [ReadOnly]
            public NativeArray<InputSplatData> m_Input;
            public GaussianSplatAsset.SHFormat m_Format;
            public NativeArray<byte> m_Output;

            public unsafe void Execute(int index)
            {
                var splat = m_Input[index];

                switch (m_Format)
                {
                    case GaussianSplatAsset.SHFormat.Float32:
                        {
                            GaussianSplatAsset.SHTableItemFloat32 res;
                            res.sh1 = splat.sh1;
                            res.sh2 = splat.sh2;
                            res.sh3 = splat.sh3;
                            res.sh4 = splat.sh4;
                            res.sh5 = splat.sh5;
                            res.sh6 = splat.sh6;
                            res.sh7 = splat.sh7;
                            res.sh8 = splat.sh8;
                            res.sh9 = splat.sh9;
                            res.shA = splat.shA;
                            res.shB = splat.shB;
                            res.shC = splat.shC;
                            res.shD = splat.shD;
                            res.shE = splat.shE;
                            res.shF = splat.shF;
                            res.shPadding = default;
                            ((GaussianSplatAsset.SHTableItemFloat32*)m_Output.GetUnsafePtr())[
                                index
                            ] = res;
                        }
                        break;
                    case GaussianSplatAsset.SHFormat.Float16:
                        {
                            GaussianSplatAsset.SHTableItemFloat16 res;
                            res.sh1 = new half3(splat.sh1);
                            res.sh2 = new half3(splat.sh2);
                            res.sh3 = new half3(splat.sh3);
                            res.sh4 = new half3(splat.sh4);
                            res.sh5 = new half3(splat.sh5);
                            res.sh6 = new half3(splat.sh6);
                            res.sh7 = new half3(splat.sh7);
                            res.sh8 = new half3(splat.sh8);
                            res.sh9 = new half3(splat.sh9);
                            res.shA = new half3(splat.shA);
                            res.shB = new half3(splat.shB);
                            res.shC = new half3(splat.shC);
                            res.shD = new half3(splat.shD);
                            res.shE = new half3(splat.shE);
                            res.shF = new half3(splat.shF);
                            res.shPadding = default;
                            ((GaussianSplatAsset.SHTableItemFloat16*)m_Output.GetUnsafePtr())[
                                index
                            ] = res;
                        }
                        break;
                    case GaussianSplatAsset.SHFormat.Norm11:
                        {
                            GaussianSplatAsset.SHTableItemNorm11 res;
                            res.sh1 = EncodeFloat3ToNorm11(splat.sh1);
                            res.sh2 = EncodeFloat3ToNorm11(splat.sh2);
                            res.sh3 = EncodeFloat3ToNorm11(splat.sh3);
                            res.sh4 = EncodeFloat3ToNorm11(splat.sh4);
                            res.sh5 = EncodeFloat3ToNorm11(splat.sh5);
                            res.sh6 = EncodeFloat3ToNorm11(splat.sh6);
                            res.sh7 = EncodeFloat3ToNorm11(splat.sh7);
                            res.sh8 = EncodeFloat3ToNorm11(splat.sh8);
                            res.sh9 = EncodeFloat3ToNorm11(splat.sh9);
                            res.shA = EncodeFloat3ToNorm11(splat.shA);
                            res.shB = EncodeFloat3ToNorm11(splat.shB);
                            res.shC = EncodeFloat3ToNorm11(splat.shC);
                            res.shD = EncodeFloat3ToNorm11(splat.shD);
                            res.shE = EncodeFloat3ToNorm11(splat.shE);
                            res.shF = EncodeFloat3ToNorm11(splat.shF);
                            ((GaussianSplatAsset.SHTableItemNorm11*)m_Output.GetUnsafePtr())[
                                index
                            ] = res;
                        }
                        break;
                    case GaussianSplatAsset.SHFormat.Norm6:
                        {
                            GaussianSplatAsset.SHTableItemNorm6 res;
                            res.sh1 = EncodeFloat3ToNorm565(splat.sh1);
                            res.sh2 = EncodeFloat3ToNorm565(splat.sh2);
                            res.sh3 = EncodeFloat3ToNorm565(splat.sh3);
                            res.sh4 = EncodeFloat3ToNorm565(splat.sh4);
                            res.sh5 = EncodeFloat3ToNorm565(splat.sh5);
                            res.sh6 = EncodeFloat3ToNorm565(splat.sh6);
                            res.sh7 = EncodeFloat3ToNorm565(splat.sh7);
                            res.sh8 = EncodeFloat3ToNorm565(splat.sh8);
                            res.sh9 = EncodeFloat3ToNorm565(splat.sh9);
                            res.shA = EncodeFloat3ToNorm565(splat.shA);
                            res.shB = EncodeFloat3ToNorm565(splat.shB);
                            res.shC = EncodeFloat3ToNorm565(splat.shC);
                            res.shD = EncodeFloat3ToNorm565(splat.shD);
                            res.shE = EncodeFloat3ToNorm565(splat.shE);
                            res.shF = EncodeFloat3ToNorm565(splat.shF);
                            res.shPadding = default;
                            ((GaussianSplatAsset.SHTableItemNorm6*)m_Output.GetUnsafePtr())[index] =
                                res;
                        }
                        break;
                    default:
                        break;
                }
            }
        }

        static void EmitSimpleDataFile<T>(
            NativeArray<T> data,
            string filePath,
            ref Hash128 dataHash
        )
            where T : unmanaged
        {
            dataHash.Append(data);
            using var fs = new FileStream(filePath, FileMode.Create, FileAccess.Write);
            fs.Write(data.Reinterpret<byte>(UnsafeUtility.SizeOf<T>()));
        }

        void CreateSHData(
            NativeArray<InputSplatData> inputSplats,
            string filePath,
            ref Hash128 dataHash,
            NativeArray<GaussianSplatAsset.SHTableItemFloat16> clusteredSHs
        )
        {
            if (clusteredSHs.IsCreated)
            {
                EmitSimpleDataFile(clusteredSHs, filePath, ref dataHash);
            }
            else
            {
                int dataLen = (int)
                    GaussianSplatAsset.CalcSHDataSize(inputSplats.Length, m_FormatSH);
                NativeArray<byte> data = new(dataLen, Allocator.TempJob);
                CreateSHDataJob job = new CreateSHDataJob
                {
                    m_Input = inputSplats,
                    m_Format = m_FormatSH,
                    m_Output = data,
                };
                job.Schedule(inputSplats.Length, kDataCreationBatchSize).Complete();
                EmitSimpleDataFile(data, filePath, ref dataHash);
                data.Dispose();
            }
        }
        #endregion

        #region Camera Loading
        private static GaussianSplatAsset.CameraInfo[] LoadJsonCamerasFile(
            string curPath,
            bool doImport
        )
        {
            if (!doImport)
                return null;

            string camerasPath = FindCamerasJsonFile(curPath);
            if (string.IsNullOrEmpty(camerasPath))
                return null;

            string json = File.ReadAllText(camerasPath);
            var jsonCameras = JSONParser.FromJson<List<JsonCamera>>(json);
            if (jsonCameras == null || jsonCameras.Count == 0)
                return null;

            return ConvertJsonCamerasToCameraInfo(jsonCameras);
        }

        private static string FindCamerasJsonFile(string curPath)
        {
            string camerasPath;
            while (true)
            {
                var dir = Path.GetDirectoryName(curPath);
                if (!Directory.Exists(dir))
                    return null;
                camerasPath = $"{dir}/{kCamerasJson}";
                if (File.Exists(camerasPath))
                    break;
                curPath = dir;
            }
            return camerasPath;
        }

        private static GaussianSplatAsset.CameraInfo[] ConvertJsonCamerasToCameraInfo(
            List<JsonCamera> jsonCameras
        )
        {
            var result = new GaussianSplatAsset.CameraInfo[jsonCameras.Count];
            for (var camIndex = 0; camIndex < jsonCameras.Count; camIndex++)
            {
                var jsonCam = jsonCameras[camIndex];
                var pos = new Vector3(
                    jsonCam.position[0],
                    jsonCam.position[1],
                    jsonCam.position[2]
                );

                var axisx = new Vector3(
                    jsonCam.rotation[0][0],
                    jsonCam.rotation[1][0],
                    jsonCam.rotation[2][0]
                );
                var axisy = new Vector3(
                    jsonCam.rotation[0][1],
                    jsonCam.rotation[1][1],
                    jsonCam.rotation[2][1]
                );
                var axisz = new Vector3(
                    jsonCam.rotation[0][2],
                    jsonCam.rotation[1][2],
                    jsonCam.rotation[2][2]
                );

                axisy *= -1;
                axisz *= -1;

                var cam = new GaussianSplatAsset.CameraInfo
                {
                    pos = pos,
                    axisX = axisx,
                    axisY = axisy,
                    axisZ = axisz,
                    fov = 25,
                };
                result[camIndex] = cam;
            }

            return result;
        }
        #endregion

        #region Data Structures
        [Serializable]
        public class JsonCamera
        {
            public int id;

            public string img_name;

            public int width;

            public int height;

            public float[] position;

            public float[][] rotation;

            public float fx;

            public float fy;
        }
        #endregion
    }
}
