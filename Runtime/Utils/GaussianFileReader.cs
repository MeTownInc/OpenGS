// SPDX-License-Identifier: MIT

using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
using UnityEngine;

namespace GaussianSplatting.Runtime.Utils
{
    /// <summary>
    /// Supported inputs: <br/>
    /// - Standard 3D Gaussian Splatting PLY <br/>
    /// - Sort-Free GS PLY with f_do_0 and f_ro_0..f_ro_14 <br/>
    /// </summary>
    public static class GaussianFileReader
    {
        public const int ColorSHCoefficientCount = 15;

        public const int OpacitySHCoefficientCount = 16;

        private const long MaxFileSize = 2L * 1024 * 1024 * 1024;
        private const int MaxHeaderLines = 9000;
        private static readonly string[] RequiredBaseProperties =
        {
            "x",
            "y",
            "z",
            "f_dc_0",
            "f_dc_1",
            "f_dc_2",
            "opacity",
            "scale_0",
            "scale_1",
            "scale_2",
            "rot_0",
            "rot_1",
            "rot_2",
            "rot_3",
        };
        private static readonly string[] RequiredSortFreeProperties =
        {
            "f_do_0",
            "f_ro_0",
            "f_ro_1",
            "f_ro_2",
            "f_ro_3",
            "f_ro_4",
            "f_ro_5",
            "f_ro_6",
            "f_ro_7",
            "f_ro_8",
            "f_ro_9",
            "f_ro_10",
            "f_ro_11",
            "f_ro_12",
            "f_ro_13",
            "f_ro_14",
        };

        public readonly struct GaussianPlyMetadata
        {
            public readonly int SplatCount;

            public readonly int VertexStride;

            public readonly bool IsSortFree;

            public readonly bool HasInfo;

            public readonly int ColorSHDegree;

            public readonly int OpacitySHDegree;

            public GaussianPlyMetadata(
                int splatCount,
                int vertexStride,
                bool isSortFree,
                bool hasInfo,
                int colorSHDegree,
                int opacitySHDegree
            )
            {
                SplatCount = splatCount;
                VertexStride = vertexStride;
                IsSortFree = isSortFree;
                HasInfo = hasInfo;
                ColorSHDegree = colorSHDegree;
                OpacitySHDegree = opacitySHDegree;
            }
        }

        public struct GaussianInputSplat
        {
            public Vector3 pos;
            public Vector3 nor;
            public Vector3 dc0;

            public Vector3 sh1;
            public Vector3 sh2;
            public Vector3 sh3;
            public Vector3 sh4;
            public Vector3 sh5;
            public Vector3 sh6;
            public Vector3 sh7;
            public Vector3 sh8;
            public Vector3 sh9;
            public Vector3 shA;
            public Vector3 shB;
            public Vector3 shC;
            public Vector3 shD;
            public Vector3 shE;
            public Vector3 shF;

            public float opacity;

            // Sort-Free opacity SH
            public float opacitySH0;
            public Vector4 opacitySH1;
            public Vector4 opacitySH2;
            public Vector4 opacitySH3;
            public Vector3 opacitySH4;
            public float sortFreeInfo;

            public Vector3 scale;
            public Quaternion rot;
        }

        private enum PlyScalarType
        {
            Int8,
            UInt8,
            Int16,
            UInt16,
            Int32,
            UInt32,
            Float32,
            Float64,
        }

        private readonly struct PlyProperty
        {
            public readonly string Name;
            public readonly PlyScalarType Type;
            public readonly int Offset;
            public readonly int Size;

            public PlyProperty(string name, PlyScalarType type, int offset)
            {
                Name = name;
                Type = type;
                Offset = offset;
                Size = GetTypeSize(type);
            }
        }

        private sealed class PlyHeader
        {
            public int VertexCount;
            public int VertexStride;
            public long DataOffset;
            public readonly List<PlyProperty> VertexProperties = new();
            public readonly Dictionary<string, PlyProperty> PropertyMap = new(
                StringComparer.Ordinal
            );
        }

        public static NativeArray<GaussianInputSplat> ReadPly(
            string filePath,
            Allocator allocator,
            out GaussianPlyMetadata metadata
        )
        {
            if (string.IsNullOrWhiteSpace(filePath))
                throw new ArgumentException("PLY file path is null or empty.", nameof(filePath));
            if (!File.Exists(filePath))
                throw new FileNotFoundException("PLY file was not found.", filePath);

            PlyHeader header = ReadHeader(filePath);
            ValidateHeader(filePath, header, out bool isSortFree);

            var result = new NativeArray<GaussianInputSplat>(
                header.VertexCount,
                allocator,
                NativeArrayOptions.ClearMemory
            );

            try
            {
                ReadVertices(filePath, header, result);

                int colorSHDegree = DetermineColorSHDegree(header.PropertyMap);
                metadata = new GaussianPlyMetadata(
                    header.VertexCount,
                    header.VertexStride,
                    isSortFree,
                    header.PropertyMap.ContainsKey("info"),
                    colorSHDegree,
                    isSortFree ? 3 : 0
                );

                return result;
            }
            catch
            {
                if (result.IsCreated)
                    result.Dispose();
                throw;
            }
        }

        public static void ReadPly(
            string filePath,
            Allocator allocator,
            out NativeArray<GaussianInputSplat> splats,
            out GaussianPlyMetadata metadata
        )
        {
            splats = ReadPly(filePath, allocator, out metadata);
        }

        public static GaussianPlyMetadata ReadMetadata(string filePath)
        {
            PlyHeader header = ReadHeader(filePath);
            ValidateHeader(filePath, header, out bool isSortFree);

            return new GaussianPlyMetadata(
                header.VertexCount,
                header.VertexStride,
                isSortFree,
                header.PropertyMap.ContainsKey("info"),
                DetermineColorSHDegree(header.PropertyMap),
                isSortFree ? 3 : 0
            );
        }

        private static PlyHeader ReadHeader(string filePath)
        {
            using var stream = new FileStream(
                filePath,
                FileMode.Open,
                FileAccess.Read,
                FileShare.Read,
                64 * 1024,
                FileOptions.SequentialScan
            );

            if (stream.Length >= MaxFileSize)
                throw new IOException(
                    $"PLY '{filePath}' is 2 GB or larger, which is not supported."
                );

            var header = new PlyHeader();
            bool sawPly = false;
            bool sawBinaryLittleEndian = false;
            bool insideVertexElement = false;
            bool foundEndHeader = false;
            int currentOffset = 0;

            for (int lineIndex = 0; lineIndex < MaxHeaderLines; ++lineIndex)
            {
                string line = ReadAsciiLine(stream);
                if (line == null)
                    break;

                line = line.Trim();
                if (lineIndex == 0)
                {
                    sawPly = string.Equals(line, "ply", StringComparison.Ordinal);
                    if (!sawPly)
                        throw new IOException($"'{filePath}' is not a PLY file.");
                    continue;
                }

                if (
                    line.Length == 0
                    || line.StartsWith("comment ", StringComparison.Ordinal)
                    || line.StartsWith("obj_info ", StringComparison.Ordinal)
                )
                    continue;

                string[] tokens = line.Split((char[])null, StringSplitOptions.RemoveEmptyEntries);
                if (tokens.Length == 0)
                    continue;

                if (tokens[0] == "format")
                {
                    sawBinaryLittleEndian =
                        tokens.Length >= 2 && tokens[1] == "binary_little_endian";
                    if (!sawBinaryLittleEndian)
                    {
                        throw new IOException(
                            $"PLY '{filePath}' must use binary_little_endian format."
                        );
                    }
                    continue;
                }

                if (tokens[0] == "element" && tokens.Length >= 3)
                {
                    insideVertexElement = tokens[1] == "vertex";
                    if (insideVertexElement)
                    {
                        header.VertexCount = int.Parse(tokens[2], CultureInfo.InvariantCulture);
                        currentOffset = 0;
                    }
                    continue;
                }

                if (tokens[0] == "property" && insideVertexElement)
                {
                    if (tokens.Length >= 2 && tokens[1] == "list")
                    {
                        throw new IOException(
                            $"PLY '{filePath}' contains a list property in the vertex element; "
                                + "Gaussian vertex list properties are not supported."
                        );
                    }
                    if (tokens.Length != 3)
                        throw new IOException($"Malformed PLY property line: '{line}'.");

                    PlyScalarType type = ParseScalarType(tokens[1]);
                    string name = tokens[2];
                    if (header.PropertyMap.ContainsKey(name))
                        throw new IOException(
                            $"PLY '{filePath}' contains duplicate vertex property '{name}'."
                        );

                    var property = new PlyProperty(name, type, currentOffset);
                    header.VertexProperties.Add(property);
                    header.PropertyMap.Add(name, property);
                    currentOffset += property.Size;
                    continue;
                }

                if (tokens[0] == "end_header")
                {
                    foundEndHeader = true;
                    header.DataOffset = stream.Position;
                    header.VertexStride = currentOffset;
                    break;
                }
            }

            if (!sawPly || !sawBinaryLittleEndian)
                throw new IOException($"PLY '{filePath}' has an invalid or unsupported header.");
            if (!foundEndHeader)
                throw new IOException($"PLY '{filePath}' header does not contain end_header.");
            if (header.VertexCount <= 0)
                throw new IOException(
                    $"PLY '{filePath}' does not contain a positive vertex count."
                );
            if (header.VertexStride <= 0 || header.VertexProperties.Count == 0)
                throw new IOException($"PLY '{filePath}' vertex element has no scalar properties.");

            long expectedDataSize = (long)header.VertexCount * header.VertexStride;
            long availableDataSize = stream.Length - header.DataOffset;
            if (availableDataSize < expectedDataSize)
            {
                throw new IOException(
                    $"PLY '{filePath}' vertex data is truncated. "
                        + $"Expected {expectedDataSize} bytes, found {availableDataSize}."
                );
            }

            return header;
        }

        private static void ValidateHeader(string filePath, PlyHeader header, out bool isSortFree)
        {
            var missingBase = new List<string>();
            foreach (string property in RequiredBaseProperties)
            {
                if (!header.PropertyMap.ContainsKey(property))
                    missingBase.Add(property);
            }

            if (missingBase.Count > 0)
            {
                throw new IOException(
                    $"PLY '{filePath}' is missing required Gaussian properties: "
                        + string.Join(", ", missingBase)
                );
            }

            int sortFreePropertyCount = 0;
            foreach (string property in RequiredSortFreeProperties)
            {
                if (header.PropertyMap.ContainsKey(property))
                    ++sortFreePropertyCount;
            }

            if (
                sortFreePropertyCount != 0
                && sortFreePropertyCount != RequiredSortFreeProperties.Length
            )
            {
                var missingSortFree = new List<string>();
                foreach (string property in RequiredSortFreeProperties)
                {
                    if (!header.PropertyMap.ContainsKey(property))
                        missingSortFree.Add(property);
                }

                throw new IOException(
                    $"PLY '{filePath}' contains incomplete Sort-Free GS properties. Missing: "
                        + string.Join(", ", missingSortFree)
                );
            }

            isSortFree = sortFreePropertyCount == RequiredSortFreeProperties.Length;

            // RGB SH properties are optional as a complete degree set. Reject partial
            // degree groups because they usually indicate an incompatible export.
            ValidateColorSHGroups(filePath, header.PropertyMap);
        }

        private static void ValidateColorSHGroups(
            string filePath,
            Dictionary<string, PlyProperty> properties
        )
        {
            int count = 0;
            for (int i = 0; i < 45; ++i)
            {
                if (properties.ContainsKey($"f_rest_{i}"))
                    ++count;
            }

            // Supported complete counts: no residual SH, degree 1, degree 2, degree 3.
            if (count != 0 && count != 9 && count != 24 && count != 45)
            {
                throw new IOException(
                    $"PLY '{filePath}' contains {count} f_rest_* properties. "
                        + "Expected 0, 9, 24, or 45 properties for SH degree 0, 1, 2, or 3."
                );
            }

            for (int i = 0; i < count; ++i)
            {
                if (!properties.ContainsKey($"f_rest_{i}"))
                {
                    throw new IOException(
                        $"PLY '{filePath}' is missing f_rest_{i} inside its SH property range."
                    );
                }
            }
        }

        private static int DetermineColorSHDegree(Dictionary<string, PlyProperty> properties)
        {
            int count = 0;
            for (int i = 0; i < 45 && properties.ContainsKey($"f_rest_{i}"); ++i)
                ++count;

            return count switch
            {
                0 => 0,
                9 => 1,
                24 => 2,
                45 => 3,
                _ => 0,
            };
        }

        private static unsafe void ReadVertices(
            string filePath,
            PlyHeader header,
            NativeArray<GaussianInputSplat> destination
        )
        {
            using var stream = new FileStream(
                filePath,
                FileMode.Open,
                FileAccess.Read,
                FileShare.Read,
                1024 * 1024,
                FileOptions.SequentialScan
            );
            stream.Position = header.DataOffset;

            int dataLength = checked(header.VertexCount * header.VertexStride);
            var rawData = new NativeArray<byte>(
                dataLength,
                Allocator.Temp,
                NativeArrayOptions.UninitializedMemory
            );

            try
            {
                int totalRead = 0;
                while (totalRead < dataLength)
                {
                    int read = stream.Read(rawData.GetSubArray(totalRead, dataLength - totalRead));
                    if (read <= 0)
                        break;
                    totalRead += read;
                }

                if (totalRead != dataLength)
                {
                    throw new IOException(
                        $"PLY '{filePath}' read error: expected {dataLength} vertex bytes, got {totalRead}."
                    );
                }

                byte* raw = (byte*)rawData.GetUnsafeReadOnlyPtr();
                for (int i = 0; i < header.VertexCount; ++i)
                {
                    byte* vertex = raw + i * header.VertexStride;
                    destination[i] = DecodeVertex(vertex, header.PropertyMap);
                }
            }
            finally
            {
                rawData.Dispose();
            }
        }

        private static unsafe GaussianInputSplat DecodeVertex(
            byte* vertex,
            Dictionary<string, PlyProperty> properties
        )
        {
            var splat = new GaussianInputSplat
            {
                pos = new Vector3(
                    ReadFloat(vertex, properties, "x"),
                    ReadFloat(vertex, properties, "y"),
                    ReadFloat(vertex, properties, "z")
                ),
                nor = new Vector3(
                    ReadOptionalFloat(vertex, properties, "nx"),
                    ReadOptionalFloat(vertex, properties, "ny"),
                    ReadOptionalFloat(vertex, properties, "nz")
                ),
                dc0 = new Vector3(
                    ReadFloat(vertex, properties, "f_dc_0"),
                    ReadFloat(vertex, properties, "f_dc_1"),
                    ReadFloat(vertex, properties, "f_dc_2")
                ),
                opacity = ReadFloat(vertex, properties, "opacity"),
                scale = new Vector3(
                    ReadFloat(vertex, properties, "scale_0"),
                    ReadFloat(vertex, properties, "scale_1"),
                    ReadFloat(vertex, properties, "scale_2")
                ),
                rot = new Quaternion(
                    ReadFloat(vertex, properties, "rot_0"),
                    ReadFloat(vertex, properties, "rot_1"),
                    ReadFloat(vertex, properties, "rot_2"),
                    ReadFloat(vertex, properties, "rot_3")
                ),
            };

            // Standard 3DGS stores f_rest channel-major. The number of
            // coefficients per channel depends on the exported SH degree:
            // degree 1 = 3, degree 2 = 8, degree 3 = 15.
            int residualPropertyCount = 0;
            while (
                residualPropertyCount < 45
                && properties.ContainsKey($"f_rest_{residualPropertyCount}")
            )
            {
                ++residualPropertyCount;
            }
            int coefficientsPerChannel = residualPropertyCount / 3;

            Vector3 GetColorSH(int coefficient)
            {
                if (coefficient >= coefficientsPerChannel)
                    return Vector3.zero;

                return new Vector3(
                    ReadOptionalFloat(vertex, properties, $"f_rest_{coefficient}"),
                    ReadOptionalFloat(
                        vertex,
                        properties,
                        $"f_rest_{coefficientsPerChannel + coefficient}"
                    ),
                    ReadOptionalFloat(
                        vertex,
                        properties,
                        $"f_rest_{2 * coefficientsPerChannel + coefficient}"
                    )
                );
            }

            splat.sh1 = GetColorSH(0);
            splat.sh2 = GetColorSH(1);
            splat.sh3 = GetColorSH(2);
            splat.sh4 = GetColorSH(3);
            splat.sh5 = GetColorSH(4);
            splat.sh6 = GetColorSH(5);
            splat.sh7 = GetColorSH(6);
            splat.sh8 = GetColorSH(7);
            splat.sh9 = GetColorSH(8);
            splat.shA = GetColorSH(9);
            splat.shB = GetColorSH(10);
            splat.shC = GetColorSH(11);
            splat.shD = GetColorSH(12);
            splat.shE = GetColorSH(13);
            splat.shF = GetColorSH(14);

            if (properties.ContainsKey("f_do_0"))
            {
                splat.opacitySH0 = ReadFloat(vertex, properties, "f_do_0");
                splat.opacitySH1 = new Vector4(
                    ReadFloat(vertex, properties, "f_ro_0"),
                    ReadFloat(vertex, properties, "f_ro_1"),
                    ReadFloat(vertex, properties, "f_ro_2"),
                    ReadFloat(vertex, properties, "f_ro_3")
                );
                splat.opacitySH2 = new Vector4(
                    ReadFloat(vertex, properties, "f_ro_4"),
                    ReadFloat(vertex, properties, "f_ro_5"),
                    ReadFloat(vertex, properties, "f_ro_6"),
                    ReadFloat(vertex, properties, "f_ro_7")
                );
                splat.opacitySH3 = new Vector4(
                    ReadFloat(vertex, properties, "f_ro_8"),
                    ReadFloat(vertex, properties, "f_ro_9"),
                    ReadFloat(vertex, properties, "f_ro_10"),
                    ReadFloat(vertex, properties, "f_ro_11")
                );
                splat.opacitySH4 = new Vector3(
                    ReadFloat(vertex, properties, "f_ro_12"),
                    ReadFloat(vertex, properties, "f_ro_13"),
                    ReadFloat(vertex, properties, "f_ro_14")
                );
                splat.sortFreeInfo = ReadOptionalFloat(vertex, properties, "info");
            }

            return splat;
        }

        private static unsafe float ReadFloat(
            byte* vertex,
            Dictionary<string, PlyProperty> properties,
            string propertyName
        )
        {
            if (!properties.TryGetValue(propertyName, out PlyProperty property))
                throw new InvalidDataException(
                    $"Required PLY property '{propertyName}' is missing."
                );
            return ReadScalarAsFloat(vertex + property.Offset, property.Type);
        }

        private static unsafe float ReadOptionalFloat(
            byte* vertex,
            Dictionary<string, PlyProperty> properties,
            string propertyName
        )
        {
            return properties.TryGetValue(propertyName, out PlyProperty property)
                ? ReadScalarAsFloat(vertex + property.Offset, property.Type)
                : 0.0f;
        }

        private static unsafe float ReadScalarAsFloat(byte* source, PlyScalarType type)
        {
            return type switch
            {
                PlyScalarType.Int8 => *(sbyte*)source,
                PlyScalarType.UInt8 => *source,
                PlyScalarType.Int16 => *(short*)source,
                PlyScalarType.UInt16 => *(ushort*)source,
                PlyScalarType.Int32 => *(int*)source,
                PlyScalarType.UInt32 => *(uint*)source,
                PlyScalarType.Float32 => *(float*)source,
                PlyScalarType.Float64 => (float)(*(double*)source),
                _ => throw new ArgumentOutOfRangeException(nameof(type), type, null),
            };
        }

        private static PlyScalarType ParseScalarType(string typeName)
        {
            return typeName switch
            {
                "char" or "int8" => PlyScalarType.Int8,
                "uchar" or "uint8" => PlyScalarType.UInt8,
                "short" or "int16" => PlyScalarType.Int16,
                "ushort" or "uint16" => PlyScalarType.UInt16,
                "int" or "int32" => PlyScalarType.Int32,
                "uint" or "uint32" => PlyScalarType.UInt32,
                "float" or "float32" => PlyScalarType.Float32,
                "double" or "float64" => PlyScalarType.Float64,
                _ => throw new IOException($"Unsupported PLY scalar type '{typeName}'."),
            };
        }

        private static int GetTypeSize(PlyScalarType type)
        {
            return type switch
            {
                PlyScalarType.Int8 or PlyScalarType.UInt8 => 1,
                PlyScalarType.Int16 or PlyScalarType.UInt16 => 2,
                PlyScalarType.Int32 or PlyScalarType.UInt32 or PlyScalarType.Float32 => 4,
                PlyScalarType.Float64 => 8,
                _ => throw new ArgumentOutOfRangeException(nameof(type), type, null),
            };
        }

        private static string ReadAsciiLine(FileStream stream)
        {
            var bytes = new List<byte>(128);
            while (true)
            {
                int value = stream.ReadByte();
                if (value < 0)
                    return bytes.Count == 0 ? null : Encoding.ASCII.GetString(bytes.ToArray());
                if (value == '\n')
                    break;
                if (value != '\r')
                    bytes.Add((byte)value);
            }
            return Encoding.ASCII.GetString(bytes.ToArray());
        }
    }
}
