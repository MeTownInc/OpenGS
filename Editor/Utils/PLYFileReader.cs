// SPDX-License-Identifier: MIT

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using Unity.Collections;

namespace GaussianSplatting.Editor.Utils
{
    public static class PLYFileReader
    {
        #region Constants
        private const long kMaxFileSize = 2L * 1024 * 1024 * 1024;

        private const int kMaxHeaderLines = 9000;

        private const byte kLineFeed = (byte)'\n';

        private const byte kCarriageReturn = (byte)'\r';
        #endregion

        #region Public Methods
        public static void ReadFileHeader(
            string filePath,
            out int vertexCount,
            out int vertexStride,
            out List<string> attrNames
        )
        {
            vertexCount = 0;
            vertexStride = 0;
            attrNames = new List<string>();

            if (!File.Exists(filePath))
                return;

            using var fs = new FileStream(filePath, FileMode.Open, FileAccess.Read);
            ReadHeaderImpl(filePath, out vertexCount, out vertexStride, out attrNames, fs);
        }

        public static void ReadFile(
            string filePath,
            out int vertexCount,
            out int vertexStride,
            out List<string> attrNames,
            out NativeArray<byte> vertices
        )
        {
            using var fs = new FileStream(filePath, FileMode.Open, FileAccess.Read);
            ReadHeaderImpl(filePath, out vertexCount, out vertexStride, out attrNames, fs);

            vertices = new NativeArray<byte>(vertexCount * vertexStride, Allocator.Persistent);
            var readBytes = fs.Read(vertices);
            if (readBytes != vertices.Length)
                throw new IOException(
                    $"PLY {filePath} read error, expected {vertices.Length} data bytes got {readBytes}"
                );
        }
        #endregion

        #region Private Methods
        private static void ReadHeaderImpl(
            string filePath,
            out int vertexCount,
            out int vertexStride,
            out List<string> attrNames,
            FileStream fs
        )
        {
            if (fs.Length >= kMaxFileSize)
                throw new IOException(
                    $"PLY {filePath} read error: currently files larger than 2GB are not supported"
                );

            vertexCount = 0;
            vertexStride = 0;
            attrNames = new List<string>();

            for (int lineIdx = 0; lineIdx < kMaxHeaderLines; ++lineIdx)
            {
                var line = ReadLine(fs);
                if (line == "end_header" || line.Length == 0)
                    break;

                var tokens = line.Split(' ');

                if (tokens.Length == 3 && tokens[0] == "element" && tokens[1] == "vertex")
                    vertexCount = int.Parse(tokens[2]);

                if (tokens.Length == 3 && tokens[0] == "property")
                {
                    ElementType type = ParseElementType(tokens[1]);
                    vertexStride += TypeToSize(type);
                    attrNames.Add(tokens[2]);
                }
            }
        }

        /// <returns>ElementType</returns>
        private static ElementType ParseElementType(string typeString)
        {
            return typeString switch
            {
                "float" => ElementType.Float,
                "double" => ElementType.Double,
                "uchar" => ElementType.UChar,
                _ => ElementType.None,
            };
        }

        /// <param name="t">ElementType</param>
        private static int TypeToSize(ElementType t)
        {
            return t switch
            {
                ElementType.None => 0,
                ElementType.Float => 4,
                ElementType.Double => 8,
                ElementType.UChar => 1,
                _ => throw new ArgumentOutOfRangeException(nameof(t), t, null),
            };
        }

        private static string ReadLine(FileStream fs)
        {
            var byteBuffer = new List<byte>();
            while (true)
            {
                int b = fs.ReadByte();
                if (b == -1 || b == kLineFeed)
                    break;
                byteBuffer.Add((byte)b);
            }

            if (byteBuffer.Count > 0 && byteBuffer.Last() == kCarriageReturn)
                byteBuffer.RemoveAt(byteBuffer.Count - 1);

            return Encoding.UTF8.GetString(byteBuffer.ToArray());
        }
        #endregion

        #region Enums
        private enum ElementType
        {
            None,

            Float,

            Double,

            UChar,
        }
        #endregion
    }
}
