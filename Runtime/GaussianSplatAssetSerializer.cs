using System;
using System.IO;
using UnityEngine;

namespace GaussianSplatting.Runtime
{
    public static class GaussianSplatAssetSerializer
    {
        const uint kMagic = 0x41535047; // "GSPA"
        const int kVersion = 2;
        const int kVersionWithoutSortFree = 1;

        /// <summary>
        ///   [4]  magic = "GSPA" <br/>
        ///   [4]  version <br/>
        ///   [4]  splatCount <br/>
        ///   [12] boundsMin (3 float) <br/>
        ///   [12] boundsMax (3 float) <br/>
        ///   [4]  posFormat <br/>
        ///   [4]  scaleFormat <br/>
        ///   [4]  colorFormat <br/>
        ///   [4]  shFormat <br/>
        ///   [4]  posDataSize    + posData <br/>
        ///   [4]  otherDataSize  + otherData <br/>
        ///   [4]  colorDataSize  + colorData <br/>
        ///   [4]  shDataSize     + shData <br/>
        ///   [4]  chunkDataSize  + chunkData <br/>
        ///   [1]  isSortFree <br/>
        ///   [4]  sortFreeSigma <br/>
        ///   [4]  sortFreeBackgroundWeight <br/>
        ///   [4]  opacitySHDataSize + opacitySHData <br/>
        /// </summary>
        public static byte[] Serialize(GaussianSplatAsset asset)
        {
            if (asset == null)
                throw new ArgumentNullException(nameof(asset));

            byte[] pos = asset.GetRawBytes(GaussianSplatAsset.DataKind.Position);
            byte[] other = asset.GetRawBytes(GaussianSplatAsset.DataKind.Other);
            byte[] color = asset.GetColorRawBytes();
            byte[] sh = asset.GetRawBytes(GaussianSplatAsset.DataKind.SH);
            byte[] chunk = asset.GetRawBytes(GaussianSplatAsset.DataKind.Chunk);
            byte[] opacitySH = asset.GetRawBytes(GaussianSplatAsset.DataKind.OpacitySH);

            if (asset.isSortFree)
                asset.ValidateSortFreeData();

            using var ms = new MemoryStream();
            using var bw = new BinaryWriter(ms);

            bw.Write(kMagic);
            bw.Write(kVersion);
            bw.Write(asset.splatCount);

            Vector3 bMin = asset.boundsMin,
                bMax = asset.boundsMax;
            bw.Write(bMin.x);
            bw.Write(bMin.y);
            bw.Write(bMin.z);
            bw.Write(bMax.x);
            bw.Write(bMax.y);
            bw.Write(bMax.z);

            bw.Write((int)asset.posFormat);
            bw.Write((int)asset.scaleFormat);
            bw.Write((int)asset.colorFormat);
            bw.Write((int)asset.shFormat);

            WriteBlock(bw, pos);
            WriteBlock(bw, other);
            WriteBlock(bw, color);
            WriteBlock(bw, sh);
            WriteBlock(bw, chunk);
            bw.Write(asset.isSortFree);
            bw.Write(asset.sortFreeSigma);
            bw.Write(asset.sortFreeBackgroundWeight);
            WriteBlock(bw, opacitySH);

            return ms.ToArray();
        }

        public static GaussianSplatAsset Deserialize(byte[] data)
        {
            if (data == null || data.Length == 0)
                throw new ArgumentException("Empty data");

            using var ms = new MemoryStream(data);
            using var br = new BinaryReader(ms);

            uint magic = br.ReadUInt32();
            if (magic != kMagic)
                throw new InvalidDataException($"Invalid magic: 0x{magic:X8}");

            int version = br.ReadInt32();
            if (version != kVersionWithoutSortFree && version != kVersion)
                throw new InvalidDataException($"Unsupported version: {version}");

            int splatCount = br.ReadInt32();

            Vector3 bMin = new Vector3(br.ReadSingle(), br.ReadSingle(), br.ReadSingle());
            Vector3 bMax = new Vector3(br.ReadSingle(), br.ReadSingle(), br.ReadSingle());

            var posFormat = (GaussianSplatAsset.VectorFormat)br.ReadInt32();
            var scaleFormat = (GaussianSplatAsset.VectorFormat)br.ReadInt32();
            var colorFormat = (GaussianSplatAsset.ColorFormat)br.ReadInt32();
            var shFormat = (GaussianSplatAsset.SHFormat)br.ReadInt32();

            byte[] pos = ReadBlock(br);
            byte[] other = ReadBlock(br);
            byte[] color = ReadBlock(br);
            byte[] sh = ReadBlock(br);
            byte[] chunk = ReadBlock(br);

            bool isSortFree = false;
            float sortFreeSigma = 1f;
            float sortFreeBackgroundWeight = 0f;
            byte[] opacitySH = Array.Empty<byte>();
            if (version >= kVersion)
            {
                isSortFree = br.ReadBoolean();
                sortFreeSigma = br.ReadSingle();
                sortFreeBackgroundWeight = br.ReadSingle();
                opacitySH = ReadBlock(br);
            }

            var asset = ScriptableObject.CreateInstance<GaussianSplatAsset>();
            asset.Initialize(
                splatCount,
                posFormat,
                scaleFormat,
                colorFormat,
                shFormat,
                bMin,
                bMax,
                null
            );
            asset.SetRuntimeBytes(
                pos,
                other,
                color,
                sh,
                chunk,
                opacitySH,
                isSortFree,
                sortFreeSigma,
                sortFreeBackgroundWeight
            );
            asset.SetDataHash(new Hash128((uint)splatCount, (uint)asset.formatVersion, 0, 0));
            return asset;
        }

        public static void SaveToFile(GaussianSplatAsset asset, string path)
        {
            File.WriteAllBytes(path, Serialize(asset));
        }

        public static GaussianSplatAsset LoadFromFile(string path)
        {
            return Deserialize(File.ReadAllBytes(path));
        }

        static void WriteBlock(BinaryWriter bw, byte[] block)
        {
            bw.Write(block.Length);
            if (block.Length > 0)
                bw.Write(block);
        }

        static byte[] ReadBlock(BinaryReader br)
        {
            int len = br.ReadInt32();
            if (len < 0)
                throw new InvalidDataException($"Invalid block size: {len}");
            byte[] block = len == 0 ? Array.Empty<byte>() : br.ReadBytes(len);
            if (block.Length != len)
                throw new EndOfStreamException(
                    $"Unexpected end of stream: expected {len} bytes, got {block.Length}."
                );
            return block;
        }
    }
}
