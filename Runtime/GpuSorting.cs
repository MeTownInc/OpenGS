using UnityEngine;
using UnityEngine.Assertions;
using UnityEngine.Rendering;

namespace GaussianSplatting.Runtime
{
    /// <summary>
    /// Copyright Thomas Smith 2023, MIT license <br/>
    /// https://github.com/b0nes164/GPUSorting <br/>
    /// </summary>
    public class GpuSorting
    {
        #region Constants
        private const uint DEVICE_RADIX_SORT_PARTITION_SIZE = 3840;

        private const uint DEVICE_RADIX_SORT_BITS = 8;

        private const uint DEVICE_RADIX_SORT_RADIX = 256;

        private const uint DEVICE_RADIX_SORT_PASSES = 4;

        private const uint KEY_BITS = 32;

        private const int BYTES_PER_ELEMENT = 4;
        #endregion

        #region Data Structures
        public struct Args
        {
            public uint count;

            public GraphicsBuffer inputKeys;

            public GraphicsBuffer inputValues;

            public SupportResources resources;

            internal int workGroupCount;
        }

        public struct SupportResources
        {
            public GraphicsBuffer altBuffer;

            public GraphicsBuffer altPayloadBuffer;

            public GraphicsBuffer passHistBuffer;

            public GraphicsBuffer globalHistBuffer;

            public static SupportResources Load(uint count)
            {
                var bufferSizes = CalculateBufferSizes(count);
                var target = GraphicsBuffer.Target.Structured;

                return new SupportResources
                {
                    altBuffer = CreateNamedBuffer(
                        target,
                        (int)count,
                        BYTES_PER_ELEMENT,
                        "DeviceRadixAlt"
                    ),
                    altPayloadBuffer = CreateNamedBuffer(
                        target,
                        (int)count,
                        BYTES_PER_ELEMENT,
                        "DeviceRadixAltPayload"
                    ),
                    passHistBuffer = CreateNamedBuffer(
                        target,
                        (int)bufferSizes.scratchSize,
                        BYTES_PER_ELEMENT,
                        "DeviceRadixPassHistogram"
                    ),
                    globalHistBuffer = CreateNamedBuffer(
                        target,
                        (int)bufferSizes.reducedScratchSize,
                        BYTES_PER_ELEMENT,
                        "DeviceRadixGlobalHistogram"
                    ),
                };
            }

            public void Dispose()
            {
                DisposeBuffer(ref altBuffer);
                DisposeBuffer(ref altPayloadBuffer);
                DisposeBuffer(ref passHistBuffer);
                DisposeBuffer(ref globalHistBuffer);
            }

            private static (uint scratchSize, uint reducedScratchSize) CalculateBufferSizes(
                uint count
            )
            {
                uint scratchBufferSize =
                    DivRoundUp(count, DEVICE_RADIX_SORT_PARTITION_SIZE) * DEVICE_RADIX_SORT_RADIX;
                uint reducedScratchBufferSize = DEVICE_RADIX_SORT_RADIX * DEVICE_RADIX_SORT_PASSES;

                return (scratchBufferSize, reducedScratchBufferSize);
            }

            private static GraphicsBuffer CreateNamedBuffer(
                GraphicsBuffer.Target target,
                int count,
                int stride,
                string name
            )
            {
                var buffer = new GraphicsBuffer(target, count, stride);
                buffer.name = name;
                return buffer;
            }

            private static void DisposeBuffer(ref GraphicsBuffer buffer)
            {
                buffer?.Dispose();
                buffer = null;
            }
        }

        private struct SortConstants
        {
            public uint numKeys;

            public uint radixShift;

            public uint threadBlocks;

            public uint padding0;
        }
        #endregion

        #region Private Fields
        private readonly ComputeShader m_CS;

        private readonly int m_kernelInitDeviceRadixSort = -1;

        private readonly int m_kernelUpsweep = -1;

        private readonly int m_kernelScan = -1;

        private readonly int m_kernelDownsweep = -1;

        private readonly bool m_Valid;
        #endregion

        #region Public Properties
        public bool Valid => m_Valid;
        #endregion

        #region Constructor
        public GpuSorting(ComputeShader cs)
        {
            m_CS = cs;

            if (cs != null)
            {
                var (initKernel, upsweepKernel, scanKernel, downsweepKernel) = InitializeKernels(
                    cs
                );
                m_kernelInitDeviceRadixSort = initKernel;
                m_kernelUpsweep = upsweepKernel;
                m_kernelScan = scanKernel;
                m_kernelDownsweep = downsweepKernel;
            }

            m_Valid = ValidateKernels();
        }

        /// <param name="cs">Compute Shader</param>
        private (
            int initKernel,
            int upsweepKernel,
            int scanKernel,
            int downsweepKernel
        ) InitializeKernels(ComputeShader cs)
        {
            return (
                cs.FindKernel("InitDeviceRadixSort"),
                cs.FindKernel("Upsweep"),
                cs.FindKernel("Scan"),
                cs.FindKernel("Downsweep")
            );
        }

        private bool ValidateKernels()
        {
            var kernelsValid = AreAllKernelsFound();
            if (!kernelsValid)
                return false;

            return AreAllKernelsSupported();
        }

        private bool AreAllKernelsFound()
        {
            return m_kernelInitDeviceRadixSort >= 0
                && m_kernelUpsweep >= 0
                && m_kernelScan >= 0
                && m_kernelDownsweep >= 0;
        }

        private bool AreAllKernelsSupported()
        {
            return m_CS.IsSupported(m_kernelInitDeviceRadixSort)
                && m_CS.IsSupported(m_kernelUpsweep)
                && m_CS.IsSupported(m_kernelScan)
                && m_CS.IsSupported(m_kernelDownsweep);
        }
        #endregion

        #region Utility Methods
        private static uint DivRoundUp(uint x, uint y) => (x + y - 1) / y;
        #endregion

        #region Public Methods
        public void Dispatch(CommandBuffer cmd, Args args)
        {
            Assert.IsTrue(Valid, "GPU Sorting is not valid. Check ComputeShader and kernels.");

            var buffers = InitializeBuffers(args);
            var constants = CalculateSortConstants(args);

            SetupGlobalParameters(cmd, constants);
            SetupStaticBuffers(cmd, args.resources);

            InitializeGlobalHistogram(cmd, args.resources);
            ExecuteSortingPasses(cmd, buffers, constants);
        }

        private (
            GraphicsBuffer srcKeys,
            GraphicsBuffer srcPayloads,
            GraphicsBuffer dstKeys,
            GraphicsBuffer dstPayloads
        ) InitializeBuffers(Args args)
        {
            return (
                args.inputKeys,
                args.inputValues,
                args.resources.altBuffer,
                args.resources.altPayloadBuffer
            );
        }

        private SortConstants CalculateSortConstants(Args args)
        {
            return new SortConstants
            {
                numKeys = args.count,
                threadBlocks = DivRoundUp(args.count, DEVICE_RADIX_SORT_PARTITION_SIZE),
            };
        }

        private void SetupGlobalParameters(CommandBuffer cmd, SortConstants constants)
        {
            cmd.SetComputeIntParam(m_CS, "e_numKeys", (int)constants.numKeys);
            cmd.SetComputeIntParam(m_CS, "e_threadBlocks", (int)constants.threadBlocks);
        }

        private void SetupStaticBuffers(CommandBuffer cmd, SupportResources resources)
        {
            cmd.SetComputeBufferParam(
                m_CS,
                m_kernelUpsweep,
                "b_passHist",
                resources.passHistBuffer
            );
            cmd.SetComputeBufferParam(
                m_CS,
                m_kernelUpsweep,
                "b_globalHist",
                resources.globalHistBuffer
            );

            cmd.SetComputeBufferParam(m_CS, m_kernelScan, "b_passHist", resources.passHistBuffer);

            cmd.SetComputeBufferParam(
                m_CS,
                m_kernelDownsweep,
                "b_passHist",
                resources.passHistBuffer
            );
            cmd.SetComputeBufferParam(
                m_CS,
                m_kernelDownsweep,
                "b_globalHist",
                resources.globalHistBuffer
            );
        }

        private void InitializeGlobalHistogram(CommandBuffer cmd, SupportResources resources)
        {
            cmd.SetComputeBufferParam(
                m_CS,
                m_kernelInitDeviceRadixSort,
                "b_globalHist",
                resources.globalHistBuffer
            );
            cmd.DispatchCompute(m_CS, m_kernelInitDeviceRadixSort, 1, 1, 1);
        }

        private void ExecuteSortingPasses(
            CommandBuffer cmd,
            (
                GraphicsBuffer srcKeys,
                GraphicsBuffer srcPayloads,
                GraphicsBuffer dstKeys,
                GraphicsBuffer dstPayloads
            ) buffers,
            SortConstants constants
        )
        {
            var (srcKeyBuffer, srcPayloadBuffer, dstKeyBuffer, dstPayloadBuffer) = buffers;

            for (
                constants.radixShift = 0;
                constants.radixShift < KEY_BITS;
                constants.radixShift += DEVICE_RADIX_SORT_BITS
            )
            {
                ExecuteSingleSortPass(
                    cmd,
                    constants,
                    srcKeyBuffer,
                    srcPayloadBuffer,
                    dstKeyBuffer,
                    dstPayloadBuffer
                );
                SwapBuffers(
                    ref srcKeyBuffer,
                    ref dstKeyBuffer,
                    ref srcPayloadBuffer,
                    ref dstPayloadBuffer
                );
            }
        }

        private void ExecuteSingleSortPass(
            CommandBuffer cmd,
            SortConstants constants,
            GraphicsBuffer srcKeyBuffer,
            GraphicsBuffer srcPayloadBuffer,
            GraphicsBuffer dstKeyBuffer,
            GraphicsBuffer dstPayloadBuffer
        )
        {
            cmd.SetComputeIntParam(m_CS, "e_radixShift", (int)constants.radixShift);

            ExecuteUpsweep(cmd, constants, srcKeyBuffer);

            ExecuteScan(cmd);

            ExecuteDownsweep(
                cmd,
                constants,
                srcKeyBuffer,
                srcPayloadBuffer,
                dstKeyBuffer,
                dstPayloadBuffer
            );
        }

        private void ExecuteUpsweep(
            CommandBuffer cmd,
            SortConstants constants,
            GraphicsBuffer srcKeyBuffer
        )
        {
            cmd.SetComputeBufferParam(m_CS, m_kernelUpsweep, "b_sort", srcKeyBuffer);
            cmd.DispatchCompute(m_CS, m_kernelUpsweep, (int)constants.threadBlocks, 1, 1);
        }

        private void ExecuteScan(CommandBuffer cmd)
        {
            cmd.DispatchCompute(m_CS, m_kernelScan, (int)DEVICE_RADIX_SORT_RADIX, 1, 1);
        }

        private void ExecuteDownsweep(
            CommandBuffer cmd,
            SortConstants constants,
            GraphicsBuffer srcKeyBuffer,
            GraphicsBuffer srcPayloadBuffer,
            GraphicsBuffer dstKeyBuffer,
            GraphicsBuffer dstPayloadBuffer
        )
        {
            cmd.SetComputeBufferParam(m_CS, m_kernelDownsweep, "b_sort", srcKeyBuffer);
            cmd.SetComputeBufferParam(m_CS, m_kernelDownsweep, "b_sortPayload", srcPayloadBuffer);
            cmd.SetComputeBufferParam(m_CS, m_kernelDownsweep, "b_alt", dstKeyBuffer);
            cmd.SetComputeBufferParam(m_CS, m_kernelDownsweep, "b_altPayload", dstPayloadBuffer);
            cmd.DispatchCompute(m_CS, m_kernelDownsweep, (int)constants.threadBlocks, 1, 1);
        }

        private static void SwapBuffers(
            ref GraphicsBuffer srcKeyBuffer,
            ref GraphicsBuffer dstKeyBuffer,
            ref GraphicsBuffer srcPayloadBuffer,
            ref GraphicsBuffer dstPayloadBuffer
        )
        {
            (srcKeyBuffer, dstKeyBuffer) = (dstKeyBuffer, srcKeyBuffer);
            (srcPayloadBuffer, dstPayloadBuffer) = (dstPayloadBuffer, srcPayloadBuffer);
        }
        #endregion
    }
}
