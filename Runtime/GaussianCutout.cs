// SPDX-License-Identifier: MIT

using System.Linq;
using UnityEditor;
using UnityEngine;

namespace GaussianSplatting.Runtime
{
    public class GaussianCutout : MonoBehaviour
    {
        #region Enums
        public enum Type
        {
            Ellipsoid,
            Box,
        }
        #endregion

        #region Serialized Fields
        [Tooltip("Select the cutout shape (Ellipsoid or Box)")]
        public Type m_Type = Type.Ellipsoid;

        [Tooltip("Invert the cutout region (select inside or outside)")]
        public bool m_Invert = false;
        #endregion

        #region Shader Data
        public struct ShaderData
        {
            public Matrix4x4 matrix;

            public uint typeAndFlags;
        }

        public static ShaderData GetShaderData(GaussianCutout self, Matrix4x4 rendererMatrix)
        {
            ShaderData sd = default;

            if (self && self.isActiveAndEnabled)
            {
                sd = CreateActiveShaderData(self, rendererMatrix);
            }
            else
            {
                sd = CreateInactiveShaderData();
            }

            return sd;
        }

        private static ShaderData CreateActiveShaderData(
            GaussianCutout self,
            Matrix4x4 rendererMatrix
        )
        {
            ShaderData sd = default;
            var tr = self.transform;
            sd.matrix = tr.worldToLocalMatrix * rendererMatrix;
            sd.typeAndFlags = ((uint)self.m_Type) | (self.m_Invert ? 0x100u : 0u);
            return sd;
        }

        private static ShaderData CreateInactiveShaderData()
        {
            ShaderData sd = default;
            sd.typeAndFlags = ~0u;
            return sd;
        }
        #endregion

        #region Editor Gizmos
#if UNITY_EDITOR
        public void OnDrawGizmos()
        {
            Gizmos.matrix = transform.localToWorldMatrix;
            var color = CalculateGizmoColor();
            Gizmos.color = color;
            DrawGizmoShape();
        }

        private Color CalculateGizmoColor()
        {
            var color = Color.magenta;
            color.a = 0.2f;

            if (Selection.Contains(gameObject))
            {
                color.a = 0.9f;
            }
            else
            {
                color.a = CalculateSecondaryAlpha();
            }

            return color;
        }

        private float CalculateSecondaryAlpha()
        {
            var activeGo = Selection.activeGameObject;
            if (activeGo == null)
                return 0.2f;

            var activeSplat = activeGo.GetComponent<GaussianSplatRenderer>();
            if (activeSplat == null)
                return 0.2f;

            if (activeSplat.Cutouts != null && activeSplat.Cutouts.Contains(this))
                return 0.5f;

            return 0.2f;
        }

        private void DrawGizmoShape()
        {
            switch (m_Type)
            {
                case Type.Ellipsoid:
                    DrawEllipsoidGizmo();
                    break;
                case Type.Box:
                    DrawBoxGizmo();
                    break;
            }
        }

        private void DrawEllipsoidGizmo()
        {
            Gizmos.DrawWireSphere(Vector3.zero, 1.0f);
        }

        private void DrawBoxGizmo()
        {
            Gizmos.DrawWireCube(Vector3.zero, Vector3.one * 2);
        }
#endif
        #endregion
    }
}
