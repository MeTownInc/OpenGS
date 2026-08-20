// SPDX-License-Identifier: MIT

using GaussianSplatting.Runtime;
using UnityEditor;
using UnityEditor.EditorTools;
using UnityEngine;

namespace GaussianSplatting.Editor
{
    [EditorTool("Gaussian Move Tool", typeof(GaussianSplatRenderer), typeof(GaussianToolContext))]
    internal class GaussianMoveTool : GaussianTool
    {
        #region Public Methods
        public override void OnToolGUI(EditorWindow window)
        {
            var gaussianSplatRenderer = GetRenderer();
            if (!gaussianSplatRenderer || !CanBeEdited() || !HasSelection())
                return;

            var transform = gaussianSplatRenderer.transform;

            EditorGUI.BeginChangeCheck();

            var selectionCenterLocal = GetSelectionCenterLocal();

            var selectionCenterWorld = transform.TransformPoint(selectionCenterLocal);

            var newPositionWorld = Handles.DoPositionHandle(
                selectionCenterWorld,
                Tools.handleRotation
            );

            if (EditorGUI.EndChangeCheck())
            {
                var newPositionLocal = transform.InverseTransformPoint(newPositionWorld);

                var wasModified = gaussianSplatRenderer.editModified;

                gaussianSplatRenderer.EditTranslateSelection(
                    newPositionLocal - selectionCenterLocal
                );

                if (!wasModified)
                    GaussianSplatRendererEditor.RepaintAll();

                Event.current.Use();
            }
        }
        #endregion
    }
}
