// SPDX-License-Identifier: MIT

using System;
using GaussianSplatting.Runtime;
using UnityEditor;
using UnityEditor.EditorTools;
using UnityEngine;

namespace GaussianSplatting.Editor
{
    [EditorToolContext("GaussianSplats", typeof(GaussianSplatRenderer)), Icon(k_IconPath)]
    class GaussianToolContext : EditorToolContext
    {
        #region Constants
        private const string k_IconPath =
            "Packages/ai.evova.opengs/Editor/Icons/GaussianContext.png";
        #endregion

        #region Private Fields
        private Vector2 m_MouseStartDragPos;
        #endregion

        #region Tool Management
        protected override Type GetEditorToolType(Tool tool)
        {
            switch (tool)
            {
                case Tool.Move:
                    return typeof(GaussianMoveTool);
                // case Tool.Rotate:
                // case Tool.Scale:
                default:
                    return null;
            }
        }

        public override void OnWillBeDeactivated()
        {
            var gs = target as GaussianSplatRenderer;
            if (!gs)
                return;
            gs.EditDeselectAll();
        }
        #endregion

        #region Keyboard Commands
        /// <param name="gs">Gaussian Splat Renderer</param>
        private static void HandleKeyboardCommands(Event evt, GaussianSplatRenderer gs)
        {
            if (evt.type != EventType.ValidateCommand && evt.type != EventType.ExecuteCommand)
                return;

            bool execute = evt.type == EventType.ExecuteCommand;
            ProcessKeyboardCommand(evt, gs, execute);
        }

        /// <param name="gs">Gaussian Splat Renderer</param>
        private static void ProcessKeyboardCommand(
            Event evt,
            GaussianSplatRenderer gs,
            bool execute
        )
        {
            switch (evt.commandName)
            {
                case "SoftDelete":
                case "Delete":
                    HandleDeleteCommand(gs, execute);
                    evt.Use();
                    break;
                case "SelectAll":
                    HandleSelectAllCommand(gs, execute);
                    evt.Use();
                    break;
                case "DeselectAll":
                    HandleDeselectAllCommand(gs, execute);
                    evt.Use();
                    break;
                case "InvertSelection":
                    HandleInvertSelectionCommand(gs, execute);
                    evt.Use();
                    break;
            }
        }

        /// <param name="gs">Gaussian Splat Renderer</param>
        private static void HandleDeleteCommand(GaussianSplatRenderer gs, bool execute)
        {
            if (execute)
            {
                gs.EditDeleteSelected();
                GaussianSplatRendererEditor.RepaintAll();
            }
        }

        /// <param name="gs">Gaussian Splat Renderer</param>
        private static void HandleSelectAllCommand(GaussianSplatRenderer gs, bool execute)
        {
            if (execute)
            {
                gs.EditSelectAll();
                GaussianSplatRendererEditor.RepaintAll();
            }
        }

        /// <param name="gs">Gaussian Splat Renderer</param>
        private static void HandleDeselectAllCommand(GaussianSplatRenderer gs, bool execute)
        {
            if (execute)
            {
                gs.EditDeselectAll();
                GaussianSplatRendererEditor.RepaintAll();
            }
        }

        /// <param name="gs">Gaussian Splat Renderer</param>
        private static void HandleInvertSelectionCommand(GaussianSplatRenderer gs, bool execute)
        {
            if (execute)
            {
                gs.EditInvertSelection();
                GaussianSplatRendererEditor.RepaintAll();
            }
        }
        #endregion

        #region GUI Management
        private static bool IsViewToolActive()
        {
            return Tools.viewToolActive
                || Tools.current == Tool.View
                || (Event.current != null && Event.current.alt);
        }

        public override void OnToolGUI(EditorWindow window)
        {
            if (!(window is SceneView sceneView))
                return;
            var gs = target as GaussianSplatRenderer;
            if (!gs)
                return;

            GaussianSplatRendererEditor.BumpGUICounter();

            int id = GUIUtility.GetControlID(FocusType.Passive);
            Event evt = Event.current;
            HandleKeyboardCommands(evt, gs);

            ProcessGUIEvents(evt, gs, sceneView, id);
        }

        /// <param name="gs">Gaussian Splat Renderer</param>
        private void ProcessGUIEvents(
            Event evt,
            GaussianSplatRenderer gs,
            SceneView sceneView,
            int id
        )
        {
            var evtType = evt.GetTypeForControl(id);
            switch (evtType)
            {
                case EventType.Layout:
                    HandleLayoutEvent(id);
                    break;
                case EventType.MouseDown:
                    HandleMouseDownEvent(evt, gs, id);
                    break;
                case EventType.MouseDrag:
                    HandleMouseDragEvent(evt, gs, sceneView, id);
                    break;
                case EventType.MouseUp:
                    HandleMouseUpEvent(evt, id);
                    break;
                case EventType.Repaint:
                    HandleRepaintEvent(evt, gs, id);
                    break;
            }
        }

        private static void HandleLayoutEvent(int id)
        {
            HandleUtility.AddDefaultControl(id);
        }

        /// <param name="gs">Gaussian Splat Renderer</param>
        private void HandleMouseDownEvent(Event evt, GaussianSplatRenderer gs, int id)
        {
            if (IsViewToolActive())
                return;

            if (HandleUtility.nearestControl == id && evt.button == 0)
            {
                ProcessMouseDownSelection(evt, gs, id);
            }
        }

        /// <param name="gs">Gaussian Splat Renderer</param>
        private void ProcessMouseDownSelection(Event evt, GaussianSplatRenderer gs, int id)
        {
            if (!evt.shift && !EditorGUI.actionKey && !evt.control)
                gs.EditDeselectAll();

            gs.EditStoreSelectionMouseDown();
            GaussianSplatRendererEditor.RepaintAll();

            GUIUtility.hotControl = id;
            m_MouseStartDragPos = evt.mousePosition;
            evt.Use();
        }

        /// <param name="gs">Gaussian Splat Renderer</param>
        private void HandleMouseDragEvent(
            Event evt,
            GaussianSplatRenderer gs,
            SceneView sceneView,
            int id
        )
        {
            if (GUIUtility.hotControl == id && evt.button == 0)
            {
                Rect rect = FromToRect(m_MouseStartDragPos, evt.mousePosition);
                Vector2 rectMin = HandleUtility.GUIPointToScreenPixelCoordinate(rect.min);
                Vector2 rectMax = HandleUtility.GUIPointToScreenPixelCoordinate(rect.max);
                gs.EditUpdateSelection(rectMin, rectMax, sceneView.camera, evt.control);
                GaussianSplatRendererEditor.RepaintAll();
                evt.Use();
            }
        }

        private void HandleMouseUpEvent(Event evt, int id)
        {
            if (GUIUtility.hotControl == id && evt.button == 0)
            {
                m_MouseStartDragPos = Vector2.zero;
                GUIUtility.hotControl = 0;
                evt.Use();
            }
        }

        /// <param name="gs">Gaussian Splat Renderer</param>
        private void HandleRepaintEvent(Event evt, GaussianSplatRenderer gs, int id)
        {
            DrawCutoutGizmos(gs);
            DrawSelectionBounds(gs);
            DrawDragRectangle(evt, id);
        }

        /// <param name="gs">Gaussian Splat Renderer</param>
        private static void DrawCutoutGizmos(GaussianSplatRenderer gs)
        {
            Handles.color = new Color(1, 0, 1, 0.7f);
            var prevMatrix = Handles.matrix;

            foreach (var cutout in gs.Cutouts)
            {
                if (!cutout)
                    continue;

                Handles.matrix = cutout.transform.localToWorldMatrix;
                DrawCutoutGizmo(cutout);
            }

            Handles.matrix = prevMatrix;
        }

        private static void DrawCutoutGizmo(GaussianCutout cutout)
        {
            switch (cutout.m_Type)
            {
                case GaussianCutout.Type.Ellipsoid:
                    Handles.DrawWireDisc(Vector3.zero, Vector3.up, 1.0f);
                    Handles.DrawWireDisc(Vector3.zero, Vector3.right, 1.0f);
                    Handles.DrawWireDisc(Vector3.zero, Vector3.forward, 1.0f);
                    break;
                case GaussianCutout.Type.Box:
                    Handles.DrawWireCube(Vector3.zero, Vector3.one * 2);
                    break;
            }
        }

        /// <param name="gs">Gaussian Splat Renderer</param>
        private static void DrawSelectionBounds(GaussianSplatRenderer gs)
        {
            if (gs.editSelectedSplats > 0)
            {
                var selBounds = GaussianSplatRendererEditor.TransformBounds(
                    gs.transform,
                    gs.editSelectedBounds
                );
                Handles.DrawWireCube(selBounds.center, selBounds.size);
            }
        }

        private void DrawDragRectangle(Event evt, int id)
        {
            if (GUIUtility.hotControl == id && evt.mousePosition != m_MouseStartDragPos)
            {
                GUIStyle style = "SelectionRect";
                Handles.BeginGUI();
                style.Draw(
                    FromToRect(m_MouseStartDragPos, evt.mousePosition),
                    false,
                    false,
                    false,
                    false
                );
                Handles.EndGUI();
            }
        }
        #endregion

        #region Utility Methods
        private static Rect FromToRect(Vector2 from, Vector2 to)
        {
            if (from.x > to.x)
                (from.x, to.x) = (to.x, from.x);
            if (from.y > to.y)
                (from.y, to.y) = (to.y, from.y);
            return new Rect(from.x, from.y, to.x - from.x, to.y - from.y);
        }
        #endregion
    }
}
