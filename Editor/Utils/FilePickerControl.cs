// SPDX-License-Identifier: MIT

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.Experimental;
using UnityEngine;

namespace GaussianSplatting.Editor.Utils
{
    public class FilePickerControl
    {
        #region Constants
        private const string kLastPathPref = "nesnausk.utils.FilePickerLastPath";

        private const int kIconSize = 15;

        private const int kRecentPathsCount = 20;

        private static readonly int kPathFieldControlID = "FilePickerPathField".GetHashCode();
        #endregion

        #region Static Properties
        private static Texture2D s_FolderIcon =>
            EditorGUIUtility.FindTexture(EditorResources.emptyFolderIconName);

        private static Texture2D s_FileIcon =>
            EditorGUIUtility.FindTexture(EditorResources.folderIconName);

        private static GUIStyle s_StyleTextFieldText;

        private static GUIStyle s_StyleTextFieldDropdown;
        #endregion

        #region Private Fields
        private readonly Dictionary<string, PreviousPaths> m_PreviousPaths = new();
        #endregion

        #region Public Static Methods
        public static string PathToDisplayString(string path)
        {
            if (string.IsNullOrWhiteSpace(path))
                return "<none>";

            path = path.Replace('\\', '/');
            string[] parts = path.Split('/');

            var baseName = Path.GetFileNameWithoutExtension(parts[^1]).ToLowerInvariant();
            if (baseName != "point_cloud" && baseName != "splat" && baseName != "input")
                return parts[^1];

            if (parts.Length >= 4)
                path = string.Join('/', parts.TakeLast(4));

            path = path.Replace('/', '-');
            return path;
        }
        #endregion

        #region Nested Classes
        private class PreviousPaths
        {
            public List<string> paths;

            public GUIContent[] content;

            public PreviousPaths(List<string> paths)
            {
                this.paths = paths;
                UpdateContent();
            }

            public void UpdateContent()
            {
                this.content = paths.Select(p => new GUIContent(PathToDisplayString(p))).ToArray();
            }
        }
        #endregion

        #region Private Methods
        private void PopulatePreviousPaths(string nameKey)
        {
            if (m_PreviousPaths.ContainsKey(nameKey))
                return;

            List<string> prevPaths = new();
            for (int i = 0; i < kRecentPathsCount; ++i)
            {
                string path = EditorPrefs.GetString($"{kLastPathPref}-{nameKey}-{i}");
                if (!string.IsNullOrWhiteSpace(path))
                    prevPaths.Add(path);
            }
            m_PreviousPaths.Add(nameKey, new PreviousPaths(prevPaths));
        }

        private void UpdatePreviousPaths(string nameKey, string path)
        {
            if (!m_PreviousPaths.ContainsKey(nameKey))
            {
                m_PreviousPaths.Add(nameKey, new PreviousPaths(new List<string>()));
            }

            var prevPaths = m_PreviousPaths[nameKey];
            prevPaths.paths.Remove(path);
            prevPaths.paths.Insert(0, path);

            while (prevPaths.paths.Count > kRecentPathsCount)
                prevPaths.paths.RemoveAt(prevPaths.paths.Count - 1);

            prevPaths.UpdateContent();

            for (int i = 0; i < prevPaths.paths.Count; ++i)
            {
                EditorPrefs.SetString($"{kLastPathPref}-{nameKey}-{i}", prevPaths.paths[i]);
            }
        }

        private static bool CheckPath(string path, bool isFolder)
        {
            if (string.IsNullOrWhiteSpace(path))
                return false;

            if (isFolder)
            {
                return Directory.Exists(path);
            }
            else
            {
                return File.Exists(path);
            }
        }

        private static string PathAbsToStorage(string path)
        {
            path = path.Replace('\\', '/');
            var dataPath = Application.dataPath;

            if (path.StartsWith(dataPath, StringComparison.Ordinal))
            {
                path = Path.GetRelativePath($"{dataPath}/..", path);
                path = path.Replace('\\', '/');
            }

            return path;
        }

        private bool CheckAndSetNewPath(ref string path, string nameKey, bool isFolder)
        {
            path = PathAbsToStorage(path);

            if (CheckPath(path, isFolder))
            {
                EditorPrefs.SetString($"{kLastPathPref}-{nameKey}", path);
                UpdatePreviousPaths(nameKey, path);
                GUI.changed = true;
                Event.current.Use();
                return true;
            }

            return false;
        }
        #endregion

        #region GUI Helper Methods
        private string PreviousPathsDropdown(
            Rect position,
            string value,
            string nameKey,
            bool isFolder
        )
        {
            PopulatePreviousPaths(nameKey);

            if (string.IsNullOrWhiteSpace(value))
                value = EditorPrefs.GetString($"{kLastPathPref}-{nameKey}");

            m_PreviousPaths.TryGetValue(nameKey, out var prevPaths);

            EditorGUI.BeginDisabledGroup(prevPaths == null || prevPaths.paths.Count == 0);
            EditorGUI.BeginChangeCheck();
            int oldIndent = EditorGUI.indentLevel;
            EditorGUI.indentLevel = 0;
            int parameterIndex = EditorGUI.Popup(
                position,
                GUIContent.none,
                -1,
                prevPaths.content,
                s_StyleTextFieldDropdown
            );
            if (EditorGUI.EndChangeCheck() && parameterIndex < prevPaths.paths.Count)
            {
                string newValue = prevPaths.paths[parameterIndex];
                if (CheckAndSetNewPath(ref newValue, nameKey, isFolder))
                    value = newValue;
            }
            EditorGUI.indentLevel = oldIndent;
            EditorGUI.EndDisabledGroup();
            return value;
        }
        #endregion

        #region Public Methods
        public string PathFieldGUI(
            Rect position,
            GUIContent label,
            string value,
            string extension,
            string nameKey
        )
        {
            s_StyleTextFieldText ??= new GUIStyle("TextFieldDropDownText");
            s_StyleTextFieldDropdown ??= new GUIStyle("TextFieldDropdown");
            bool isFolder = extension == null;

            int controlId = GUIUtility.GetControlID(
                kPathFieldControlID,
                FocusType.Keyboard,
                position
            );
            Rect fullRect = EditorGUI.PrefixLabel(position, controlId, label);
            Rect textRect = new Rect(
                fullRect.x,
                fullRect.y,
                fullRect.width - s_StyleTextFieldDropdown.fixedWidth,
                fullRect.height
            );
            Rect dropdownRect = new Rect(
                textRect.xMax,
                fullRect.y,
                s_StyleTextFieldDropdown.fixedWidth,
                fullRect.height
            );
            Rect iconRect = new Rect(
                textRect.xMax - kIconSize,
                textRect.y,
                kIconSize,
                textRect.height
            );

            value = PreviousPathsDropdown(dropdownRect, value, nameKey, isFolder);
            string displayText = PathToDisplayString(value);

            Event evt = Event.current;
            switch (evt.type)
            {
                case EventType.KeyDown:
                    HandleKeyDownEvent(evt, controlId, ref value, nameKey);
                    break;
                case EventType.Repaint:
                    HandleRepaintEvent(textRect, iconRect, displayText, controlId, isFolder);
                    break;
                case EventType.MouseDown:
                    HandleMouseDownEvent(
                        evt,
                        textRect,
                        iconRect,
                        ref value,
                        nameKey,
                        isFolder,
                        extension,
                        controlId
                    );
                    break;
                case EventType.DragUpdated:
                case EventType.DragPerform:
                    HandleDragEvent(evt, textRect, ref value, nameKey, isFolder);
                    break;
                case EventType.DragExited:
                    HandleDragExitedEvent();
                    break;
            }

            return value;
        }
        #endregion

        #region Event Handlers
        private void HandleKeyDownEvent(Event evt, int controlId, ref string value, string nameKey)
        {
            if (GUIUtility.keyboardControl == controlId)
            {
                if (evt.keyCode is KeyCode.Backspace or KeyCode.Delete)
                {
                    value = null;
                    EditorPrefs.SetString($"{kLastPathPref}-{nameKey}", "");
                    GUI.changed = true;
                    evt.Use();
                }
            }
        }

        private void HandleRepaintEvent(
            Rect textRect,
            Rect iconRect,
            string displayText,
            int controlId,
            bool isFolder
        )
        {
            s_StyleTextFieldText.Draw(
                textRect,
                new GUIContent(displayText),
                controlId,
                DragAndDrop.activeControlID == controlId
            );
            GUI.DrawTexture(iconRect, isFolder ? s_FolderIcon : s_FileIcon, ScaleMode.ScaleToFit);
        }

        private void HandleMouseDownEvent(
            Event evt,
            Rect textRect,
            Rect iconRect,
            ref string value,
            string nameKey,
            bool isFolder,
            string extension,
            int controlId
        )
        {
            if (evt.button != 0 || !GUI.enabled)
                return;

            if (textRect.Contains(evt.mousePosition))
            {
                if (iconRect.Contains(evt.mousePosition))
                {
                    if (string.IsNullOrWhiteSpace(value))
                        value = EditorPrefs.GetString($"{kLastPathPref}-{nameKey}");

                    string newPath = OpenFileOrFolderDialog(value, isFolder, extension);
                    if (CheckAndSetNewPath(ref newPath, nameKey, isFolder))
                    {
                        value = newPath;
                        GUI.changed = true;
                        evt.Use();
                    }
                }
                else if (File.Exists(value) || Directory.Exists(value))
                {
                    EditorUtility.RevealInFinder(value);
                }
                GUIUtility.keyboardControl = controlId;
            }
        }

        private void HandleDragEvent(
            Event evt,
            Rect textRect,
            ref string value,
            string nameKey,
            bool isFolder
        )
        {
            if (textRect.Contains(evt.mousePosition) && GUI.enabled)
            {
                if (DragAndDrop.paths.Length > 0)
                {
                    DragAndDrop.visualMode = DragAndDropVisualMode.Generic;
                    string path = DragAndDrop.paths[0];
                    path = PathAbsToStorage(path);

                    if (CheckPath(path, isFolder))
                    {
                        if (evt.type == EventType.DragPerform)
                        {
                            UpdatePreviousPaths(nameKey, path);
                            value = path;
                            GUI.changed = true;
                            DragAndDrop.AcceptDrag();
                            DragAndDrop.activeControlID = 0;
                        }
                        else
                            DragAndDrop.activeControlID = GUIUtility.GetControlID(
                                kPathFieldControlID,
                                FocusType.Keyboard,
                                textRect
                            );
                    }
                    else
                        DragAndDrop.visualMode = DragAndDropVisualMode.Rejected;
                    evt.Use();
                }
            }
        }

        private void HandleDragExitedEvent()
        {
            if (GUI.enabled)
            {
                HandleUtility.Repaint();
            }
        }

        private string OpenFileOrFolderDialog(string currentPath, bool isFolder, string extension)
        {
            string openToPath = string.Empty;

            if (isFolder)
            {
                if (Directory.Exists(currentPath))
                    openToPath = currentPath;
                return EditorUtility.OpenFolderPanel("Select folder", openToPath, "");
            }
            else
            {
                if (File.Exists(currentPath))
                    openToPath = Path.GetDirectoryName(currentPath);
                return EditorUtility.OpenFilePanel("Select file", openToPath, extension);
            }
        }
        #endregion
    }
}
