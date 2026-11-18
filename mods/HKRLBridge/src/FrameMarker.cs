using UnityEngine;

namespace HKRLBridge
{
    /// <summary>
    /// Draws the frame counter into the bottom-right corner of every rendered frame, so a captured image
    /// can be matched to its exact game frame (and so to its signal snapshot and events). On only while a
    /// client has roles enabled and asked for it (hello option <c>frame_marker</c>).
    ///
    /// Layout, right-aligned on the bottom row of the screen, cells of <see cref="Cell"/> x <see cref="Cell"/>
    /// pixels, left to right: a white guard cell, a black guard cell, then <see cref="Bits"/> cells holding
    /// <c>Time.frameCount mod 2^Bits</c>, most significant bit first (white = 1).
    /// </summary>
    internal sealed class FrameMarker : MonoBehaviour
    {
        internal const int Cell = 4;
        internal const int Bits = 16;

        internal static void Create()
        {
            var go = new GameObject("HKRL FrameMarker");
            DontDestroyOnLoad(go);
            go.hideFlags = HideFlags.HideAndDontSave;
            var marker = go.AddComponent<FrameMarker>();
            marker.useGUILayout = false;
        }

        private void OnGUI()
        {
            if (Event.current.type != EventType.Repaint || !Bridge.Opt.FrameMarker || Bridge.Roles.Count == 0) return;
            GUI.depth = -10000;   // on top of the game's own GUI
            int n = Bits + 2;
            int x0 = Screen.width - n * Cell, y = Screen.height - Cell;
            int value = Time.frameCount & ((1 << Bits) - 1);
            var saved = GUI.color;
            for (int i = 0; i < n; i++)
            {
                bool white = i == 0 || (i >= 2 && ((value >> (Bits - 1 - (i - 2))) & 1) == 1);
                GUI.color = white ? Color.white : Color.black;
                GUI.DrawTexture(new Rect(x0 + i * Cell, y, Cell, Cell), Texture2D.whiteTexture);
            }
            GUI.color = saved;
        }
    }
}
