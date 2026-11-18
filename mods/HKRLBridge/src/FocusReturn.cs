using System;
using System.Runtime.InteropServices;
using UnityEngine;

namespace HKRLBridge
{
    /// <summary>
    /// The game window takes focus when it opens, whatever the launcher asks. Only the foreground process may
    /// hand focus to another window, so the mod does it: the launcher passes the window that had focus before
    /// the launch (HKRL_RETURN_FOCUS) and the mod gives focus back to it the first time the game has it.
    /// </summary>
    internal static class FocusReturn
    {
        [DllImport("user32.dll")] private static extern bool SetForegroundWindow(IntPtr hWnd);
        [DllImport("user32.dll")] private static extern bool IsWindow(IntPtr hWnd);

        private static IntPtr _target;
        private static double _until;

        internal static void Configure()
        {
            if (!long.TryParse(Environment.GetEnvironmentVariable("HKRL_RETURN_FOCUS"), out long h) || h == 0) return;
            _target = new IntPtr(h);
            _until = Time.realtimeSinceStartupAsDouble + 60.0;
        }

        internal static void Tick()
        {
            if (_target == IntPtr.Zero) return;
            if (Time.realtimeSinceStartupAsDouble > _until || !IsWindow(_target)) { _target = IntPtr.Zero; return; }
            if (!Application.isFocused) return;
            bool ok = SetForegroundWindow(_target);
            Plugin.Log.LogInfo($"returned focus to the previous window: {ok}");
            _target = IntPtr.Zero;
        }
    }
}
