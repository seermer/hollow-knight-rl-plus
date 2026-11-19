using System;
using System.IO;
using BepInEx;
using BepInEx.Logging;
using HarmonyLib;

namespace HKRLBridge
{
    /// <summary>
    /// Entry point. Loaded only by RL launches (an isolated BepInEx tree, see README), so it never runs
    /// in the user's normal game. Every role is off until a client enables it in the handshake; with all
    /// roles off the game behaves as vanilla. Save isolation is the one exception: it is on from launch,
    /// because the game reads its save directory before any client can connect.
    /// </summary>
    [BepInPlugin(Guid, Name, Version)]
    public sealed class Plugin : BaseUnityPlugin
    {
        public const string Guid = "hkrl.bridge";
        public const string Name = "HKRL Bridge";
        public const string Version = "0.3.0";

        internal static ManualLogSource Log;

        private void Awake()
        {
            Log = Logger;
            int port = Config.Bind("Connection", "Port", 47100, "Loopback TCP port (HKRL_PORT overrides).").Value;
            if (int.TryParse(Environment.GetEnvironmentVariable("HKRL_PORT"), out int envPort)) port = envPort;

            bool isolate = Config.Bind("Saves", "Isolate", true, "Redirect save files away from the user's saves.").Value;
            string saveDir = Environment.GetEnvironmentVariable("HKRL_SAVE_DIR");
            if (string.IsNullOrEmpty(saveDir)) saveDir = Path.Combine(Paths.BepInExRootPath, "hkrl_saves");
            if (isolate) SaveIsolation.Enable(saveDir);

            new Harmony(Guid).PatchAll(typeof(Plugin).Assembly);
            Bridge.Start(port);
            FrameMarker.Create();
            FrameShare.Create();
            Log.LogInfo($"{Name} {Version} listening on 127.0.0.1:{port}; saves {(isolate ? saveDir : "not isolated")}");
        }
    }
}
