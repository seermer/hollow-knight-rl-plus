using System.Collections.Generic;
using System.IO;
using System.Reflection;
using System.Reflection.Emit;
using HarmonyLib;
using UnityEngine;

namespace HKRLBridge
{
    /// <summary>
    /// Points the desktop platform's save directory (save slots and shared.dat) at an RL-only folder, so RL
    /// launches can never overwrite the user's saves or sync to their cloud storage.
    /// </summary>
    internal static class SaveIsolation
    {
        internal static string Dir { get; private set; }

        internal static void Enable(string dir)
        {
            Directory.CreateDirectory(dir);
            Dir = dir;
        }

        internal static string SaveDir() => Dir ?? Application.persistentDataPath;
    }

    [HarmonyPatch(typeof(DesktopPlatform), "Awake")]
    internal static class DesktopPlatformAwakePatch
    {
        private static readonly MethodInfo PersistentDataPath =
            AccessTools.PropertyGetter(typeof(Application), nameof(Application.persistentDataPath));

        private static IEnumerable<CodeInstruction> Transpiler(IEnumerable<CodeInstruction> code)
        {
            int replaced = 0;
            foreach (var ins in code)
            {
                if (ins.Calls(PersistentDataPath))
                {
                    replaced++;
                    yield return new CodeInstruction(OpCodes.Call, AccessTools.Method(typeof(SaveIsolation), nameof(SaveIsolation.SaveDir)));
                }
                else yield return ins;
            }
            if (replaced != 1) Plugin.Log.LogError($"Save isolation: expected one persistentDataPath read in DesktopPlatform.Awake, found {replaced}");
        }

        /// <summary>Fail closed: if the redirect did not take, quit before the game can touch the user's saves.</summary>
        private static void Postfix(DesktopPlatform __instance)
        {
            if (SaveIsolation.Dir == null) return;
            var actual = Traverse.Create(__instance).Field<string>("saveDirPath").Value;
            if (actual != SaveIsolation.Dir)
            {
                Plugin.Log.LogFatal($"Save isolation failed (save dir is {actual}); quitting to protect the user's saves.");
                Application.Quit(3);
            }
        }
    }
}
