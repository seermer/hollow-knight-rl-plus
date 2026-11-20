using System;
using System.Collections;
using System.Linq;
using GlobalEnums;
using HarmonyLib;
using Newtonsoft.Json.Linq;
using UnityEngine;
using USceneManager = UnityEngine.SceneManagement.SceneManager;

namespace HKRLBridge
{
    /// <summary>
    /// Reset automation (08 §4.3). Long operations run as jobs advanced once per frame; the request is
    /// answered when the job finishes (or fails / times out), with the frame on which the game was ready.
    /// <list type="bullet">
    /// <item><c>reset.load_save {slot}</c>: from the title menu, load a save slot (of the isolated save dir)
    /// and wait until the hero is in control.</item>
    /// <item><c>reset.boss {scene, level, return_gate?, hp_full?, mp?, charms?}</c>: start a Hall of Gods fight the way
    /// a statue does (boss level 0/1/2 = attuned/ascended/radiant) and wait until the fight is ready. <c>charms</c>
    /// (charm numbers) replaces the equipped charms first; absent keeps the save's.</item>
    /// <item><c>reset.statues</c>: list the statues of the current scene (scene names, return gates).</item>
    /// </list>
    /// Jobs need frames to run, so they are refused while time is step-locked.
    /// </summary>
    internal static class ResetRole
    {
        private static IEnumerator _job;
        private static JObject _req;
        private static double _deadline;

        internal static bool Busy => _job != null;

        internal static void Set(bool on)
        {
            if (!on) Cancel("role disabled");
        }

        internal static void Handle(JObject m, string type)
        {
            switch (type)
            {
                case "reset.load_save":
                    Start(m, LoadSave((int?)m["slot"] ?? 1), (double?)m["timeout_s"] ?? 90);
                    break;
                case "reset.boss":
                    Start(m, Boss(m), (double?)m["timeout_s"] ?? 60);
                    break;
                case "reset.statues":
                    Bridge.Reply(m, new JObject { ["type"] = "reset.statues", ["statues"] = Statues() });
                    break;
                case "reset.hero_hp":   // test hook: set the hero's health (e.g. 1, to test death handling)
                    PlayerData.instance.health = Math.Max(1, (int?)m["hp"] ?? 1);
                    Bridge.Reply(m, new JObject { ["type"] = "reset.hero_hp", ["hp"] = PlayerData.instance.health });
                    break;
                case "reset.cancel":
                    Cancel("cancelled");
                    Bridge.Reply(m, new JObject { ["type"] = "reset.cancelled" });
                    break;
                default:
                    Bridge.Error(m, $"unknown reset message '{type}'");
                    break;
            }
        }

        private static void Start(JObject m, IEnumerator job, double timeoutS)
        {
            if (_job != null) { Bridge.Error(m, "a reset is in progress"); return; }
            if (TimeRole.StepLocked) { Bridge.Error(m, "reset needs frames to run; leave step_locked mode first"); return; }
            _req = m;
            _job = job;
            _deadline = Server.Qpc() + timeoutS;
        }

        private static void Cancel(string why)
        {
            if (_job == null) return;
            InputRole.Forced.Clear();
            Bridge.Error(_req, $"reset aborted: {why}");
            _job = null;
            _req = null;
        }

        /// <summary>Advances the running job by one frame.</summary>
        internal static void Tick()
        {
            if (_job == null) return;
            if (Server.Qpc() > _deadline) { Cancel($"timed out in {Describe()}"); return; }
            try
            {
                if (!Step(_job)) { _job = null; _req = null; }
            }
            catch (Exception e)
            {
                InputRole.Forced.Clear();
                Bridge.Error(_req, $"reset failed: {e.Message}");
                Plugin.Log.LogError(e);
                _job = null;
                _req = null;
            }
        }

        /// <summary>One frame of a job; a yielded IEnumerator runs as a nested job first. False when finished.</summary>
        private static bool Step(IEnumerator job)
        {
            if (job.Current is IEnumerator inner && Step(inner)) return true;
            return job.MoveNext();
        }

        private static string _phase = "";
        private static string Describe()
        {
            var hc = HeroController.instance;
            string hero = hc == null ? "no hero" :
                $"accepting_input={hc.acceptingInput} in_position={Traverse.Create(hc).Field<bool>("isHeroInPosition").Value} " +
                $"dead={hc.cState?.dead} transitioning={hc.cState?.transitioning} at_bench={PlayerData.instance?.atBench} " +
                $"in_transition={GameManager.instance?.IsInSceneTransition}";
            return $"phase '{_phase}' (scene {USceneManager.GetActiveScene().name}, state {GameManager.instance?.gameState}, {hero})";
        }

        private static bool SceneSettled()
        {
            var gm = GameManager.instance;
            return gm != null && HeroController.instance != null && gm.gameState == GameState.PLAYING && !gm.IsInSceneTransition;
        }

        // ---- jobs ---------------------------------------------------------------------------------------

        private static IEnumerator LoadSave(int slot)
        {
            _phase = "waiting for the title menu";
            while (!AtTitleMenu()) yield return null;
            _phase = "loading the save";
            GameManager.instance.LoadGameFromUI(slot);
            while (!SceneSettled()) yield return null;

            // A save starts the hero sitting on its bench; stand up the way a player would.
            _phase = "getting up from the bench";
            for (int attempt = 0; attempt < 15 && !HeroReady(); attempt++)
            {
                if (PlayerData.instance.atBench)
                {
                    InputRole.Forced["jump"] = 1f;
                    yield return Wait(0.1);
                    InputRole.Forced.Remove("jump");
                }
                yield return Wait(1.0);
            }
            while (!HeroReady()) yield return null;
            Bridge.Reply(_req, new JObject { ["type"] = "reset.ready", ["scene"] = USceneManager.GetActiveScene().name });
        }

        private static IEnumerator Boss(JObject m)
        {
            string scene = (string)m["scene"] ?? throw new ArgumentException("scene is required");
            int level = (int?)m["level"] ?? 0;
            string returnGate = (string)m["return_gate"];
            bool hpFull = (bool?)m["hp_full"] ?? true;
            int? mp = (int?)m["mp"];
            int[] charms = (m["charms"] as JArray)?.Select(t => (int)t).ToArray();   // null: keep the save's
            if (!Application.CanStreamedLevelBeLoaded(scene)) throw new ArgumentException($"scene '{scene}' does not exist");

            _phase = "waiting until a transition is possible";
            // A dying or winning hero is already on its way back from the dream; let that finish first. After a
            // Godhome death the hero respawns at the save's bench and waits for a button press to get up (M2), so
            // once the scene has settled and the hero still takes no input, press jump the way a player would.
            double stuckSince = -1;
            while (!HeroReady() || GameManager.instance.gameState != GameState.PLAYING)
            {
                if (SceneSettled() && !HeroReady())
                {
                    if (stuckSince < 0) stuckSince = Time.realtimeSinceStartupAsDouble;
                    if (Time.realtimeSinceStartupAsDouble - stuckSince > 1.5)
                    {
                        _phase = "getting the hero up";
                        InputRole.Forced["jump"] = 1f;
                        yield return Wait(0.1);
                        InputRole.Forced.Remove("jump");
                        yield return Wait(1.0);
                        continue;
                    }
                }
                else stuckSince = -1;
                yield return null;
            }
            _phase = "waiting until a transition is possible";

            if (charms != null) SetCharms(charms);   // before the fight loads, so it starts with them

            _phase = "starting the transition";
            StaticVariableList.SetValue("bossSceneToLoad", scene);
            if (returnGate != null) PlayerData.instance.bossReturnEntryGate = returnGate;
            BossSceneController.SetupEvent = self =>
            {
                self.BossLevel = level;
                Traverse.Create(self).Property("DreamReturnEvent").SetValue("DREAM RETURN");
            };
            GameManager.instance.BeginSceneTransition(new GameManager.SceneLoadInfo
            {
                SceneName = scene,
                EntryGateName = "door_dreamEnter",
                EntryDelay = 0f,
                Visualization = GameManager.SceneLoadVisualizations.GodsAndGlory,
                PreventCameraFadeOut = true,
                WaitForSceneTransitionCameraFade = false,
                AlwaysUnloadUnusedAssets = false,
            });

            _phase = "loading the boss scene";
            while (USceneManager.GetActiveScene().name != scene || BossSceneController.Instance == null || !HeroReady())
                yield return null;

            var hc = HeroController.instance;
            if (hpFull) hc.MaxHealth();
            if (mp != null) hc.SetMPCharge(mp.Value);
            var bosses = new JArray();
            foreach (var hm in BossSceneController.Instance.bosses ?? Array.Empty<HealthManager>())
                if (hm != null) bosses.Add(new JObject { ["id"] = hm.GetInstanceID(), ["name"] = hm.gameObject.name, ["hp"] = hm.hp });
            Bridge.Reply(_req, new JObject
            {
                ["type"] = "reset.ready", ["scene"] = scene, ["level"] = level, ["bosses"] = bosses,
                ["charms"] = new JArray(EquippedCharms()),
            });
        }

        /// <summary>Equips exactly <paramref name="ids"/> (charm numbers 1-40), the way closing the charm menu
        /// applies a change: notches recounted, the hero's stats updated, charm effects told to check again.</summary>
        private static void SetCharms(int[] ids)
        {
            var pd = PlayerData.instance;
            for (int i = 1; i <= 40; i++) pd.SetBool($"equippedCharm_{i}", false);
            pd.equippedCharms.Clear();
            foreach (int id in ids)
            {
                pd.SetBool($"equippedCharm_{id}", true);
                pd.equippedCharms.Add(id);
            }
            pd.CalculateNotchesUsed();
            pd.overcharmed = pd.charmSlotsFilled > pd.charmSlots;
            HeroController.instance.CharmUpdate();
            PlayMakerFSM.BroadcastEvent("CHARM EQUIP CHECK");
            PlayMakerFSM.BroadcastEvent("CHARM INDICATOR CHECK");
        }

        private static int[] EquippedCharms() =>
            Enumerable.Range(1, 40).Where(i => PlayerData.instance.GetBool($"equippedCharm_{i}")).ToArray();

        /// <summary>Waits wall-clock seconds (frame rates vary too much for frame counts).</summary>
        private static IEnumerator Wait(double seconds)
        {
            double until = Time.realtimeSinceStartupAsDouble + seconds;
            while (Time.realtimeSinceStartupAsDouble < until) yield return null;
        }

        // ---- state predicates ----------------------------------------------------------------------------

        private static bool AtTitleMenu()
        {
            var gm = GameManager.instance;
            var ui = UIManager.instance;
            return gm != null && ui != null && gm.gameState == GameState.MAIN_MENU && ui.uiState == UIState.MAIN_MENU_HOME;
        }

        private static bool HeroReady()
        {
            var gm = GameManager.instance;
            var hc = HeroController.instance;
            if (gm == null || hc == null || gm.IsInSceneTransition) return false;
            if (gm.gameState != GameState.PLAYING) return false;
            if (hc.cState == null || hc.cState.dead || hc.cState.transitioning) return false;
            return hc.acceptingInput && Traverse.Create(hc).Field<bool>("isHeroInPosition").Value;
        }

        private static JArray Statues()
        {
            var arr = new JArray();
            foreach (var s in UnityEngine.Object.FindObjectsByType<BossStatue>(FindObjectsSortMode.None).OrderBy(s => s.name))
            {
                arr.Add(new JObject
                {
                    ["name"] = s.name,
                    ["scene"] = s.bossScene == null ? null : s.bossScene.sceneName,
                    ["dream_scene"] = s.dreamBossScene == null ? null : s.dreamBossScene.sceneName,
                    ["return_gate"] = s.dreamReturnGate == null ? null : s.dreamReturnGate.name,
                    ["state_pd"] = s.statueStatePD,
                });
            }
            return arr;
        }
    }
}
