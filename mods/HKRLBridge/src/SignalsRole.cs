using System;
using HarmonyLib;
using Newtonsoft.Json.Linq;
using UnityEngine;
using UnityEngine.SceneManagement;
using USceneManager = UnityEngine.SceneManagement.SceneManager;

namespace HKRLBridge
{
    /// <summary>
    /// Per-frame signal snapshots and discrete events. Snapshots are published at the end of a frame, so
    /// a snapshot stamped with frame F describes the state that frame F renders. Everything here is
    /// privileged information (08 §5); the Python side tags it so.
    /// </summary>
    internal static class SignalsRole
    {
        private static int _every;          // 0 = not subscribed
        private static bool _enemies = true;
        private static int _lastFrame = -1;

        internal static void Set(bool on)
        {
            _every = 0;
            if (on) USceneManager.activeSceneChanged += OnScene;
            else USceneManager.activeSceneChanged -= OnScene;
        }

        internal static void Handle(JObject m, string type)
        {
            switch (type)
            {
                case "signals.subscribe":
                    _every = Math.Max(1, (int?)m["every"] ?? 1);
                    _enemies = (bool?)m["enemies"] ?? true;
                    Bridge.Reply(m, new JObject { ["type"] = "signals.subscribed", ["every"] = _every });
                    break;
                case "signals.unsubscribe":
                    _every = 0;
                    Bridge.Reply(m, new JObject { ["type"] = "signals.subscribed", ["every"] = 0 });
                    break;
                case "signals.snapshot":
                    Bridge.Reply(m, Snapshot());
                    break;
                default:
                    Bridge.Error(m, $"unknown signals message '{type}'");
                    break;
            }
        }

        internal static void Publish()
        {
            Death.Alive();
            if (_every <= 0 || !Bridge.Roles.Contains("signals") || !Bridge.Server.Connected) return;
            int f = Time.frameCount;
            if (f == _lastFrame || f % _every != 0) return;
            _lastFrame = f;
            Bridge.Send(Snapshot());
        }

        private static JObject Snapshot()
        {
            var msg = new JObject
            {
                ["type"] = "signals",
                ["time"] = Time.timeAsDouble,
                ["time_scale"] = Time.timeScale,
                ["scene"] = USceneManager.GetActiveScene().name,
                ["hero"] = Hero(),
                ["input"] = InputRole.Pressed(),
            };
            if (_enemies) msg["enemies"] = Enemies();
            return msg;
        }

        private static JToken Hero()
        {
            var hc = HeroController.instance;
            var pd = PlayerData.instance;
            if (hc == null || pd == null) return null;
            var pos = hc.transform.position;
            var rb = hc.GetComponent<Rigidbody2D>();
            return new JObject
            {
                ["hp"] = pd.health,
                ["hp_max"] = pd.maxHealth,
                ["hp_blue"] = pd.healthBlue,
                ["mp"] = pd.MPCharge,
                ["mp_reserve"] = pd.MPReserve,
                ["x"] = pos.x,
                ["y"] = pos.y,
                ["vx"] = rb == null ? 0f : rb.linearVelocity.x,
                ["vy"] = rb == null ? 0f : rb.linearVelocity.y,
                ["state"] = hc.hero_state.ToString(),
                ["dead"] = hc.cState != null && hc.cState.dead,
                ["accepting_input"] = hc.acceptingInput,
            };
        }

        private static JArray Enemies()
        {
            var arr = new JArray();
            foreach (var hm in UnityEngine.Object.FindObjectsByType<HealthManager>(FindObjectsSortMode.None))
            {
                if (hm == null || !hm.isActiveAndEnabled) continue;
                var p = hm.transform.position;
                arr.Add(new JObject { ["id"] = hm.GetInstanceID(), ["name"] = hm.gameObject.name, ["hp"] = hm.hp, ["x"] = p.x, ["y"] = p.y });
            }
            return arr;
        }

        private static void OnScene(Scene from, Scene to) => Bridge.Event("scene", new JObject { ["scene"] = to.name });
    }

    /// <summary>
    /// One <c>hero_died</c> event per life. Godhome boss fights never call <c>HeroController.Die</c>: the
    /// fatal hit leaves health at 0 and the game returns the hero from the dream (M2 finding), so the event
    /// is sent when a hit leaves no health, and from <c>Die</c> where the game does call it.
    /// </summary>
    internal static class Death
    {
        private static bool _sent;

        internal static void Died(string cause)
        {
            if (_sent) return;
            _sent = true;
            Bridge.Event("hero_died", new JObject { ["cause"] = cause });
        }

        internal static void Alive()
        {
            var pd = PlayerData.instance;
            if (_sent && pd != null && pd.health > 0) _sent = false;
        }
    }

    [HarmonyPatch(typeof(HeroController), nameof(HeroController.TakeDamage))]
    internal static class HeroTakeDamagePatch
    {
        private static void Prefix(out int __state)
        {
            var pd = PlayerData.instance;
            __state = pd == null ? 0 : pd.health + pd.healthBlue;
        }

        private static void Postfix(int __state)
        {
            var pd = PlayerData.instance;
            if (pd == null) return;
            int lost = __state - (pd.health + pd.healthBlue);
            if (lost > 0) Bridge.Event("hero_damaged", new JObject { ["amount"] = lost, ["hp"] = pd.health, ["hp_blue"] = pd.healthBlue });
            if (lost > 0 && pd.health + pd.healthBlue <= 0) Death.Died("damage");
        }
    }

    [HarmonyPatch(typeof(HeroController), "Die")]
    internal static class HeroDiePatch
    {
        private static void Prefix() => Death.Died("die");
    }

    [HarmonyPatch(typeof(HealthManager), "TakeDamage")]
    internal static class EnemyTakeDamagePatch
    {
        private static void Prefix(HealthManager __instance, out int __state) => __state = __instance.hp;

        private static void Postfix(HealthManager __instance, int __state)
        {
            int dealt = __state - __instance.hp;
            if (dealt > 0)
                Bridge.Event("enemy_hit", new JObject { ["id"] = __instance.GetInstanceID(), ["name"] = __instance.gameObject.name, ["damage"] = dealt, ["hp"] = __instance.hp });
        }
    }

    [HarmonyPatch(typeof(HealthManager), nameof(HealthManager.Die))]
    internal static class EnemyDiePatch
    {
        private static void Postfix(HealthManager __instance) =>
            Bridge.Event("enemy_died", new JObject { ["id"] = __instance.GetInstanceID(), ["name"] = __instance.gameObject.name });
    }
}
