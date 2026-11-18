using System;
using System.Collections.Generic;
using System.Linq;
using HarmonyLib;
using InControl;
using Newtonsoft.Json.Linq;
using UnityEngine;

namespace HKRLBridge
{
    /// <summary>
    /// Input injection through the game's own input layer. While the role is on, the hero's action set
    /// (InputHandler.inputActions) reads its values from the active timeline instead of its device
    /// bindings, so the game sees agent input regardless of window focus and ignores the physical
    /// keyboard and pads. Timeline semantics follow 02 §3.2: a new timeline releases everything held by
    /// the previous one, then applies its events at their offsets (seconds of unscaled game time from
    /// the frame on which it started); the last values stay held until the next timeline.
    /// </summary>
    internal static class InputRole
    {
        private struct Ev
        {
            internal double At;
            internal string Input;
            internal float Value;
        }

        internal static bool Active { get; private set; }

        private static readonly Dictionary<string, float> Held = new Dictionary<string, float>();
        private static readonly Dictionary<string, float> Logical = new Dictionary<string, float>();
        private static List<Ev> _events = new List<Ev>();
        private static int _next;
        private static double _startUt;
        private static JObject _pending;

        /// <summary>Logical input (02 §3.2, snake_case) → HeroActions field name.</summary>
        private static readonly Dictionary<string, string> Map = new Dictionary<string, string>
        {
            ["left"] = "left", ["right"] = "right", ["up"] = "up", ["down"] = "down",
            ["jump"] = "jump", ["attack"] = "attack", ["dash"] = "dash", ["cast"] = "cast",
            ["focus"] = "focus", ["quick_cast"] = "quickCast", ["super_dash"] = "superDash",
            ["dream_nail"] = "dreamNail", ["quick_map"] = "quickMap", ["inventory"] = "openInventory",
            ["menu"] = "pause", ["confirm"] = "menuSubmit", ["back"] = "menuCancel",
        };

        internal static IEnumerable<string> KnownInputs() => Map.Keys.Concat(new[] { "move_x", "move_y" });

        private static readonly Dictionary<string, string> LogicalOf = Map.ToDictionary(kv => kv.Value, kv => kv.Key);

        /// <summary>The logical inputs the hero's action set reads as pressed this frame, whoever presses them: the
        /// player's keyboard or pad when the input role is off (demonstrations, 03 §6), the mod when it is on.</summary>
        internal static JArray Pressed()
        {
            var set = Actions;
            var pressed = new JArray();
            if (set == null) return pressed;
            IndexActions(set);
            foreach (var kv in FieldOf)
                if (kv.Key.IsPressed && LogicalOf.TryGetValue(kv.Value, out string name)) pressed.Add(name);
            return pressed;
        }

        internal static HeroActions Actions => InputHandler.Instance == null ? null : InputHandler.Instance.inputActions;

        internal static void Set(bool on)
        {
            Active = on;
            ReleaseAll();
        }

        internal static void ReleaseAll()
        {
            _events = new List<Ev>();
            _next = 0;
            _pending = null;
            Held.Clear();
        }

        internal static void Handle(JObject m, string type)
        {
            switch (type)
            {
                case "input.timeline":
                    if (_pending != null) Bridge.Reply(_pending, new JObject { ["type"] = "input.ack", ["status"] = "superseded" });
                    _pending = m;   // started at the end of this pump, after all queued messages are seen
                    break;
                case "input.debug":
                    Bridge.Reply(m, Debug());
                    break;
                case "input.release_all":
                    ReleaseAll();
                    Bridge.Reply(m, new JObject { ["type"] = "input.ack", ["status"] = "consumed" });
                    break;
                default:
                    Bridge.Error(m, $"unknown input message '{type}'");
                    break;
            }
        }

        /// <summary>Called once per frame before the input library updates.</summary>
        internal static void BeginFrame()
        {
            if (!Active) return;
            StartPending();
            double elapsed = TimeRole.Clock - _startUt;
            while (_next < _events.Count && _events[_next].At <= elapsed + 1e-6)
            {
                var e = _events[_next++];
                Apply(e.Input, e.Value);
            }
        }

        internal static void StartPending()
        {
            if (!Active || _pending == null) return;
            var m = _pending;
            _pending = null;
            Start(m);
        }

        private static void Start(JObject m)
        {
            var evs = new List<Ev>();
            foreach (var e in (JArray)m["events"] ?? new JArray())
            {
                string input = (string)e["input"];
                if (!Map.ContainsKey(input) && input != "move_x" && input != "move_y")
                {
                    Bridge.Reply(m, new JObject { ["type"] = "input.ack", ["status"] = "failed", ["error"] = $"unknown input '{input}'" });
                    return;
                }
                evs.Add(new Ev { At = (double)e["at"], Input = input, Value = (float)e["value"] });
            }
            Held.Clear();
            _events = evs.OrderBy(e => e.At).ToList();
            _next = 0;
            _startUt = TimeRole.Clock;
            Bridge.Reply(m, new JObject { ["type"] = "input.ack", ["status"] = "consumed" });
        }

        private static void Apply(string input, float value)
        {
            if (input == "move_x") { Held["left"] = Mathf.Max(0f, -value); Held["right"] = Mathf.Max(0f, value); return; }
            if (input == "move_y") { Held["down"] = Mathf.Max(0f, -value); Held["up"] = Mathf.Max(0f, value); return; }
            Held[Map[input]] = Mathf.Clamp01(value);
        }

        internal static float ValueFor(string actionField)
        {
            if (Forced.TryGetValue(actionField, out float f)) return f;
            return Held.TryGetValue(actionField, out float v) ? v : 0f;
        }

        /// <summary>Inputs the mod itself presses (reset automation); they apply even with the role off.</summary>
        internal static readonly Dictionary<string, float> Forced = new Dictionary<string, float>();

        internal static bool Injecting => Active || Forced.Count > 0;

        internal static int PatchCalls;

        private static JObject Debug()
        {
            var set = Actions;
            var acts = new JObject();
            if (set != null)
            {
                IndexActions(set);
                foreach (var kv in FieldOf)
                    acts[kv.Value] = new JArray(kv.Key.Value, kv.Key.IsPressed, kv.Key.WasPressed);
            }
            return new JObject
            {
                ["type"] = "input.debug",
                ["active"] = Active,
                ["forced"] = JObject.FromObject(Forced),
                ["held"] = JObject.FromObject(Held),
                ["patch_calls"] = PatchCalls,
                ["set_enabled"] = set?.Enabled,
                ["input_enabled"] = InControl.InputManager.Enabled,
                ["handler_accepting"] = InputHandler.Instance == null ? (bool?)null : InputHandler.Instance.acceptingInput,
                ["actions"] = acts,
            };
        }

        /// <summary>HeroActions field name for each PlayerAction instance, resolved once per action set.</summary>
        internal static readonly Dictionary<PlayerAction, string> FieldOf = new Dictionary<PlayerAction, string>();
        private static HeroActions _indexed;

        internal static void IndexActions(HeroActions set)
        {
            if (ReferenceEquals(set, _indexed)) return;
            FieldOf.Clear();
            foreach (var f in AccessTools.GetDeclaredFields(typeof(HeroActions)))
                if (f.FieldType == typeof(PlayerAction) && f.GetValue(set) is PlayerAction a) FieldOf[a] = f.Name;
            _indexed = set;
        }
    }

    [HarmonyPatch(typeof(PlayerAction), "UpdateBindings")]
    internal static class PlayerActionUpdateBindingsPatch
    {
        private static readonly AccessTools.FieldRef<OneAxisInputControl, bool> OwnerEnabled =
            AccessTools.FieldRefAccess<OneAxisInputControl, bool>("ownerEnabled");

        private static bool Prefix(PlayerAction __instance, ulong updateTick, float deltaTime)
        {
            if (!InputRole.Injecting) return true;
            var set = InputRole.Actions;
            if (set == null || !ReferenceEquals(__instance.Owner, set)) return true;
            InputRole.IndexActions(set);
            if (!InputRole.FieldOf.TryGetValue(__instance, out string field)) return true;
            InputRole.PatchCalls++;
            __instance.UpdateWithValue(InputRole.ValueFor(field), updateTick, deltaTime);
            __instance.Commit();
            OwnerEnabled(__instance) = set.Enabled;
            return false;
        }
    }
}
