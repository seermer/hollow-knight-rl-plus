using System;
using System.Collections.Generic;
using System.Linq;
using Newtonsoft.Json.Linq;
using UnityEngine;
using UnityEngine.LowLevel;
using UnityEngine.PlayerLoop;

namespace HKRLBridge
{
    /// <summary>
    /// Main-thread side of the mod. Two player-loop hooks:
    /// <list type="bullet">
    /// <item>Pump, first thing in a frame (before input is read): handle client messages, start input
    /// timelines, hold the frame gate in step-locked mode.</item>
    /// <item>Publish, last thing in a frame (after rendering is submitted): push the signal snapshot of
    /// this frame.</item>
    /// </list>
    /// Every message the mod sends carries the frame counter and timestamps (see protocol/PROTOCOL.md).
    /// </summary>
    internal static class Bridge
    {
        internal const string ProtocolVersion = "0.3.0";
        internal static readonly string[] AvailableRoles = { "background", "input", "signals", "time", "reset" };

        internal static readonly Server Server = new Server();
        internal static readonly HashSet<string> Roles = new HashSet<string>();
        internal static Options Opt = new Options();

        private static double _disconnectedAt = -1;
        private static bool _recovering;

        private struct PumpTag { }
        private struct PublishTag { }

        internal static void Start(int port)
        {
            Server.Start(port);
            var loop = PlayerLoop.GetCurrentPlayerLoop();
            Insert(ref loop, typeof(Initialization), new PlayerLoopSystem { type = typeof(PumpTag), updateDelegate = Pump }, first: true);
            Insert(ref loop, typeof(PostLateUpdate), new PlayerLoopSystem { type = typeof(PublishTag), updateDelegate = Publish }, first: false);
            PlayerLoop.SetPlayerLoop(loop);
        }

        private static void Insert(ref PlayerLoopSystem root, Type phase, PlayerLoopSystem sys, bool first)
        {
            for (int i = 0; i < root.subSystemList.Length; i++)
            {
                if (root.subSystemList[i].type != phase) continue;
                var subs = (root.subSystemList[i].subSystemList ?? Array.Empty<PlayerLoopSystem>()).ToList();
                if (first) subs.Insert(0, sys); else subs.Add(sys);
                root.subSystemList[i].subSystemList = subs.ToArray();
                return;
            }
            throw new InvalidOperationException($"player loop phase {phase.Name} not found");
        }

        // ---- messages out ---------------------------------------------------------------------------

        internal static JObject Stamp(JObject msg)
        {
            msg["frame"] = Time.frameCount;
            msg["qpc"] = Server.Qpc();
            msg["ut"] = Time.unscaledTimeAsDouble;
            return msg;
        }

        internal static void Send(JObject msg) => Server.Send(Stamp(msg));

        internal static void Reply(JObject req, JObject msg)
        {
            msg["re"] = req["id"];
            Send(msg);
        }

        internal static void Error(JObject req, string reason)
        {
            Plugin.Log.LogWarning($"request {(string)req["type"]} failed: {reason}");
            Reply(req, new JObject { ["type"] = "error", ["reason"] = reason });
        }

        internal static void Event(string name, JObject data = null)
        {
            if (!Roles.Contains("signals")) return;
            var msg = data ?? new JObject();
            msg["type"] = "event";
            msg["name"] = name;
            Send(msg);
        }

        // ---- frame hooks ----------------------------------------------------------------------------

        private static void Pump()
        {
            try
            {
                HandleAll(Server.Drain());
                CheckHeartbeat();
                ResetRole.Tick();
                TimeRole.AdvanceClock();      // timelines started this frame, here or in the gate, start at the same clock
                TimeRole.Gate();             // may block (step-locked) while handling messages
                InputRole.BeginFrame();
            }
            catch (Exception e) { Plugin.Log.LogError($"pump: {e}"); }
        }

        private static void Publish()
        {
            try { SignalsRole.Publish(); }
            catch (Exception e) { Plugin.Log.LogError($"publish: {e}"); }
        }

        internal static void HandleAll(List<JObject> msgs)
        {
            foreach (var m in msgs) Handle(m);
        }

        private static void Handle(JObject m)
        {
            string type = (string)m["type"] ?? "";
            try
            {
                if (type == "_connected") { Plugin.Log.LogInfo("client connected"); return; }
                if (type == "_disconnected") { OnLost("disconnected"); return; }
                if (type == "hello") { Hello(m); return; }
                if (type == "bye") { Close("bye"); return; }
                if (type.StartsWith("input.")) { Require(m, "input"); InputRole.Handle(m, type); return; }
                if (type.StartsWith("signals.")) { Require(m, "signals"); SignalsRole.Handle(m, type); return; }
                if (type.StartsWith("time.")) { Require(m, "time"); TimeRole.Handle(m, type); return; }
                if (type.StartsWith("reset.")) { Require(m, "reset"); ResetRole.Handle(m, type); return; }
                if (type == "query") { Reply(m, Query.Answer(m)); return; }
                Error(m, $"unknown message type '{type}'");
            }
            catch (RoleDisabled e) { Error(m, e.Message); }
            catch (Exception e) { Error(m, e.ToString()); }
        }

        private sealed class RoleDisabled : Exception
        {
            internal RoleDisabled(string role) : base($"role '{role}' is not enabled") { }
        }

        private static void Require(JObject m, string role)
        {
            if (!Roles.Contains(role)) throw new RoleDisabled(role);
        }

        // ---- handshake, recovery ----------------------------------------------------------------------

        /// <summary>The part of a version that must match: the major, or major.minor while the major is 0.</summary>
        private static string Compat(string v)
        {
            var p = v.Split('.');
            return p[0] == "0" && p.Length > 1 ? p[0] + "." + p[1] : p[0];
        }

        private static void Hello(JObject m)
        {
            string theirs = (string)m["protocol"] ?? "0.0.0";
            if (Compat(theirs) != Compat(ProtocolVersion))
            {
                Error(m, $"protocol mismatch: mod {ProtocolVersion}, client {theirs}");
                return;
            }
            var wanted = (m["roles"] as JArray)?.Select(r => (string)r).ToList() ?? new List<string>();
            var unknown = wanted.Where(r => !AvailableRoles.Contains(r)).ToList();
            if (unknown.Count > 0)
            {
                Error(m, $"unknown roles: {string.Join(", ", unknown)}");
                return;
            }
            Opt = Options.From(m["options"] as JObject);
            SetRoles(wanted);
            JObject share = null;
            try { share = FrameShare.Configure((m["options"] as JObject)?["frame_share"] as JObject, Server.Port); }
            catch (Exception e) { Error(m, $"frame_share: {e.Message}"); return; }
            _disconnectedAt = -1;
            _recovering = false;
            Reply(m, new JObject
            {
                ["type"] = "hello",
                ["protocol"] = ProtocolVersion,
                ["mod_version"] = Plugin.Version,
                ["game_version"] = Application.version,
                ["unity_version"] = Application.unityVersion,
                ["roles_available"] = new JArray(AvailableRoles),
                ["roles"] = new JArray(Roles.ToArray()),
                ["save_dir"] = SaveIsolation.Dir,
                ["actions"] = new JArray(InputRole.KnownInputs()),
                ["focused"] = Application.isFocused,
                ["frame_marker"] = Opt.FrameMarker
                    ? new JObject { ["cell"] = FrameMarker.Cell, ["bits"] = FrameMarker.Bits }
                    : null,
                ["frame_share"] = share,
            });
            Plugin.Log.LogInfo($"hello: roles [{string.Join(", ", Roles)}]");
        }

        private static void SetRoles(IEnumerable<string> wanted)
        {
            var next = new HashSet<string>(wanted);
            foreach (var r in AvailableRoles)
            {
                bool on = next.Contains(r), was = Roles.Contains(r);
                if (on == was) continue;
                if (on) Roles.Add(r); else Roles.Remove(r);
                switch (r)
                {
                    case "background": BackgroundRole.Set(on); break;
                    case "input": InputRole.Set(on); break;
                    case "signals": SignalsRole.Set(on); break;
                    case "time": TimeRole.Set(on); break;
                    case "reset": ResetRole.Set(on); break;
                }
            }
            Audio.Apply(Opt.Mute && Roles.Count > 0);
        }

        private static void CheckHeartbeat()
        {
            if (Roles.Count == 0) return;
            if (Server.Connected && _disconnectedAt < 0 && Server.SilenceSeconds > Opt.HeartbeatTimeoutS) OnLost("heartbeat timeout");
            if (_disconnectedAt >= 0 && Time.realtimeSinceStartupAsDouble - _disconnectedAt > Opt.RecoveryGraceS)
            {
                Plugin.Log.LogWarning("no reconnection within the grace period; restoring vanilla behaviour");
                SetRoles(Array.Empty<string>());
                _disconnectedAt = -1;
                _recovering = false;
            }
        }

        /// <summary>Recovery policy (08 §6): release inputs, keep the fight paused if time control is on.</summary>
        internal static void OnLost(string why)
        {
            if (_recovering || Roles.Count == 0) return;
            Plugin.Log.LogWarning($"client lost ({why}); releasing inputs" + (Roles.Contains("time") ? " and pausing" : ""));
            _recovering = true;
            _disconnectedAt = Time.realtimeSinceStartupAsDouble;
            InputRole.ReleaseAll();
            if (Roles.Contains("time")) TimeRole.HoldForRecovery();
        }

        private static void Close(string why)
        {
            Plugin.Log.LogInfo($"client closed ({why}); restoring vanilla behaviour");
            SetRoles(Array.Empty<string>());
            _recovering = false;
            _disconnectedAt = -1;
        }

        internal static bool Recovering => _recovering;
    }

    internal sealed class Options
    {
        internal bool Mute;
        internal double HeartbeatTimeoutS = 5.0;
        internal double RecoveryGraceS = 30.0;
        internal double MaxBlockS = 2.0;
        internal int RealtimeFps = 60;
        internal bool FrameMarker;

        internal static Options From(JObject o)
        {
            var x = new Options();
            if (o == null) return x;
            x.Mute = (bool?)o["mute"] ?? x.Mute;
            x.HeartbeatTimeoutS = (double?)o["heartbeat_timeout_s"] ?? x.HeartbeatTimeoutS;
            x.RecoveryGraceS = (double?)o["recovery_grace_s"] ?? x.RecoveryGraceS;
            x.MaxBlockS = (double?)o["max_block_s"] ?? x.MaxBlockS;
            x.RealtimeFps = (int?)o["realtime_fps"] ?? x.RealtimeFps;
            x.FrameMarker = (bool?)o["frame_marker"] ?? x.FrameMarker;
            return x;
        }
    }

    internal static class Audio
    {
        private static float? _saved;

        internal static void Apply(bool mute)
        {
            if (mute && _saved == null) { _saved = AudioListener.volume; AudioListener.volume = 0f; }
            else if (!mute && _saved != null) { AudioListener.volume = _saved.Value; _saved = null; }
        }
    }

    /// <summary>Keeps the game simulating, rendering and reading input while unfocused.</summary>
    internal static class BackgroundRole
    {
        private static bool _savedRunInBackground;
        private static bool _savedSuspend;

        internal static void Set(bool on)
        {
            if (on)
            {
                _savedRunInBackground = Application.runInBackground;
                _savedSuspend = InControl.InputManager.SuspendInBackground;
                Application.runInBackground = true;
                InControl.InputManager.SuspendInBackground = false;
            }
            else
            {
                Application.runInBackground = _savedRunInBackground;
                InControl.InputManager.SuspendInBackground = _savedSuspend;
            }
        }
    }

    /// <summary>Small read-only questions used by tools and the M0 checks.</summary>
    internal static class Query
    {
        internal static JObject Answer(JObject m)
        {
            var hero = HeroController.instance;
            return new JObject
            {
                ["type"] = "query",
                ["scene"] = UnityEngine.SceneManagement.SceneManager.GetActiveScene().name,
                ["focused"] = Application.isFocused,
                ["run_in_background"] = Application.runInBackground,
                ["time_scale"] = Time.timeScale,
                ["capture_dt"] = Time.captureDeltaTime,
                ["target_fps"] = Application.targetFrameRate,
                ["vsync"] = QualitySettings.vSyncCount,
                ["hero"] = hero == null ? null : new JObject { ["x"] = hero.transform.position.x, ["y"] = hero.transform.position.y },
                ["game_state"] = GameManager.instance == null ? null : GameManager.instance.gameState.ToString(),
            };
        }
    }
}
