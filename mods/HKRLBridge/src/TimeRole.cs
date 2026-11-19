using System;
using Newtonsoft.Json.Linq;
using UnityEngine;

namespace HKRLBridge
{
    /// <summary>
    /// Time control (08 §4.4).
    /// <list type="bullet">
    /// <item><c>realtime</c>: vanilla timing.</item>
    /// <item><c>step_locked</c>: every frame advances game time by exactly 1/fps (Time.captureDeltaTime),
    /// and a gate at the start of each frame lets through only the frames a <c>time.step</c> asked for.
    /// Between steps the main thread waits inside the gate, so nothing simulates or renders, and wall
    /// time spent there does not reach the game.</item>
    /// <item><c>accelerated</c>: fixed 1/fps game time per frame with frames paced at fps × scale.</item>
    /// </list>
    /// A gate wait is bounded by max_block_s so the window never stops answering the OS for long; past
    /// it (or when the client is lost) the mod switches to a soft pause: frames keep running with the
    /// game's time scale held at 0 through its own TimeManager, until the next step or resume.
    /// </summary>
    internal static class TimeRole
    {
        private enum Mode { Realtime, StepLocked, Accelerated }

        private static Mode _mode = Mode.Realtime;
        private static int _budget;
        private static JObject _pendingStep;
        private static TimeManager.TimeControlInstance _softPause;
        private static bool _savedVideo;
        private static int _savedTargetFps;
        private static int _savedVsync;

        internal static bool StepLocked => _mode == Mode.StepLocked;
        internal static int Budget => _budget;

        /// <summary>
        /// Clock of input timelines: game time at 1x. With a fixed frame delta (step_locked, accelerated) it
        /// advances by that delta per frame; in realtime by the unscaled frame time; never during a soft pause.
        /// Unity's unscaled time follows the wall clock even with captureDeltaTime set, so it cannot be used.
        /// </summary>
        internal static double Clock { get; private set; }

        internal static void AdvanceClock()
        {
            if (_softPause != null) return;
            Clock += Time.captureDeltaTime > 0f ? Time.captureDeltaTime : Time.unscaledDeltaTime;
        }

        /// <summary>
        /// With the role on, realtime mode is capped at Options.RealtimeFps: unfocused, the game otherwise runs
        /// uncapped (over 1000 fps measured), which wastes the GPU the learner shares.
        /// </summary>
        internal static void Set(bool on)
        {
            _roleOn = on;
            ToRealtime();
        }

        private static bool _roleOn;
        private static int _acceleratedFps;

        internal static void Handle(JObject m, string type)
        {
            switch (type)
            {
                case "time.mode": SetMode(m); break;
                case "time.step": Step(m); break;
                case "time.pause":
                    EnterSoftPause("requested");
                    Bridge.Reply(m, Status("time.paused"));
                    break;
                case "time.resume":
                    ExitSoftPause();
                    Bridge.Reply(m, Status("time.resumed"));
                    break;
                default: Bridge.Error(m, $"unknown time message '{type}'"); break;
            }
        }

        private static JObject Status(string type) => new JObject
        {
            ["type"] = type,
            ["mode"] = _mode.ToString(),
            ["soft_paused"] = _softPause != null,
            ["capture_dt"] = Time.captureDeltaTime,
            ["target_fps"] = Application.targetFrameRate,
        };

        private static void SetMode(JObject m)
        {
            string mode = (string)m["mode"];
            double fps = (double?)m["fps"] ?? 60.0;
            if (fps <= 0) { Bridge.Error(m, "fps must be positive"); return; }
            switch (mode)
            {
                case "realtime":
                    ToRealtime();
                    Bridge.Reply(m, Status("time.mode"));
                    return;
                case "step_locked":
                    if (_pendingStep != null) { Bridge.Error(m, "a step is in progress"); return; }
                    SaveVideo();
                    Time.captureDeltaTime = (float)(1.0 / fps);
                    QualitySettings.vSyncCount = 0;
                    Application.targetFrameRate = -1;
                    _mode = Mode.StepLocked;
                    _budget = 0;
                    _pendingStep = m;   // answered by the gate once it holds, with the last completed frame
                    ExitSoftPause();
                    return;
                case "accelerated":
                    double scale = (double?)m["scale"] ?? 1.0;
                    if (scale <= 0) { Bridge.Error(m, "scale must be positive"); return; }
                    SaveVideo();
                    Time.captureDeltaTime = (float)(1.0 / fps);
                    QualitySettings.vSyncCount = 0;
                    _acceleratedFps = (int)Math.Round(fps * scale);
                    Application.targetFrameRate = _acceleratedFps;
                    _mode = Mode.Accelerated;
                    ExitSoftPause();
                    Bridge.Reply(m, Status("time.mode"));
                    return;
                default:
                    Bridge.Error(m, $"unknown mode '{mode}'");
                    return;
            }
        }

        private static void Step(JObject m)
        {
            if (_mode != Mode.StepLocked) { Bridge.Error(m, "time.step needs step_locked mode"); return; }
            if (_pendingStep != null) { Bridge.Error(m, "a step is in progress"); return; }
            int n = (int?)m["frames"] ?? 1;
            if (n < 1) { Bridge.Error(m, "frames must be >= 1"); return; }
            _budget += n;
            _pendingStep = m;
            ExitSoftPause();
        }

        /// <summary>Frame gate, called first in every frame.</summary>
        internal static void Gate()
        {
            // The game re-applies its own frame-rate settings (e.g. when a save loads); keep ours.
            if (_roleOn && _mode == Mode.Realtime && Bridge.Opt.RealtimeFps > 0 && Application.targetFrameRate != Bridge.Opt.RealtimeFps)
            {
                QualitySettings.vSyncCount = 0;
                Application.targetFrameRate = Bridge.Opt.RealtimeFps;
            }
            if (_mode == Mode.Accelerated && Application.targetFrameRate != _acceleratedFps)
            {
                QualitySettings.vSyncCount = 0;
                Application.targetFrameRate = _acceleratedFps;
            }
            if (_mode != Mode.StepLocked) return;
            // uncapped while stepping; a soft pause (park, max_block_s, recovery) renders at the realtime rate
            // instead, so a parked game does not take the GPU from the learner with 1000+ frames per second
            int fps = _softPause != null ? (Bridge.Opt.RealtimeFps > 0 ? Bridge.Opt.RealtimeFps : 60) : -1;
            if (Application.targetFrameRate != fps || QualitySettings.vSyncCount != 0)
            {
                QualitySettings.vSyncCount = 0;
                Application.targetFrameRate = fps;
            }
            if (_budget > 0) { _budget--; return; }
            if (_pendingStep != null)
            {
                Bridge.Reply(_pendingStep, new JObject { ["type"] = "time.stepped", ["reached"] = Time.frameCount - 1 });
                _pendingStep = null;
            }
            if (_softPause != null) return;

            double start = Server.Qpc();
            while (true)
            {
                // a pending async frame readback is polled without waiting (a 2 ms wait can last a whole timer tick)
                Bridge.HandleAll(Bridge.Server.Drain(waitMs: FrameShare.Pending ? 0 : 2));
                InputRole.StartPending();   // consumed by the frame waiting here; ack now, not after the wait
                FrameShare.Poll();          // async readbacks of the step's last frame finish while the game is held
                if (_mode != Mode.StepLocked) return;
                if (_budget > 0) { _budget--; return; }
                if (_softPause != null) return;
                if (!Bridge.Server.Connected || Bridge.Server.SilenceSeconds > Bridge.Opt.HeartbeatTimeoutS)
                {
                    Bridge.OnLost("lost while stepping");
                    if (_softPause == null) EnterSoftPause("client lost");
                    return;
                }
                if (Server.Qpc() - start > Bridge.Opt.MaxBlockS)
                {
                    EnterSoftPause("max_block_s");
                    return;
                }
            }
        }

        internal static void HoldForRecovery() => EnterSoftPause("recovery");

        private static void EnterSoftPause(string why)
        {
            if (_softPause != null) return;
            _softPause = new TimeManager.TimeControlInstance(0f, TimeManager.TimeControlInstance.Type.MinValue);
            Bridge.Event("soft_pause", new JObject { ["reason"] = why });
        }

        private static void ExitSoftPause()
        {
            if (_softPause == null) return;
            _softPause.Release();
            _softPause = null;
            Bridge.Event("soft_resume");
        }

        private static void SaveVideo()
        {
            if (_savedVideo) return;
            _savedTargetFps = Application.targetFrameRate;
            _savedVsync = QualitySettings.vSyncCount;
            _savedVideo = true;
        }

        private static void ToRealtime()
        {
            ExitSoftPause();
            _mode = Mode.Realtime;
            _budget = 0;
            _pendingStep = null;
            Time.captureDeltaTime = 0f;
            if (_roleOn && Bridge.Opt.RealtimeFps > 0)
            {
                SaveVideo();
                QualitySettings.vSyncCount = 0;
                Application.targetFrameRate = Bridge.Opt.RealtimeFps;
            }
            else if (_savedVideo)
            {
                QualitySettings.vSyncCount = _savedVsync;
                Application.targetFrameRate = _savedTargetFps;
                _savedVideo = false;
            }
        }
    }
}
