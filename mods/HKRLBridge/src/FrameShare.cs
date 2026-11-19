using System;
using System.Collections;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Threading;
using Newtonsoft.Json.Linq;
using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
using UnityEngine;
using UnityEngine.Rendering;

namespace HKRLBridge
{
    /// <summary>
    /// Observations from the mod instead of screen capture (hello option <c>frame_share</c>). At the end of a frame
    /// the finished image (HUD included) is copied on the GPU, shrunk to the requested size by repeated halving (a
    /// box filter, like an area resize), read back, and written into a named shared-memory ring with its frame
    /// number. A named event is set after each write.
    ///
    /// Readback: <c>sync</c> reads the small image back before the frame is presented (stalls the GPU queue for the
    /// small copy); <c>async</c> requests it and polls until it is done, also while the step-locked gate holds the
    /// game. In step-locked mode only a step's last frame is shared; in other modes every frame.
    ///
    /// Layout (little endian): a 64-byte header {u32 magic 'HKFR', u32 version, u32 width, u32 height,
    /// u32 channels (4, RGBA), u32 slots, u64 slot_bytes, i64 latest_seq at offset 32}, then <c>slots</c> slots of
    /// {i64 seq (-1 while writing), i64 frame, f64 qpc_end_of_frame, f64 qpc_written, pixels}. Rows go top to bottom.
    /// </summary>
    internal sealed class FrameShare : MonoBehaviour
    {
        private const uint Magic = 0x52464B48; // "HKFR"
        private const int HeaderBytes = 64, SlotHeaderBytes = 32, Slots = 3;

        private static FrameShare _inst;
        private static Config _cfg;

        private sealed class Config
        {
            internal int Width, Height;     // 0 = the screen's size
            internal bool Async;
            internal bool FlipY;            // CaptureScreenshotIntoRenderTexture is already top-down here (D3D11)
            internal string Name;
        }

        private IntPtr _map = IntPtr.Zero, _view = IntPtr.Zero, _event = IntPtr.Zero;
        private int _w, _h;
        private long _seq;
        private RenderTexture _screen;
        private readonly List<RenderTexture> _chain = new List<RenderTexture>();
        private Texture2D _cpu;
        private readonly Queue<(AsyncGPUReadbackRequest req, int frame, double qpc)> _pending = new Queue<(AsyncGPUReadbackRequest, int, double)>();
        internal static int Written, Dropped;
        internal static bool Pending => _inst != null && _inst._pending.Count > 0;

        internal static void Create()
        {
            var go = new GameObject("HKRL FrameShare");
            DontDestroyOnLoad(go);
            go.hideFlags = HideFlags.HideAndDontSave;
            _inst = go.AddComponent<FrameShare>();
        }

        /// <summary>From the hello options; returns what the client needs to open the ring (or null when off).</summary>
        internal static JObject Configure(JObject o, int port)
        {
            if (o == null) { _cfg = null; _inst?.Release(); return null; }
            var size = o["size"] as JArray;  // [height, width] like observation sizes; null = full screen
            _cfg = new Config
            {
                Height = size == null ? 0 : (int)size[0],
                Width = size == null ? 0 : (int)size[1],
                Async = ((string)o["readback"] ?? "sync") == "async",
                FlipY = (bool?)o["flip_y"] ?? false,
                Name = $"Local\\hkrl_frames_{port}",
            };
            int w = _cfg.Width > 0 ? _cfg.Width : Screen.width, h = _cfg.Height > 0 ? _cfg.Height : Screen.height;
            _inst.Open(w, h);
            return new JObject
            {
                ["name"] = _cfg.Name, ["event"] = _cfg.Name + "_evt", ["width"] = w, ["height"] = h, ["channels"] = 4,
                ["slots"] = Slots, ["slot_bytes"] = SlotBytes(w, h), ["bytes"] = HeaderBytes + Slots * SlotBytes(w, h),
                ["readback"] = _cfg.Async ? "async" : "sync",
            };
        }

        private static long SlotBytes(int w, int h) => SlotHeaderBytes + (long)w * h * 4;

        private void Open(int w, int h)
        {
            Release();
            _w = w; _h = h;
            long bytes = HeaderBytes + Slots * SlotBytes(w, h);
            _map = CreateFileMappingW(new IntPtr(-1), IntPtr.Zero, 0x04 /* PAGE_READWRITE */, (uint)(bytes >> 32), (uint)bytes, _cfg.Name);
            if (_map == IntPtr.Zero) throw new InvalidOperationException($"CreateFileMapping failed ({Marshal.GetLastWin32Error()})");
            _view = MapViewOfFile(_map, 0xF001F /* FILE_MAP_ALL_ACCESS */, 0, 0, new UIntPtr((ulong)bytes));
            if (_view == IntPtr.Zero) throw new InvalidOperationException($"MapViewOfFile failed ({Marshal.GetLastWin32Error()})");
            _event = CreateEventW(IntPtr.Zero, false, false, _cfg.Name + "_evt");
            Marshal.WriteInt32(_view, 0, (int)Magic);
            Marshal.WriteInt32(_view, 4, 1);
            Marshal.WriteInt32(_view, 8, w);
            Marshal.WriteInt32(_view, 12, h);
            Marshal.WriteInt32(_view, 16, 4);
            Marshal.WriteInt32(_view, 20, Slots);
            Marshal.WriteInt64(_view, 24, SlotBytes(w, h));
            Marshal.WriteInt64(_view, 32, 0);
            _seq = 0;
            Written = Dropped = 0;
            StartCoroutine(EndOfFrames());
        }

        private void Release()
        {
            StopAllCoroutines();
            _pending.Clear();
            foreach (var rt in _chain) rt.Release();
            _chain.Clear();
            if (_screen != null) { _screen.Release(); _screen = null; }
            if (_cpu != null) { Destroy(_cpu); _cpu = null; }
            if (_view != IntPtr.Zero) { UnmapViewOfFile(_view); _view = IntPtr.Zero; }
            if (_map != IntPtr.Zero) { CloseHandle(_map); _map = IntPtr.Zero; }
            if (_event != IntPtr.Zero) { CloseHandle(_event); _event = IntPtr.Zero; }
        }

        private void OnDestroy() => Release();

        private static bool Active => _cfg != null && Bridge.Roles.Count > 0;

        private IEnumerator EndOfFrames()
        {
            var wait = new WaitForEndOfFrame();
            while (true)
            {
                yield return wait;
                try
                {
                    if (Active && !(TimeRole.StepLocked && TimeRole.Budget > 0)) Grab();
                }
                catch (Exception e) { Plugin.Log.LogError($"frame share: {e}"); }
            }
        }

        private void EnsureTargets()
        {
            if (_screen != null && _screen.width == Screen.width && _screen.height == Screen.height) return;
            foreach (var rt in _chain) rt.Release();
            _chain.Clear();
            if (_screen != null) _screen.Release();
            _screen = new RenderTexture(Screen.width, Screen.height, 0, RenderTextureFormat.ARGB32);
            _screen.Create();
            int w = Screen.width, h = Screen.height;
            while (w / 2 >= _w && h / 2 >= _h && (w != _w || h != _h))  // halving = 2x2 box average with bilinear
            {
                w /= 2; h /= 2;
                _chain.Add(Make(w, h));
            }
            if (_chain.Count == 0 || w != _w || h != _h) _chain.Add(Make(_w, _h));
            if (_cpu != null) Destroy(_cpu);
            _cpu = new Texture2D(_w, _h, TextureFormat.RGBA32, false);
        }

        private static RenderTexture Make(int w, int h)
        {
            var rt = new RenderTexture(w, h, 0, RenderTextureFormat.ARGB32) { filterMode = FilterMode.Bilinear };
            rt.Create();
            return rt;
        }

        private void Grab()
        {
            int frame = Time.frameCount;
            double qpc = Server.Qpc();
            EnsureTargets();
            ScreenCapture.CaptureScreenshotIntoRenderTexture(_screen);
            Texture src = _screen;
            for (int i = 0; i < _chain.Count; i++)
            {
                if (i == 0 && _cfg.FlipY) Graphics.Blit(src, _chain[i], new Vector2(1f, -1f), new Vector2(0f, 1f));
                else Graphics.Blit(src, _chain[i]);
                src = _chain[i];
            }
            var small = _chain[_chain.Count - 1];
            if (_cfg.Async)
            {
                _pending.Enqueue((AsyncGPUReadback.Request(small, 0, TextureFormat.RGBA32), frame, qpc));
                Poll();
                return;
            }
            var prev = RenderTexture.active;
            RenderTexture.active = small;
            _cpu.ReadPixels(new Rect(0, 0, _w, _h), 0, 0, false);
            RenderTexture.active = prev;
            Write(_cpu.GetPixelData<byte>(0), frame, qpc);
        }

        /// <summary>Finish async readbacks; called every frame and from the step-locked gate while it waits.</summary>
        internal static void Poll()
        {
            if (_inst == null) return;
            var q = _inst._pending;
            while (q.Count > 0)
            {
                var (req, frame, qpc) = q.Peek();
                req.Update();
                if (!req.done) return;
                q.Dequeue();
                if (req.hasError) { Dropped++; continue; }
                _inst.Write(req.GetData<byte>(), frame, qpc);
            }
        }

        private unsafe void Write(NativeArray<byte> data, int frame, double qpc)
        {
            if (_view == IntPtr.Zero) return;
            long s = _seq + 1, slotBytes = SlotBytes(_w, _h);
            IntPtr slot = _view + (int)(HeaderBytes + (s % Slots) * slotBytes);
            Marshal.WriteInt64(slot, 0, -1);
            Thread.MemoryBarrier();
            long n = Math.Min(data.Length, (long)_w * _h * 4);
            UnsafeUtility.MemCpy((byte*)slot + SlotHeaderBytes, NativeArrayUnsafeUtility.GetUnsafeReadOnlyPtr(data), n);
            Marshal.WriteInt64(slot, 8, frame);
            Marshal.WriteInt64(slot, 16, BitConverter.DoubleToInt64Bits(qpc));
            Marshal.WriteInt64(slot, 24, BitConverter.DoubleToInt64Bits(Server.Qpc()));
            Thread.MemoryBarrier();
            Marshal.WriteInt64(slot, 0, s);
            Marshal.WriteInt64(_view, 32, s);
            _seq = s;
            Written++;
            if (_event != IntPtr.Zero) SetEvent(_event);
        }

        private void Update() => Poll();

        [DllImport("kernel32", SetLastError = true, CharSet = CharSet.Unicode)]
        private static extern IntPtr CreateFileMappingW(IntPtr hFile, IntPtr attrs, uint protect, uint sizeHigh, uint sizeLow, string name);

        [DllImport("kernel32", SetLastError = true)]
        private static extern IntPtr MapViewOfFile(IntPtr map, uint access, uint offHigh, uint offLow, UIntPtr bytes);

        [DllImport("kernel32", SetLastError = true)]
        private static extern bool UnmapViewOfFile(IntPtr view);

        [DllImport("kernel32", SetLastError = true)]
        private static extern bool CloseHandle(IntPtr h);

        [DllImport("kernel32", SetLastError = true, CharSet = CharSet.Unicode)]
        private static extern IntPtr CreateEventW(IntPtr attrs, bool manualReset, bool initialState, string name);

        [DllImport("kernel32", SetLastError = true)]
        private static extern bool SetEvent(IntPtr h);
    }
}
