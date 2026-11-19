using System;
using System.Collections;
using System.Collections.Generic;
using System.Linq;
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
    /// Observations from the mod (hello option <c>frame_share</c>). At the end of a frame the finished image (HUD
    /// included) is copied and prepared on the GPU in a fixed order: crop to a box, resize, gray (or RGB); then it is
    /// read back and written into a named shared-memory ring with its frame number, inside a padding if asked. A
    /// named event is set after each write. The order was measured on the real game: every order of crop, resize
    /// and gray on the GPU ran at the same speed; this one keeps the crop box exact, halves from the crop's own pixels,
    /// and grays the smallest image (docs/results/2026-11-19-mod-frame-prep.md). The passes are built at the hello
    /// for the screen of that moment; if the screen size changes later, sharing stops until the next hello. In
    /// step-locked mode only a step's last frame is shared; in other modes every frame. Every option is set per
    /// connection, in the hello.
    ///
    /// Layout (little endian): a 64-byte header {u32 magic 'HKFR', u32 version, u32 width, u32 height,
    /// u32 channels (1 gray, 3 RGB), u32 slots, u64 slot_bytes, i64 latest_seq at offset 32}, then <c>slots</c>
    /// slots of {i64 seq (-1 while writing), i64 frame, f64 qpc_end_of_frame, f64 qpc_written, pixels}. Rows go top
    /// to bottom.
    /// </summary>
    internal sealed class FrameShare : MonoBehaviour
    {
        private const uint Magic = 0x52464B48; // "HKFR"
        private const int HeaderBytes = 64, SlotHeaderBytes = 32, Slots = 3;
        private const string GrayShader = "Hidden/ColorCorrectionCurvesSimple";  // the game's own; saturation 0 = gray

        private static FrameShare _inst;
        private static Config _cfg;

        private sealed class Config
        {
            internal bool Gray;
            internal RectInt? Crop;         // screen pixels, x/y from the top-left corner
            internal int ResizeW, ResizeH;  // 0 = no resize
            internal int PadW, PadH;        // 0 = no pad
            internal byte PadValue;
            internal string Name;
        }

        /// <summary>One GPU copy: <c>src</c> (or the screen copy when null) region -> <c>dst</c>.</summary>
        private sealed class Pass
        {
            internal RenderTexture Src, Dst;
            internal Vector2 Scale = Vector2.one, Offset = Vector2.zero;
            internal bool Gray;
        }

        private IntPtr _map = IntPtr.Zero, _view = IntPtr.Zero, _event = IntPtr.Zero;
        private int _w, _h, _c, _outW, _outH;   // image size and channels; _out*: the padded slot image
        private long _seq;
        private RenderTexture _screen;
        private readonly List<Pass> _passes = new List<Pass>();
        private readonly List<RenderTexture> _owned = new List<RenderTexture>();
        private RenderTexture _final;
        private TextureFormat _readFormat;
        private Material _grayMat;
        private Texture2D _identity;
        private int _screenW, _screenH;   // the screen the passes were built for
        private bool _stopped;            // the screen changed: nothing is shared until the next hello
        internal static int Written;

        internal static void Create()
        {
            var go = new GameObject("HKRL FrameShare");
            DontDestroyOnLoad(go);
            go.hideFlags = HideFlags.HideAndDontSave;
            _inst = go.AddComponent<FrameShare>();
        }

        private static int[] Ints(JToken t, int n, string what)
        {
            var a = t as JArray;
            if (a == null || a.Count != n) throw new ArgumentException($"{what} needs {n} integers");
            return a.Select(v => (int)v).ToArray();
        }

        /// <summary>From the hello options; returns what the client needs to open the ring (or null when off).</summary>
        internal static JObject Configure(JObject o, int port)
        {
            if (o == null) { _cfg = null; _inst?.Release(); return null; }
            var known = new HashSet<string> { "color", "crop", "size", "pad", "pad_value" };
            var unknown = o.Properties().Select(p => p.Name).Where(n => !known.Contains(n)).ToList();
            if (unknown.Count > 0) throw new ArgumentException($"unknown options {string.Join(", ", unknown)}");
            string color = (string)o["color"] ?? "rgb";
            if (color != "rgb" && color != "gray") throw new ArgumentException($"color is rgb or gray, not {color}");
            var cfg = new Config { Gray = color == "gray", Name = $"Local\\hkrl_frames_{port}" };
            int sw = Screen.width, sh = Screen.height;
            if (o["crop"] != null && o["crop"].Type != JTokenType.Null)
            {
                var c = Ints(o["crop"], 4, "crop [x, y, w, h]");
                if (c[2] <= 0 || c[3] <= 0 || c[0] < 0 || c[1] < 0 || c[0] + c[2] > sw || c[1] + c[3] > sh)
                    throw new ArgumentException($"crop [{string.Join(", ", c)}] is not inside the {sw}x{sh} screen");
                cfg.Crop = new RectInt(c[0], c[1], c[2], c[3]);
            }
            if (o["size"] != null && o["size"].Type != JTokenType.Null)
            {
                var s = Ints(o["size"], 2, "size [height, width]");
                if (s[0] <= 0 || s[1] <= 0) throw new ArgumentException("size must be positive");
                cfg.ResizeH = s[0]; cfg.ResizeW = s[1];
            }
            if (o["pad"] != null && o["pad"].Type != JTokenType.Null)
            {
                var p = Ints(o["pad"], 2, "pad [height, width]");
                cfg.PadH = p[0]; cfg.PadW = p[1];
            }
            cfg.PadValue = (byte)((int?)o["pad_value"] ?? 0);

            var (w, h) = ImageSize(cfg, sw, sh);
            int ow = cfg.PadW > 0 ? cfg.PadW : w, oh = cfg.PadH > 0 ? cfg.PadH : h;
            if (ow < w || oh < h) throw new ArgumentException($"pad [{oh}, {ow}] is smaller than the image [{h}, {w}]");
            _cfg = cfg;
            int ch = cfg.Gray ? 1 : 3;
            try
            {
                _inst.Open(w, h, ch, ow, oh);
                _inst.Build();  // here, so a failure (no gray shader, a texture too large) refuses the hello
            }
            catch
            {
                _inst.Release();
                _cfg = null;
                throw;
            }
            return new JObject
            {
                ["name"] = cfg.Name, ["event"] = cfg.Name + "_evt", ["width"] = ow, ["height"] = oh, ["channels"] = ch,
                ["slots"] = Slots, ["slot_bytes"] = SlotBytes(ow, oh, ch), ["bytes"] = HeaderBytes + Slots * SlotBytes(ow, oh, ch),
                ["screen"] = new JArray(sh, sw),
            };
        }

        /// <summary>The image before padding: the crop's size, or the resize target.</summary>
        private static (int, int) ImageSize(Config cfg, int sw, int sh)
        {
            if (cfg.ResizeW > 0) return (cfg.ResizeW, cfg.ResizeH);
            return cfg.Crop is RectInt c ? (c.width, c.height) : (sw, sh);
        }

        private static long SlotBytes(int w, int h, int c) => SlotHeaderBytes + (long)w * h * c;

        private void Open(int w, int h, int c, int ow, int oh)
        {
            Release();
            _w = w; _h = h; _c = c; _outW = ow; _outH = oh;
            long slot = SlotBytes(ow, oh, c), bytes = HeaderBytes + Slots * slot;
            _map = CreateFileMappingW(new IntPtr(-1), IntPtr.Zero, 0x04 /* PAGE_READWRITE */, (uint)(bytes >> 32), (uint)bytes, _cfg.Name);
            if (_map == IntPtr.Zero) throw new InvalidOperationException($"CreateFileMapping failed ({Marshal.GetLastWin32Error()})");
            _view = MapViewOfFile(_map, 0xF001F /* FILE_MAP_ALL_ACCESS */, 0, 0, new UIntPtr((ulong)bytes));
            if (_view == IntPtr.Zero) throw new InvalidOperationException($"MapViewOfFile failed ({Marshal.GetLastWin32Error()})");
            _event = CreateEventW(IntPtr.Zero, false, false, _cfg.Name + "_evt");
            Marshal.WriteInt32(_view, 0, (int)Magic);
            Marshal.WriteInt32(_view, 4, 2);
            Marshal.WriteInt32(_view, 8, ow);
            Marshal.WriteInt32(_view, 12, oh);
            Marshal.WriteInt32(_view, 16, c);
            Marshal.WriteInt32(_view, 20, Slots);
            Marshal.WriteInt64(_view, 24, slot);
            Marshal.WriteInt64(_view, 32, 0);
            unsafe
            {
                for (int i = 0; i < Slots; i++)  // the padding never changes: filled once, images go inside it
                    UnsafeUtility.MemSet((byte*)_view + HeaderBytes + i * slot + SlotHeaderBytes, _cfg.PadValue, slot - SlotHeaderBytes);
            }
            _seq = 0;
            Written = 0;
            StartCoroutine(EndOfFrames());
        }

        private void Release()
        {
            StopAllCoroutines();
            ReleaseTargets();
            if (_view != IntPtr.Zero) { UnmapViewOfFile(_view); _view = IntPtr.Zero; }
            if (_map != IntPtr.Zero) { CloseHandle(_map); _map = IntPtr.Zero; }
            if (_event != IntPtr.Zero) { CloseHandle(_event); _event = IntPtr.Zero; }
        }

        private void ReleaseTargets()
        {
            foreach (var rt in _owned) { rt.Release(); Destroy(rt); }
            _owned.Clear();
            _passes.Clear();
            _final = null;
            if (_screen != null) { _screen.Release(); Destroy(_screen); _screen = null; }
        }

        private void OnDestroy()
        {
            Release();
            if (_grayMat != null) Destroy(_grayMat);
            if (_identity != null) Destroy(_identity);
        }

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

        // ---- the GPU passes -----------------------------------------------------------------------------

        private Material GrayMaterial()
        {
            if (_grayMat != null) return _grayMat;
            var shader = Shader.Find(GrayShader);
            if (shader == null) throw new InvalidOperationException($"gray needs the game's shader {GrayShader}, not found");
            _identity = new Texture2D(256, 4, TextureFormat.RGBA32, false, true)
            {
                filterMode = FilterMode.Point, wrapMode = TextureWrapMode.Clamp,
            };
            var px = new Color32[256 * 4];
            for (int y = 0; y < 4; y++)
                for (int x = 0; x < 256; x++) px[y * 256 + x] = new Color32((byte)x, (byte)x, (byte)x, 255);
            _identity.SetPixels32(px);
            _identity.Apply(false, true);
            _grayMat = new Material(shader) { hideFlags = HideFlags.HideAndDontSave };
            _grayMat.SetTexture("_RgbTex", _identity);
            _grayMat.SetFloat("_Saturation", 0f);
            return _grayMat;
        }

        private RenderTexture Make(int w, int h, bool gray)
        {
            var rt = new RenderTexture(w, h, 0, gray ? RenderTextureFormat.R8 : RenderTextureFormat.ARGB32)
            {
                filterMode = FilterMode.Bilinear, wrapMode = TextureWrapMode.Clamp,
            };
            _owned.Add(rt);
            if (!rt.Create()) throw new InvalidOperationException($"cannot create a {w}x{h} texture on the GPU");
            return rt;
        }

        /// <summary>
        /// The passes, built once per hello for the screen of that moment: the crop is the source region of the first
        /// copy (no pass of its own); a resize halves each side while it is at least twice its target (with bilinear
        /// sampling a half is the exact average of each pixel pair when the side is even), then copies to the target;
        /// gray is one pass through the game's color-correction shader into a one-channel texture.
        /// </summary>
        private void Build()
        {
            ReleaseTargets();
            int sw = Screen.width, sh = Screen.height;
            _screen = new RenderTexture(sw, sh, 0, RenderTextureFormat.ARGB32) { filterMode = FilterMode.Bilinear };
            if (!_screen.Create()) throw new InvalidOperationException($"cannot create a {sw}x{sh} texture on the GPU");
            var cfg = _cfg;
            var crop = cfg.Crop ?? new RectInt(0, 0, sw, sh);
            var scale = new Vector2((float)crop.width / sw, (float)crop.height / sh);
            var offset = new Vector2((float)crop.x / sw, (float)crop.y / sh);  // y from the top: the screen copy is top-down
            RenderTexture cur = null;  // null = the screen copy
            int w = crop.width, h = crop.height;

            void Copy(int nw, int nh)
            {
                var dst = Make(nw, nh, false);
                _passes.Add(new Pass { Src = cur, Dst = dst, Scale = scale, Offset = offset });
                cur = dst; w = nw; h = nh;
                scale = Vector2.one; offset = Vector2.zero;
            }

            if (cfg.ResizeW > 0)
            {
                while (w / 2 >= cfg.ResizeW || h / 2 >= cfg.ResizeH)
                    Copy(w / 2 >= cfg.ResizeW ? w / 2 : w, h / 2 >= cfg.ResizeH ? h / 2 : h);
                if (w != cfg.ResizeW || h != cfg.ResizeH) Copy(cfg.ResizeW, cfg.ResizeH);
            }
            if (cur == null && cfg.Crop != null) Copy(w, h);  // a crop without a resize
            if (cfg.Gray)
            {
                GrayMaterial();
                var dst = Make(w, h, true);
                _passes.Add(new Pass { Src = cur, Dst = dst, Gray = true });
                cur = dst;
            }
            _final = cur != null ? cur : _screen;
            if (_final.width != _w || _final.height != _h)
                throw new InvalidOperationException($"frame share built {_final.width}x{_final.height}, expected {_w}x{_h}");
            _readFormat = cfg.Gray ? TextureFormat.R8 : TextureFormat.RGBA32;
            _screenW = sw; _screenH = sh; _stopped = false;
            Plugin.Log.LogInfo($"frame share: {_passes.Count} GPU passes, {_w}x{_h}x{_c}"
                + (cfg.PadW > 0 ? $" padded to {_outW}x{_outH}" : ""));
        }

        private void Grab()
        {
            int frame = Time.frameCount;
            double qpc = Server.Qpc();
            if (Screen.width != _screenW || Screen.height != _screenH)
            {
                if (!_stopped) Plugin.Log.LogWarning($"frame share: the screen is now {Screen.width}x{Screen.height}, "
                    + $"not {_screenW}x{_screenH}; no frames until the next hello");
                _stopped = true;
                return;
            }
            ScreenCapture.CaptureScreenshotIntoRenderTexture(_screen);
            foreach (var p in _passes)
            {
                var src = p.Src != null ? p.Src : _screen;
                if (p.Gray) Graphics.Blit(src, p.Dst, _grayMat);
                else Graphics.Blit(src, p.Dst, p.Scale, p.Offset);
            }
            var req = AsyncGPUReadback.Request(_final, 0, _readFormat);
            req.WaitForCompletion();
            if (req.hasError) throw new InvalidOperationException("frame readback failed");
            Write(req.GetData<byte>(), frame, qpc);
        }

        // ---- the ring -----------------------------------------------------------------------------------

        private unsafe void Write(NativeArray<byte> data, int frame, double qpc)
        {
            if (_view == IntPtr.Zero) return;
            long s = _seq + 1, slotBytes = SlotBytes(_outW, _outH, _c);
            IntPtr slot = _view + (int)(HeaderBytes + (s % Slots) * slotBytes);
            Marshal.WriteInt64(slot, 0, -1);
            Thread.MemoryBarrier();
            byte* src = (byte*)NativeArrayUnsafeUtility.GetUnsafeReadOnlyPtr(data);
            byte* dst = (byte*)slot + SlotHeaderBytes;
            int srcC = _readFormat == TextureFormat.R8 ? 1 : 4;
            int ox = (_outW - _w) / 2, oy = (_outH - _h) / 2;  // a pad centres the image
            for (int y = 0; y < _h; y++)
            {
                byte* s0 = src + (long)y * _w * srcC;
                byte* d0 = dst + ((long)(y + oy) * _outW + ox) * _c;
                if (srcC == _c) { UnsafeUtility.MemCpy(d0, s0, (long)_w * _c); continue; }
                for (int x = 0; x < _w; x++, s0 += 4, d0 += 3) { d0[0] = s0[0]; d0[1] = s0[1]; d0[2] = s0[2]; }  // RGB from RGBA
            }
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
