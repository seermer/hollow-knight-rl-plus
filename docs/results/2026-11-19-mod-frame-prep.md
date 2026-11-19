# The mod's frame preparation: gray, crop, resize, pad (2026-11-19)

The helper mod (protocol 0.4.0) prepares observations itself, set per connection in the hello
(`frame_share {color, crop, size, pad, pad_value}`, mods/HKRLBridge/protocol/PROTOCOL.md). Screen capture, the frame
marker, the asynchronous readback and `flip_y` are gone.

**Decision: crop → resize → gray, all on the GPU; pad last, on the CPU.**

## How gray is made on the GPU

Unity 6 cannot compile shaders at runtime and no Unity editor is installed to build one. The game ships Unity's
standard `Hidden/ColorCorrectionCurvesSimple` (its camera uses `ColorCorrectionCurves`). With an identity curve
texture and saturation 0 it writes luminance (Unity's weights, 0.22 R + 0.707 G + 0.071 B; OpenCV uses 0.299/0.587/
0.114) into a one-channel texture, so only 1 byte per pixel is read back.

## Benchmark

Real game, Hornet fight, step-locked, random actions, game window behind other windows; through `HKEnv.step` (input,
4 game frames, the mod's preparation and readback, Python's copy and observation pipeline). Crop: the centre
960×540 of the 1280×720 screen. 300 steps per configuration, configurations interleaved, 3 rounds; the median of
the 3 rounds, and the mod's mean preparation time (end of frame → written to shared memory). Script: a scratch
script with temporary mod options (`order`, `gray_on`) that are not in the final mod.

| Order (GPU gray) | 160×90: steps/s, prep ms | 640×360 | 960×540 (crop only) |
|---|---|---|---|
| gray → crop → resize | 141.1, 0.47 | 140.1, 0.51 | 139.5, 0.54 |
| gray → resize → crop | 141.7, 0.45 | 140.6, 0.47 | 140.1, 0.48 |
| crop → gray → resize | 141.1, 0.46 | 141.2, 0.46 | 141.5, 0.48 |
| **crop → resize → gray** | 140.1, 0.46 | 141.5, 0.47 | 140.6, 0.49 |
| resize → gray → crop | 141.0, 0.45 | 140.2, 0.47 | 140.4, 0.48 |
| resize → crop → gray | 141.2, 0.46 | 141.5, 0.46 | 139.1, 0.50 |
| gray in the mod, on the CPU | 138.6, 0.45 | 136.0, 0.68 | 130.9, 0.87 |
| gray in Python (RGB from the mod) | 140.2, 0.46 | 136.1, 0.59 | 131.2, 0.80 |

Round-to-round spread was about ±2 steps/s.

- **The order on the GPU does not matter for speed.** All six are within the round-to-round noise at every size;
  the GPU passes are tiny next to the frame copy and the readback. Gray first (on the full 1280×720 frame) has the
  highest preparation time at every size, by 0.02–0.06 ms.
- **Gray on the GPU matters at larger sizes:** reading back 4 bytes per pixel and graying on the CPU (in the mod or
  in Python) costs 3–7% of the speed at 640×360 and above; at 160×90 nothing.
- **Why crop → resize → gray:** as fast as any; the crop box stays exact in screen pixels (a resize first would move
  it to fractional pixels and blur it); a resize from the cropped box halves its own pixels (exact pair averages on even sides), and gray runs on
  the smallest image. Pad: last, on the CPU. The padding is filled once per ring slot when the ring is made and the
  image is copied inside it, so it costs nothing per frame (measured: 140.1 steps/s with and without). Padding
  earlier would only resize or gray constant pixels.

## Live check of the final mod

Each option alone and combined, 200 steps each: full RGB 1280×720 (107.5 steps/s, 1.40 ms; the RGB readback and
copy of a full frame), RGB crop + 160×90, gray 84×84 (non-16:9), gray crop + resize + pad to 96×96 with value 255
(the padding verified), gray crop of the bottom-right corner only. Refused at the hello with a clear message: a crop
outside the screen, an unknown option (`readback`), a pad smaller than the image, an unknown color. Frames upright,
crops at the right place, RGB channels in order.
