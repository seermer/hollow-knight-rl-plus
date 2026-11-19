using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

namespace HKRLBridge
{
    /// <summary>
    /// Loopback-only TCP server, one client at a time (a new connection replaces the old one).
    /// Framing: 4-byte little-endian length, then a UTF-8 JSON object. Received messages go to an inbox
    /// that the main thread drains; sends go through a writer thread so the game loop never blocks on I/O.
    /// </summary>
    internal sealed class Server
    {
        private const int MaxMessageBytes = 16 << 20;

        private readonly object _lock = new object();
        private readonly Queue<JObject> _inbox = new Queue<JObject>();
        private TcpListener _listener;
        private Connection _conn;
        private long _lastReceiveTicks;

        [System.Runtime.InteropServices.DllImport("kernel32.dll")] private static extern bool QueryPerformanceCounter(out long count);
        [System.Runtime.InteropServices.DllImport("kernel32.dll")] private static extern bool QueryPerformanceFrequency(out long freq);
        private static readonly double QpcFreq = QueryPerformanceFrequency(out long f) ? f : 1.0;

        /// <summary>
        /// Raw QueryPerformanceCounter in seconds: the same clock as Python's time.perf_counter() and WGC frame
        /// times. (Mono's Stopwatch is relative to process start, so it cannot be compared across processes.)
        /// </summary>
        internal static double Qpc()
        {
            QueryPerformanceCounter(out long c);
            return c / QpcFreq;
        }

        internal int Port { get; private set; }

        internal void Start(int port)
        {
            Port = port;
            _listener = new TcpListener(IPAddress.Loopback, port);
            _listener.Start();
            new Thread(AcceptLoop) { IsBackground = true, Name = "hkrl-accept" }.Start();
        }

        internal bool Connected => _conn != null && !_conn.Closed;

        /// <summary>Seconds since the last message from the client (heartbeats included).</summary>
        internal double SilenceSeconds => (Stopwatch.GetTimestamp() - Interlocked.Read(ref _lastReceiveTicks)) / (double)Stopwatch.Frequency;

        /// <summary>Takes all queued messages; if none and <paramref name="waitMs"/> &gt; 0, waits up to that long for one.</summary>
        internal List<JObject> Drain(int waitMs = 0)
        {
            lock (_lock)
            {
                if (_inbox.Count == 0 && waitMs > 0) Monitor.Wait(_lock, waitMs);
                var items = new List<JObject>(_inbox);
                _inbox.Clear();
                return items;
            }
        }

        internal void Send(JObject msg) => _conn?.Send(msg);

        private void Enqueue(JObject msg)
        {
            lock (_lock)
            {
                _inbox.Enqueue(msg);
                Monitor.PulseAll(_lock);
            }
        }

        private void AcceptLoop()
        {
            while (true)
            {
                TcpClient client;
                try { client = _listener.AcceptTcpClient(); }
                catch (Exception e) { Plugin.Log.LogError($"accept failed: {e.Message}"); return; }
                client.NoDelay = true;
                _conn?.Close();
                var conn = new Connection(client, this);
                _conn = conn;
                Interlocked.Exchange(ref _lastReceiveTicks, Stopwatch.GetTimestamp());
                Enqueue(new JObject { ["type"] = "_connected" });
                conn.Start();
            }
        }

        private sealed class Connection
        {
            private readonly TcpClient _client;
            private readonly Server _server;
            private readonly NetworkStream _stream;
            private readonly BlockingCollection<byte[]> _outbox = new BlockingCollection<byte[]>();
            internal volatile bool Closed;

            internal Connection(TcpClient client, Server server)
            {
                _client = client;
                _server = server;
                _stream = client.GetStream();
            }

            internal void Start()
            {
                new Thread(ReadLoop) { IsBackground = true, Name = "hkrl-read" }.Start();
                new Thread(WriteLoop) { IsBackground = true, Name = "hkrl-write" }.Start();
            }

            internal void Send(JObject msg)
            {
                if (Closed) return;
                byte[] body = Encoding.UTF8.GetBytes(msg.ToString(Formatting.None));
                var frame = new byte[4 + body.Length];
                BitConverter.GetBytes(body.Length).CopyTo(frame, 0);
                body.CopyTo(frame, 4);
                try { _outbox.Add(frame); } catch (InvalidOperationException) { }
            }

            internal void Close()
            {
                if (Closed) return;
                Closed = true;
                _outbox.CompleteAdding();
                try { _client.Close(); } catch { }
            }

            private void ReadLoop()
            {
                var header = new byte[4];
                try
                {
                    while (!Closed)
                    {
                        ReadExact(header, 4);
                        int n = BitConverter.ToInt32(header, 0);
                        if (n < 0 || n > MaxMessageBytes) throw new IOException($"bad message length {n}");
                        var body = new byte[n];
                        ReadExact(body, n);
                        Interlocked.Exchange(ref _server._lastReceiveTicks, Stopwatch.GetTimestamp());
                        var msg = JObject.Parse(Encoding.UTF8.GetString(body));
                        if ((string)msg["type"] == "ping")
                        {
                            Send(new JObject { ["type"] = "pong", ["re"] = msg["id"], ["qpc"] = Qpc() });
                            continue;
                        }
                        _server.Enqueue(msg);
                    }
                }
                catch (Exception e)
                {
                    if (!Closed) Plugin.Log.LogWarning($"connection lost: {e.Message}");
                }
                if (_server._conn == this) _server.Enqueue(new JObject { ["type"] = "_disconnected" });
                Close();
            }

            private void WriteLoop()
            {
                try
                {
                    foreach (var frame in _outbox.GetConsumingEnumerable()) _stream.Write(frame, 0, frame.Length);
                }
                catch (Exception e)
                {
                    if (!Closed) Plugin.Log.LogWarning($"write failed: {e.Message}");
                    Close();
                }
            }

            private void ReadExact(byte[] buf, int n)
            {
                int off = 0;
                while (off < n)
                {
                    int r = _stream.Read(buf, off, n - off);
                    if (r <= 0) throw new EndOfStreamException("client closed");
                    off += r;
                }
            }
        }
    }
}
