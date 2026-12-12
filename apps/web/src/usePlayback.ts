import { useCallback, useEffect, useRef, useState } from "react";

/** Reloj único del dashboard: si hay <video> manda el video; si no (demo), un reloj propio con rAF. */
export function usePlayback(durationSec: number, video: HTMLVideoElement | null) {
  const [time, setTime] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [rate, setRateState] = useState(1);
  const s = useRef({ time: 0, playing: false, rate: 1, last: 0 });

  useEffect(() => {
    let raf = 0;
    const tick = (now: number) => {
      const st = s.current;
      if (video) {
        st.time = video.currentTime;
        st.playing = !video.paused && !video.ended;
      } else if (st.playing) {
        st.time += ((now - st.last) / 1000) * st.rate;
        if (st.time >= durationSec) { st.time = durationSec; st.playing = false; }
      }
      st.last = now;
      setTime(st.time);
      setPlaying(st.playing);
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [video, durationSec]);

  const seek = useCallback((t: number) => {
    const c = Math.max(0, Math.min(durationSec, t));
    s.current.time = c;
    if (video) video.currentTime = c;
    setTime(c);
  }, [video, durationSec]);

  const toggle = useCallback(() => {
    const st = s.current;
    if (video) { if (video.paused) void video.play(); else video.pause(); return; }
    if (!st.playing && st.time >= durationSec) st.time = 0;
    st.playing = !st.playing;
  }, [video, durationSec]);

  const setRate = useCallback((r: number) => {
    s.current.rate = r;
    if (video) video.playbackRate = r;
    setRateState(r);
  }, [video]);

  return { time, playing, rate, seek, toggle, setRate };
}
