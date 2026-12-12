import { useEffect, useMemo, useRef, useState } from "react";
import { CHUNK, loadFrames } from "./api";
import type { MatchData, TrackingFrame } from "./types";

/** Mantiene en memoria solo el bloque de frames que se está viendo y sus vecinos. La demo ya los trae todos. */
export function useFrames(data: MatchData, time: number, onError: (message: string) => void): MatchData {
  const { id } = data;
  const [chunks, setChunks] = useState<ReadonlyMap<string, TrackingFrame[]>>(new Map());
  const pending = useRef(new Set<string>());
  const wanted = useRef<string[]>([]);
  const current = Math.floor((time * data.fps) / CHUNK);
  const last = Math.floor((data.durationSec * data.fps) / CHUNK);

  useEffect(() => {
    if (id === "demo") return;
    const near = [current, current + 1, current - 1].filter((c) => c >= 0 && c <= last); // primero el que se está viendo
    wanted.current = near.map((c) => `${id}:${c}`);
    for (const c of near) {
      const key = `${id}:${c}`;
      if (chunks.has(key) || pending.current.has(key)) continue;
      pending.current.add(key);
      loadFrames(id, c)
        .then((frames) => setChunks((prev) => new Map([...prev, [key, frames] as const].filter(([k]) => wanted.current.includes(k)))))
        .catch((e) => onError(String(e.message ?? e)))
        .finally(() => pending.current.delete(key));
    }
    // chunks queda fuera: solo hay que pedir bloques al moverse a otro.
  }, [id, current, last, onError]);

  return useMemo(() => id === "demo" ? data
    : { ...data, frames: [current - 1, current, current + 1].flatMap((c) => chunks.get(`${id}:${c}`) ?? []) },
  [data, id, current, chunks]);
}
