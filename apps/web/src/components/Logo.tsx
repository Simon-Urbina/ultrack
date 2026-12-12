/** Marca Ultrack: la "U" es la estela de un disco en vuelo que termina en el disco. */
export function LogoMark({ size = 24 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" aria-hidden>
      <defs>
        <linearGradient id="ut-trail" x1="0" y1="0" x2="1" y2="0">
          <stop offset="0" stopColor="#d4ff3a" stopOpacity="0.15" />
          <stop offset="1" stopColor="#d4ff3a" />
        </linearGradient>
      </defs>
      <path d="M4.5 3.5v8.2a7.5 7.5 0 0 0 15 0V8.2" fill="none" stroke="url(#ut-trail)" strokeWidth="2.6" strokeLinecap="round" />
      <ellipse cx="19.5" cy="4.6" rx="3.4" ry="1.5" fill="#d4ff3a" transform="rotate(-18 19.5 4.6)" />
    </svg>
  );
}

export function Wordmark() {
  return (
    <span className="flex items-center gap-2">
      <LogoMark />
      <span className="display text-[22px] font-bold leading-none tracking-[0.06em] text-gray-50">
        UL<span className="text-volt">TRACK</span>
      </span>
    </span>
  );
}
