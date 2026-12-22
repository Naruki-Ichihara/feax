import {useEffect, useRef} from 'react';

/* The landing page's background follows the zone that holds the middle of the viewport:
 *   'bench'  the benchmark section    -> black   (html[data-ultra])
 *   'bright' its nonlinearity block    -> light   (html[data-ultra][data-bright]); once reached it
 *            holds to the end of the benchmark section, so the black does not flash back
 *   'code'   the multi-GPU code sample -> black   (html[data-ultra])
 * One store decides from all three, so zones that meet never undo each other's attribute. */

type Zone = 'bench' | 'bright' | 'code';
const on: Record<Zone, boolean> = {bench: false, bright: false, code: false};

function apply() {
  const root = document.documentElement;
  const dark = on.code || on.bench;
  const light = !on.code && on.bench && on.bright;
  if (dark) root.setAttribute('data-ultra', ''); else root.removeAttribute('data-ultra');
  if (light) root.setAttribute('data-bright', ''); else root.removeAttribute('data-bright');
}

const MARGIN: Record<Zone, string> = {
  bench: '-40% 0px -40% 0px',
  bright: '-45% 0px -45% 0px',
  code: '-40% 0px -40% 0px',
};

export function useThemeZone<T extends Element>(zone: Zone) {
  const ref = useRef<T>(null);
  useEffect(() => {
    const el = ref.current;
    if (!el || !('IntersectionObserver' in window)) return undefined;
    const io = new IntersectionObserver(([e]) => {
      const past = zone === 'bright' && e.boundingClientRect.bottom < (e.rootBounds?.top ?? 0);
      on[zone] = e.isIntersecting || past;
      apply();
    }, {rootMargin: MARGIN[zone]});
    io.observe(el);
    return () => { io.disconnect(); on[zone] = false; apply(); };
  }, [zone]);
  return ref;
}
