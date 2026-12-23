import './+page.css';
import { Fragment, useRef } from 'react';
import { useElementRef, useMount } from '$lib/react/view';
import { startLaunchScene } from './launchScene';
export default function Page(_props: Record<string, never>) {
  const sceneCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const footerMetrics = [
    {
      label: 'CORR_NATIVE',
      value: '0.1214',
    },
    {
      label: 'CORR_ENDER20',
      value: '0.1182',
    },
    {
      label: 'BMC_LAST_200 | BMC_MEAN',
      value: '0.1042 | 0.0965',
    },
    {
      label: 'FNC_MEAN | MMC_MEAN',
      value: '0.0441 | 0.0187',
    },
  ];
  const _sceneRef = useElementRef<HTMLCanvasElement>((next) => {
    sceneCanvasRef.current = next;
  });
  useMount(() => {
    const motion = window.matchMedia('(prefers-reduced-motion: reduce)');
    const scene = sceneCanvasRef.current
      ? startLaunchScene(sceneCanvasRef.current, () => motion.matches)
      : null;
    const onMotionChange = () => scene?.update();
    motion.addEventListener('change', onMotionChange);
    return () => {
      motion.removeEventListener('change', onMotionChange);
      scene?.();
    };
  });
  return (
    <>
      <link rel="preconnect" href="https://fonts.googleapis.com" className="nui-qv4brr" />
      <link
        rel="preconnect"
        href="https://fonts.gstatic.com"
        crossOrigin="anonymous"
        className="nui-qv4brr"
      />
      <link
        href="https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&display=swap"
        rel="stylesheet"
        className="nui-qv4brr"
      />
      <div
        className={[
          'launch-mirror-shell -mx-8 -mt-14 -mb-8 flex h-screen min-h-0 flex-col overflow-x-hidden overflow-y-auto md:-mt-8',
          'nui-qv4brr',
        ]
          .filter(Boolean)
          .join(' ')}
      >
        <main className={['terminal', 'nui-qv4brr'].filter(Boolean).join(' ')}>
          <canvas
            ref={_sceneRef}
            className={['launch-scene', 'nui-qv4brr'].filter(Boolean).join(' ')}
          ></canvas>
          <nav className={['header-nav', 'nui-qv4brr'].filter(Boolean).join(' ')}>
            <span className={['sys-label', 'nui-qv4brr'].filter(Boolean).join(' ')}>
              {'LIVE_TELEMETRY'}
            </span>
          </nav>
          <div className={['display-header', 'nui-qv4brr'].filter(Boolean).join(' ')}>
            {'NUMERENG'}
          </div>
          <div className={['launch-subhead', 'nui-qv4brr'].filter(Boolean).join(' ')}>
            {'// A NUMERAI AGENTIC DEVELOPMENT ENGINE'}
          </div>
          <div className={['launch-spacer', 'nui-qv4brr'].filter(Boolean).join(' ')}></div>
          <div className={['footer-metrics', 'nui-qv4brr'].filter(Boolean).join(' ')}>
            {footerMetrics.length
              ? Array.from(footerMetrics).map((metric, __index) => (
                  <Fragment key={metric.label}>
                    <div className={['metric-item', 'nui-qv4brr'].filter(Boolean).join(' ')}>
                      <div className={['metric-label', 'nui-qv4brr'].filter(Boolean).join(' ')}>
                        {metric.label}
                      </div>
                      <div className={['metric-value', 'nui-qv4brr'].filter(Boolean).join(' ')}>
                        {metric.value}
                      </div>
                    </div>
                  </Fragment>
                ))
              : null}
          </div>
        </main>
      </div>
    </>
  );
}
