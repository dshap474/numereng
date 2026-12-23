/**
 * Experiments route components, preloadable so they mount without a Suspense fallback.
 * USAGE: <Runs />; await Experiment.preload() before navigating to /experiments/<id>.
 */
import { preloadableLazy } from '$lib/react/preloadable';

export const Runs = preloadableLazy(() => import('./RunsWorkspace'));
export const Experiment = preloadableLazy(() => import('./[id]/+page.tsx'));

/** The experiment page's route chunk plus the workspace chunk it imports after mounting. */
export function preloadExperimentPage(): Promise<unknown> {
  return Promise.all([Experiment.preload(), import('./[id]/ExperimentWorkspace')]);
}
