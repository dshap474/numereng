/**
 * Submissions route components, preloadable so they mount without a Suspense fallback.
 * USAGE: <Submissions />; void SubmissionModel.preload() before navigating to /submissions/<model>.
 */
import { preloadableLazy } from '$lib/react/preloadable';

export const Submissions = preloadableLazy(() => import('./+page.tsx'));
export const SubmissionModel = preloadableLazy(() => import('./[model]/+page.tsx'));
