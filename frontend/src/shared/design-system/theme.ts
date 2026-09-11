/**
 * Typed access to motion tokens for use with the `motion` animation
 * library, which expects numeric seconds for transition durations
 * rather than CSS custom properties. Values here must stay in sync
 * with the --duration-* tokens declared in tokens.css.
 *
 * Component-level motion/animation work begins in Stage 5 - this file
 * exists now only so the token *values* have exactly one source of
 * truth from the start, per the project's design-token-first process.
 */

export const motionDurations = {
  fast: 0.12,
  base: 0.2,
  slow: 0.36,
} as const;

export const motionEasings = {
  standard: [0.4, 0, 0.2, 1],
  emphasized: [0.2, 0, 0, 1],
} as const;

export type MotionDuration = keyof typeof motionDurations;
export type MotionEasing = keyof typeof motionEasings;
