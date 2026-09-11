/// <reference types="vite/client" />

// Explicit fallback for CSS side-effect imports (e.g. `import "@/index.css"`),
// matching Vite's own packages/vite/client.d.ts declaration exactly. The
// reference above should normally supply this; it's restated directly here
// so the import resolves under `noUncheckedSideEffectImports` even if that
// reference doesn't take effect in a given environment. See
// docs/PROJECT_MASTER.md Section 8 for the investigation behind this.
declare module "*.css" {}
