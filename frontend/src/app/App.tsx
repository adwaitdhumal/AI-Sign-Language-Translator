/**
 * Application shell: Promotes LiveSessionView as the primary
 * AI Translation Studio experience.
 */

import { LiveSessionView } from "@/features/translation/LiveSessionView";

export function App() {
  return (
    <main className="flex min-h-screen flex-col items-center bg-background px-4 py-6 sm:px-8 sm:py-8 text-foreground">
      <LiveSessionView />
    </main>
  );
}

