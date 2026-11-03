import { createRootRoute, createRoute, createRouter } from "@tanstack/react-router";
import { Layout, NotFound } from "./components/Layout.tsx";
import { AttacksPage } from "./pages/Attacks.tsx";
import { LeaderboardPage } from "./pages/Leaderboard.tsx";
import { RunPage } from "./pages/RunDetail.tsx";
import { TradeoffPage } from "./pages/Tradeoff.tsx";

const optionalString = (value: unknown) => (typeof value === "string" && value !== "" ? value : undefined);

const rootRoute = createRootRoute({ component: Layout, notFoundComponent: NotFound });

const leaderboardRoute = createRoute({ getParentRoute: () => rootRoute, path: "/", component: LeaderboardPage });

const attacksRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/attacks",
  validateSearch: (search: Record<string, unknown>): { run?: string } => {
    const run = optionalString(search.run);
    return run === undefined ? {} : { run };
  },
  component: AttacksPage,
});

const tradeoffRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/tradeoff",
  validateSearch: (search: Record<string, unknown>): { agent?: string } => {
    const agent = optionalString(search.agent);
    return agent === undefined ? {} : { agent };
  },
  component: TradeoffPage,
});

const runRoute = createRoute({ getParentRoute: () => rootRoute, path: "/runs/$runId", component: RunPage });

export const router = createRouter({
  routeTree: rootRoute.addChildren([leaderboardRoute, attacksRoute, tradeoffRoute, runRoute]),
  defaultPreload: "intent",
  scrollRestoration: true,
});

declare module "@tanstack/react-router" {
  interface Register {
    router: typeof router;
  }
}
