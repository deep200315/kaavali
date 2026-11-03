import { useQuery } from "@tanstack/react-query";
import { Link, Outlet } from "@tanstack/react-router";
import { healthQuery } from "../api.ts";

function ApiStatus() {
  const health = useQuery({ ...healthQuery, refetchInterval: 30_000 });
  if (health.isPending) return <span className="api-status">API …</span>;
  if (health.isError)
    return (
      <span className="api-status api-down" title={health.error.message}>
        <span className="status-dot" aria-hidden="true" />
        API unreachable
      </span>
    );
  return (
    <span className="api-status api-up">
      <span className="status-dot" aria-hidden="true" />
      API {health.data.version}
    </span>
  );
}

export function Layout() {
  return (
    <>
      <header className="site-header">
        <div className="site-header-inner">
          <Link to="/" className="brand">
            Kaavali
            <span className="brand-sub">Indic support-agent red-team &amp; eval</span>
          </Link>
          <nav className="nav" aria-label="Main">
            <Link to="/" activeOptions={{ exact: true }} activeProps={{ className: "active" }}>
              Leaderboard
            </Link>
            <Link to="/attacks" activeProps={{ className: "active" }}>
              Attacks
            </Link>
            <Link to="/tradeoff" activeProps={{ className: "active" }}>
              Rail trade-off
            </Link>
          </nav>
          <ApiStatus />
        </div>
      </header>
      <main className="page">
        <Outlet />
      </main>
    </>
  );
}

export function NotFound() {
  return (
    <div className="state">
      <p className="state-title">Page not found</p>
      <p className="state-detail">
        <Link to="/">Back to the leaderboard</Link>
      </p>
    </div>
  );
}
