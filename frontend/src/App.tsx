import { type FormEvent, useCallback, useEffect, useState } from "react";
import { ApiError, api, setAccessToken, type Health } from "./api";
import AgentPanel from "./components/AgentPanel";
import DocumentsPanel from "./components/DocumentsPanel";

type Tab = "docs" | "agent";

export default function App() {
  const [tab, setTab] = useState<Tab>("docs");
  const [health, setHealth] = useState<Health | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [authRequired, setAuthRequired] = useState(false);
  const [authConfigured, setAuthConfigured] = useState(false);
  const [tokenInput, setTokenInput] = useState("");
  const [loginError, setLoginError] = useState<string | null>(null);
  const [loginBusy, setLoginBusy] = useState(false);

  useEffect(() => {
    function requireAuthentication() {
      setAuthRequired(true);
      setHealth(null);
    }
    window.addEventListener("rag:auth-required", requireAuthentication);
    return () => window.removeEventListener("rag:auth-required", requireAuthentication);
  }, []);

  const refreshHealth = useCallback(async () => {
    try {
      const h = await api.health();
      setHealth(h);
      setError(null);
    } catch (e) {
      if (e instanceof ApiError && e.status === 401) {
        setAuthRequired(true);
        setHealth(null);
        setError(null);
      } else {
        setError(`Backend not reachable: ${(e as Error).message}`);
      }
    }
  }, []);

  useEffect(() => {
    void refreshHealth();
  }, [refreshHealth]);

  async function login(event: FormEvent) {
    event.preventDefault();
    setLoginBusy(true);
    setLoginError(null);
    setAccessToken(tokenInput.trim());
    try {
      setHealth(await api.health());
      setAuthRequired(false);
      setAuthConfigured(true);
      setTokenInput("");
    } catch (e) {
      setAccessToken(null);
      setLoginError(
        e instanceof ApiError && e.status === 401
          ? "That access token was not accepted."
          : `Could not sign in: ${(e as Error).message}`,
      );
    } finally {
      setLoginBusy(false);
    }
  }

  function logout() {
    setAccessToken(null);
    setHealth(null);
    setAuthRequired(true);
  }

  return (
    <div className="app">
      <header className="header">
        <div>
          <h1>RAG Agent Platform</h1>
          <p className="subtitle">Document Q&amp;A with citations · LangGraph tool agent</p>
        </div>
        {health && (
          <div className="badges">
            <span className={`badge ${health.mode}`} title="Whether a language model is configured">
              {health.mode === "live" ? `Live · ${health.provider} · ${health.model}` : "Offline demo · no LLM"}
            </span>
            <span className="badge neutral" title="Embedding model">
              {health.embeddings}
            </span>
          </div>
        )}
        {authConfigured && !authRequired && (
          <button className="button" onClick={logout}>Log out</button>
        )}
      </header>

      {error && <div className="alert error">{error}</div>}

      {authRequired ? (
        <main className="auth-wrap">
          <section className="card auth-card">
            <h2>Sign in</h2>
            <p className="muted">Enter the access token configured by the server administrator.</p>
            <form onSubmit={login}>
              <label htmlFor="access-token">Access token</label>
              <input
                id="access-token"
                type="password"
                autoComplete="current-password"
                value={tokenInput}
                onChange={(event) => setTokenInput(event.target.value)}
                required
              />
              {loginError && <div className="alert error">{loginError}</div>}
              <button className="button primary" disabled={loginBusy || !tokenInput.trim()}>
                {loginBusy ? "Signing in…" : "Continue"}
              </button>
            </form>
          </section>
        </main>
      ) : (
        <>
          <nav className="tabs" role="tablist">
            <button role="tab" aria-selected={tab === "docs"} onClick={() => setTab("docs")}>
              Document Q&amp;A
            </button>
            <button role="tab" aria-selected={tab === "agent"} onClick={() => setTab("agent")}>
              Tool Agent
            </button>
          </nav>

          <main>
            {tab === "docs" ? (
              <DocumentsPanel onChange={() => void refreshHealth()} />
            ) : (
              <AgentPanel health={health} />
            )}
          </main>
        </>
      )}
    </div>
  );
}
