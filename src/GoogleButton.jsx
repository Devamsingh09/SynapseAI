import React, { useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { useAuth } from "./AuthContext";

const SCRIPT_URL = "https://accounts.google.com/gsi/client";
let scriptPromise = null;

function loadGoogleScript() {
  if (window.google?.accounts?.id) return Promise.resolve();
  if (!scriptPromise) {
    scriptPromise = new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = SCRIPT_URL;
      script.async = true;
      script.onload = resolve;
      script.onerror = () => {
        scriptPromise = null;      // tried again the next time the page opens
        script.remove();
        reject(new Error("Google's sign-in script didn't load"));
      };
      document.head.appendChild(script);
    });
  }
  return scriptPromise;
}

/**
 * "Sign in / Sign up with Google". Shows nothing unless the server has a
 * Google client id and Google's script loads, so email and password sign-in
 * never depends on it. `text`: "signin_with" or "signup_with".
 */
export default function GoogleButton({ text }) {
  const { authConfig, loginWithGoogle } = useAuth();
  const navigate = useNavigate();
  const holder = useRef(null);
  const [ready, setReady] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    let active = true;

    async function onCredential({ credential }) {
      if (!active) return;
      setError(null);
      setBusy(true);
      try {
        await loginWithGoogle(credential);
        navigate("/", { replace: true });
      } catch (err) {
        if (active) {
          setError(err.message);
          setBusy(false);
        }
      }
    }

    (async () => {
      try {
        const { google_client_id: clientId } = await authConfig();
        if (!clientId || !active) return;
        await loadGoogleScript();
        if (!active || !holder.current) return;
        window.google.accounts.id.initialize({ client_id: clientId, callback: onCredential });
        setReady(true);
        const width = Math.min(400, Math.max(200, holder.current.parentElement.parentElement.clientWidth - 64));
        holder.current.replaceChildren();
        window.google.accounts.id.renderButton(holder.current, {
          type: "standard", theme: "outline", size: "large", shape: "rectangular",
          logo_alignment: "center", text, width,
        });
      } catch {
        /* the button stays hidden; email and password still work */
      }
    })();

    return () => { active = false; };
  }, [authConfig, loginWithGoogle, navigate, text]);

  return (
    <div className="auth-google" hidden={!ready}>
      <div className="auth-or">or</div>
      <div className="auth-google-button" ref={holder} aria-busy={busy} />
      {busy && <div className="inline-alert info" role="status" style={{ marginTop: 12 }}>Signing in with Google…</div>}
      {error && <div className="inline-alert error" role="alert" style={{ marginTop: 12 }}>{error}</div>}
    </div>
  );
}
