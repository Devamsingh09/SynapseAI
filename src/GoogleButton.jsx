import React, { useEffect, useRef, useState } from "react";
import { useSearchParams } from "react-router-dom";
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

const ERRORS = {
  409: "An account with this email already exists. Please sign in with your password.",
  503: "We couldn't reach Google. Please try again in a moment.",
};

/**
 * "Sign in / Sign up with Google", in the same tab: Google sends the browser
 * to /auth/google/callback on the server, which signs in and opens the app, or
 * returns to /login?google_error=<status>. (A popup can be blocked or end up
 * behind the window, and then the button seems to do nothing.)
 *
 * Shows nothing unless the server has a Google client id and Google's script
 * loads, so email and password sign-in never depends on it.
 * `text`: "signin_with" or "signup_with".
 */
export default function GoogleButton({ text }) {
  const { authConfig } = useAuth();
  const [params] = useSearchParams();
  const holder = useRef(null);
  const [ready, setReady] = useState(false);
  const errorCode = params.get("google_error");

  useEffect(() => {
    let active = true;
    (async () => {
      try {
        const { google_client_id: clientId } = await authConfig();
        if (!clientId || !active) return;
        await loadGoogleScript();
        if (!active || !holder.current) return;
        window.google.accounts.id.initialize({
          client_id: clientId,
          ux_mode: "redirect",
          login_uri: `${window.location.origin}/auth/google/callback`,
        });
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
  }, [authConfig, text]);

  return (
    <>
      {errorCode && (
        <div className="inline-alert error" role="alert" style={{ marginTop: 16 }}>
          {ERRORS[errorCode] || "Google sign-in didn't work. Please try again."}
        </div>
      )}
      <div className="auth-google" hidden={!ready}>
        <div className="auth-or">or</div>
        <div className="auth-google-button" ref={holder} />
      </div>
    </>
  );
}
