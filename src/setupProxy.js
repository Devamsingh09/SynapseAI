/**
 * Local development only (react-scripts loads this file for `npm start`).
 * Set DEV_BACKEND in .env.development.local to use a deployed backend:
 *
 *   DEV_BACKEND=https://your-backend.example.com
 *
 * Without it, requests go to http://localhost:8000 ("proxy" in package.json).
 */
const { createProxyMiddleware } = require("http-proxy-middleware");

const API_PATHS = ["/auth", "/thread", "/threads", "/chat", "/voice", "/upload", "/health", "/feedback"];

module.exports = function setupProxy(app) {
  const target = process.env.DEV_BACKEND;
  if (!target) return;
  app.use(
    createProxyMiddleware(
      // Page navigations (e.g. /feedback) stay with the React app.
      (path, req) =>
        API_PATHS.some((p) => path === p || path.startsWith(`${p}/`)) &&
        !(req.method === "GET" && req.headers.accept?.includes("text/html")),
      {
        target,
        changeOrigin: true,
        onProxyRes(proxyRes) {
          // The dev server compresses responses, which would hold back streamed
          // answers until they are complete.
          proxyRes.headers["cache-control"] = "no-cache, no-transform";
        },
      }
    )
  );
};
