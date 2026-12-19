# --------------------------------------------------
# Local web page: settings form, progress, dashboard
# --------------------------------------------------
# Listens on 127.0.0.1 only. POSTs must come from this page (Origin check), and the Host header must be
# this address, so other websites can't drive it.

import html
import threading
import traceback
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources

from . import pipeline, smarthub, weather
from .config import CONFIG, paths

JOB = {"running": False, "lines": [], "error": None}
LOCK = threading.Lock()


def start_job(settings, password):
    """Run one update in the background; refuses if one is running."""
    with LOCK:
        if JOB["running"]:
            return False
        JOB.update(running=True, lines=[], error=None)

    def work():
        try:
            pipeline.run(settings, password, log=JOB["lines"].append)
        except smarthub.SmartHubError as e:
            JOB["error"] = str(e)
        except Exception as e:                       # show it on the page; details in the log file
            JOB["error"] = f"{type(e).__name__}: {e}"
            paths()["log"].write_text(traceback.format_exc())
        finally:
            JOB["running"] = False

    threading.Thread(target=work, daemon=True).start()
    return True


def page(title, body, refresh=False):
    head = '<meta http-equiv="refresh" content="2">' if refresh else ""
    css = resources.files("homeenergy").joinpath("templates/setup.css").read_text()
    return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{html.escape(title)}</title>'
            f'<meta name="viewport" content="width=device-width, initial-scale=1">{head}<style>{css}</style>'
            f'</head><body><main>{body}</main></body></html>').encode()


def setup_form(s, error=None):
    s = s or {}
    v = lambda k, d="": html.escape(str(s.get(k, d)))
    err = f'<p class="error">{html.escape(error)}</p>' if error else ""
    saved = s.get("username") and pipeline.saved_password(s["username"])
    return page("Home energy: settings", f"""
<h1>Home energy</h1>
<p class="sub">Your SmartHub login downloads your hourly use to this computer. Nothing is sent anywhere else
except your town (for the weather).</p>{err}
<form method="post" action="/setup" class="card">
  <label>SmartHub address<input name="api_url" required value="{v('api_url', CONFIG['default_api_url'])}"></label>
  <label>SmartHub username (email)<input name="username" required autocomplete="username" value="{v('username')}"></label>
  <label>Password<input name="password" type="password" autocomplete="current-password"
         placeholder="{'saved in your keychain: leave blank to keep it' if saved else ''}"></label>
  <label class="check"><input type="checkbox" name="remember" {'checked' if s.get('remember', True) else ''}>
         Remember the password in this computer's keychain (needed for automatic daily updates)</label>
  <label>Account number<input name="account" required value="{v('account')}">
         <small>On your bill, and on SmartHub's billing page.</small></label>
  <label>Service location number<input name="service_location" required value="{v('service_location')}">
         <small>In SmartHub, open Usage Explorer with your browser's developer tools on the Network tab; click
         the <code>poll</code> request and copy <code>serviceLocationNumber</code> from its payload.</small></label>
  <div class="row">
    <label>Town<input name="city" required value="{v('city')}"></label>
    <label>State<input name="state" required value="{v('state', 'GA')}" size="4"></label>
  </div>
  <label>Time zone<input name="timezone" required value="{v('timezone', CONFIG['default_timezone'])}"></label>
  <button type="submit">Save and download</button>
</form>""")


def progress():
    lines = "".join(f"<li>{html.escape(l)}</li>" for l in JOB["lines"][-40:])
    if JOB["running"]:
        return page("Updating...", f"<h1>Updating...</h1><ul class='log'>{lines}</ul>", refresh=True)
    if JOB["error"]:
        return page("Update failed", f"<h1>Update failed</h1><p class='error'>{html.escape(JOB['error'])}</p>"
                                     f"<ul class='log'>{lines}</ul><p><a href='/setup'>Settings</a> · <a href='/'>Dashboard</a></p>")
    return None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):                    # keep the terminal quiet (and form data out of it)
        pass

    def ok_host(self):
        port = self.server.server_address[1]
        return self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")

    def ok_origin(self):
        port = self.server.server_address[1]
        origin = self.headers.get("Origin") or self.headers.get("Referer", "")
        return any(origin.startswith(f"http://{h}:{port}") for h in ("127.0.0.1", "localhost"))

    def send(self, body, status=200):
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(body)

    def redirect(self, to):
        self.send_response(303)
        self.send_header("Location", to)
        self.end_headers()

    def do_GET(self):
        if not self.ok_host():
            return self.send(b"wrong host", 400)
        settings, dash = pipeline.load_settings(), paths()["dashboard"]
        if self.path == "/setup":
            return self.send(setup_form(settings))
        if self.path in ("/", "/index.html"):
            busy = progress()
            if busy:
                return self.send(busy)
            if settings is None or not dash.exists():
                return self.redirect("/setup")
            return self.send(dash.read_bytes())
        self.send(b"not found", 404)

    def do_POST(self):
        if not (self.ok_host() and self.ok_origin()):
            return self.send(b"forbidden", 403)
        size = min(int(self.headers.get("Content-Length", 0)), 64 * 1024)
        form = {k: v[0].strip() for k, v in urllib.parse.parse_qs(self.rfile.read(size).decode()).items()}
        settings = pipeline.load_settings()

        if self.path == "/update":
            if settings is None:
                return self.redirect("/setup")
            start_job(settings, None)
            return self.redirect("/")

        if self.path == "/setup":
            new = {k: form.get(k, "") for k in ("api_url", "username", "account", "service_location",
                                                 "city", "state", "timezone")}
            new["remember"] = "remember" in form
            try:
                new["api_url"] = smarthub.check_api_url(new["api_url"])
                if (settings or {}).get("city") == new["city"] and settings.get("state") == new["state"]:
                    new["lat"], new["lon"], new["place"] = settings["lat"], settings["lon"], settings["place"]
                else:
                    new["lat"], new["lon"], new["place"] = weather.geocode(new["city"], new["state"])
            except (smarthub.SmartHubError, ValueError, OSError) as e:
                return self.send(setup_form({**new}, str(e)), 400)
            password = form.get("password") or None
            if password and new["remember"]:
                pipeline.remember_password(new["username"], password)
            elif not new["remember"]:
                pipeline.forget_password(new["username"])
            pipeline.save_settings(new)
            if not password and not pipeline.saved_password(new["username"]):
                return self.send(setup_form(new, "Enter your SmartHub password."), 400)
            start_job(new, password)
            return self.redirect("/")
        self.send(b"not found", 404)


def serve(open_browser=True):
    port = CONFIG["port"]
    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}/"
    print(f"Home energy is running at {url}  (Ctrl+C to stop)")
    if open_browser:
        import webbrowser
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
