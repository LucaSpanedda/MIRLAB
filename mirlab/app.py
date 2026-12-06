"""MIRLAB app: starts the local server and opens it in its own window.

    python3 -m mirlab                # own window (pywebview)
    python3 -m mirlab file.wav       # ... with that file loaded (read only)
    python3 -m mirlab --browser      # in the default browser instead
    python3 -m mirlab --mute         # playback disabled (for tests)

Window mode: closing the main window closes the plot windows, stops the
server and deletes the temporary files.
Browser mode (also the fallback when pywebview is missing): the server
stops a few seconds after the page is closed, or after IDLE_EXIT_S without
requests.
"""
import argparse
import atexit
import signal
import sys
import threading
import time
import webbrowser

from mirlab.server import App, start_server

BYE_GRACE_S = 8          # browser mode: stop this long after the page says bye
IDLE_EXIT_S = 6 * 3600   # browser mode: stop after this long without requests


class Api:
    """Functions the page can call as window.pywebview.api.<name>()."""

    def __init__(self, app, base_url):
        self._app = app
        self._base_url = base_url
        self._plot_windows = []
        self._save_dir = None

    def choose_file(self):
        """Native open dialog; the file is read in place. Returns the same
        JSON as /api/load, {"cancelled": true}, or {"error": "..."}."""
        import webview
        win = webview.windows[0]
        types = ("Audio files (*.wav;*.aif;*.aiff;*.flac;*.ogg;*.mp3;*.m4a;*.caf;*.w64)", "All files (*.*)")
        paths = win.create_file_dialog(webview.FileDialog.OPEN, file_types=types)
        if not paths:
            return {"cancelled": True}
        try:
            return self._app.session.load_path(paths[0])
        except Exception as e:
            return {"error": f"Could not read this file as audio ({type(e).__name__}: {e})"}

    def save_file(self, name, b64):
        """Native save dialog for a file produced by a plot page (PNG, SVG, text)."""
        import base64
        import os
        import webview
        win = webview.active_window() or webview.windows[0]
        start = self._save_dir or os.path.expanduser("~/Downloads")
        paths = win.create_file_dialog(webview.FileDialog.SAVE, directory=start, save_filename=name)
        if not paths:
            return None
        path = paths if isinstance(paths, str) else paths[0]
        with open(path, "wb") as f:
            f.write(base64.b64decode(b64))
        self._save_dir = os.path.dirname(path)
        return path

    def open_plot(self, plot_id, title):
        import webview
        w = webview.create_window(title or "MIRLAB", f"{self._base_url}/plot/{plot_id}", js_api=self,
                                  width=1180, height=760, background_color="#FFFFFF")
        self._plot_windows.append(w)
        return True


def macos_identity():
    """On macOS the process is "Python": show MIRLAB's name and icon in the
    menu bar and the Dock instead. Harmless if anything is missing."""
    if sys.platform != "darwin":
        return
    try:
        from Foundation import NSBundle
        info = NSBundle.mainBundle().infoDictionary()
        info["CFBundleName"] = "MIRLAB"
        info["CFBundleDisplayName"] = "MIRLAB"
    except Exception:
        pass


def macos_icon():
    if sys.platform != "darwin":
        return
    try:
        from AppKit import NSApplication, NSImage
        from mirlab.registry import PACKAGE_DIR
        img = NSImage.alloc().initWithContentsOfFile_(str(PACKAGE_DIR / "ui" / "icon.png"))
        if img is not None:
            NSApplication.sharedApplication().setApplicationIconImage_(img)
    except Exception:
        pass


def run_window(app, url, mute):
    import webview
    macos_identity()
    api = Api(app, url)
    main = webview.create_window("MIRLAB", url + ("/?mute=1" if mute else "/"), js_api=api,
                                 width=1280, height=860, min_size=(760, 520),
                                 background_color="#FFFFFF")

    def on_closed():
        # the main window decides: close every plot window too
        for w in list(api._plot_windows):
            try:
                w.destroy()
            except Exception:
                pass

    main.events.closed += on_closed
    webview.start(macos_icon, private_mode=True)


def run_browser(app, url, mute):
    webbrowser.open(url + ("/?mute=1" if mute else "/"))
    print(f"MIRLAB running at {url}  (closes when the page is closed; Ctrl+C to quit)")
    try:
        while True:
            time.sleep(1)
            now = time.time()
            if getattr(app, "stop_requested", False):
                break
            if app.bye_at and now - app.bye_at > BYE_GRACE_S:
                break
            if now - app.last_request > IDLE_EXIT_S:
                break
    except KeyboardInterrupt:
        pass


def watch_signals(app):
    """SIGTERM / SIGINT -> close the windows, so the normal shutdown runs.
    The GUI main loop (Cocoa, GTK, ...) never returns to Python while it
    runs, so a Python signal handler would never be called: the signals are
    blocked here and a thread waits for them instead (POSIX only)."""
    if not hasattr(signal, "pthread_sigmask"):
        return
    sigs = {signal.SIGTERM, signal.SIGINT}
    signal.pthread_sigmask(signal.SIG_BLOCK, sigs)  # inherited by the threads started later

    def wait():
        signal.sigwait(sigs)
        app.stop_requested = True
        try:
            import webview
            for w in list(webview.windows):
                w.destroy()
        except Exception:
            pass

    threading.Thread(target=wait, daemon=True).start()


def main():
    ap = argparse.ArgumentParser(prog="mirlab", description="MIRLAB audio analysis")
    ap.add_argument("file", nargs="?", help="audio file to open (only read)")
    ap.add_argument("--browser", action="store_true", help="open in the default browser")
    ap.add_argument("--mute", action="store_true", help="disable playback")
    ap.add_argument("--port", type=int, default=0, help="server port (default: any free port)")
    opts = ap.parse_args()

    app = App()
    # temporary files go away however the process ends (window closed,
    # Ctrl+C, Quit from the Dock, kill)
    atexit.register(app.cleanup)
    watch_signals(app)
    if opts.file:
        try:
            app.session.load_path(opts.file)
        except Exception as e:
            print(f"Could not read {opts.file} as audio ({type(e).__name__}: {e})", file=sys.stderr)
    url = start_server(app, opts.port)
    try:
        if opts.browser:
            run_browser(app, url, opts.mute)
        else:
            try:
                import webview  # noqa: F401
            except ImportError:
                print("pywebview is not installed: opening in the browser instead "
                      "(pip install pywebview for the app window).", file=sys.stderr)
                run_browser(app, url, opts.mute)
            else:
                run_window(app, url, opts.mute)
    finally:
        if app.httpd is not None:
            threading.Thread(target=app.httpd.shutdown, daemon=True).start()
        app.cleanup()


if __name__ == "__main__":
    main()
