const { app, BrowserWindow, Menu, Tray, dialog, ipcMain, nativeImage, session, shell } = require('electron');
const { spawn } = require('child_process');
const fs = require('fs');
const http = require('http');
const net = require('net');
const os = require('os');
const path = require('path');

const HOST = '127.0.0.1';
const DEFAULT_PORT = 8766;

let mainWindow = null;
let tray = null;
let backendProc = null;
let wakeProc = null;
let activeUrl = `http://${HOST}:${DEFAULT_PORT}`;
let isQuitting = false;

// Ensure single instance
const gotLock = app.requestSingleInstanceLock();
if (!gotLock) {
  app.quit();
} else {
  app.on('second-instance', () => {
    if (mainWindow) {
      if (mainWindow.isMinimized()) mainWindow.restore();
      mainWindow.show();
      mainWindow.focus();
    }
  });
}

function getBackendCommand() {
  const isWin = process.platform === 'win32';
  const exeName = isWin ? 'jarvis-backend.exe' : 'jarvis-backend';

  // 1. Packaged Electron app: bundled PyInstaller sidecar in resources/backend/
  const packagedExe = path.join(process.resourcesPath || '', 'backend', exeName);
  if (fs.existsSync(packagedExe)) {
    return { cmd: packagedExe, baseArgs: [], cwd: path.dirname(packagedExe) };
  }

  // 2. Local unpacked build inside desktop/resources/backend/
  const localBuiltExe = path.join(__dirname, 'resources', 'backend', exeName);
  if (fs.existsSync(localBuiltExe)) {
    return { cmd: localBuiltExe, baseArgs: [], cwd: path.dirname(localBuiltExe) };
  }

  // 3. Dev fallback: project .venv Python
  const repoRoot = path.resolve(__dirname, '..');
  const venvPy = isWin
    ? path.join(repoRoot, '.venv', 'Scripts', 'python.exe')
    : path.join(repoRoot, '.venv', 'bin', 'python');
  if (fs.existsSync(venvPy)) {
    return { cmd: venvPy, baseArgs: [path.join(repoRoot, 'packaging', 'jarvis_backend.py')], cwd: repoRoot };
  }

  return null;
}

function probeJarvisHealth(port) {
  return new Promise((resolve) => {
    const req = http.get(`http://${HOST}:${port}/api/health`, { timeout: 900 }, (res) => {
      let body = '';
      res.on('data', (c) => { body += c; });
      res.on('end', () => {
        try {
          const json = JSON.parse(body);
          resolve(res.statusCode === 200 && json && json.status === 'ok' && 'tools_count' in json);
        } catch (_) {
          resolve(false);
        }
      });
    });
    req.on('error', () => resolve(false));
    req.on('timeout', () => { req.destroy(); resolve(false); });
  });
}

function findFreePort(startPort) {
  return new Promise((resolve) => {
    const tryPort = (port) => {
      const srv = net.createServer();
      srv.unref();
      srv.on('error', () => tryPort(port + 1));
      srv.listen(port, HOST, () => {
        const chosen = srv.address().port;
        srv.close(() => resolve(chosen));
      });
    };
    tryPort(startPort);
  });
}

async function waitForHealth(port, timeoutMs = 25000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (await probeJarvisHealth(port)) return true;
    await new Promise((r) => setTimeout(r, 300));
  }
  return false;
}

async function ensureBackendRunning() {
  // Reuse already-running local JARVIS backend (e.g. systemd service or another instance)
  for (const p of [DEFAULT_PORT, 8765, 8767]) {
    if (await probeJarvisHealth(p)) {
      activeUrl = `http://${HOST}:${p}`;
      return activeUrl;
    }
  }

  const spec = getBackendCommand();
  if (!spec) {
    throw new Error('JARVIS backend binary was not found in app resources.');
  }

  const port = await findFreePort(DEFAULT_PORT);
  const args = [...spec.baseArgs, '--host', HOST, '--port', String(port)];
  backendProc = spawn(spec.cmd, args, {
    cwd: spec.cwd,
    env: { ...process.env, JARVIS_PORT: String(port) },
    stdio: ['ignore', 'pipe', 'pipe'],
    windowsHide: true,
  });

  backendProc.on('exit', () => {
    backendProc = null;
  });

  const healthy = await waitForHealth(port, 30000);
  if (!healthy) {
    throw new Error(`JARVIS backend failed to start on http://${HOST}:${port} within 30s.`);
  }
  activeUrl = `http://${HOST}:${port}`;
  return activeUrl;
}

function toggleWakeDaemon() {
  if (wakeProc) {
    try { wakeProc.kill(); } catch (_) {}
    wakeProc = null;
    updateTrayMenu();
    return;
  }
  const spec = getBackendCommand();
  if (!spec) return;
  wakeProc = spawn(spec.cmd, [...spec.baseArgs, '--wake-daemon'], {
    cwd: spec.cwd,
    env: { ...process.env },
    stdio: 'ignore',
    windowsHide: true,
  });
  wakeProc.on('exit', () => {
    wakeProc = null;
    updateTrayMenu();
  });
  updateTrayMenu();
}

function updateTrayMenu() {
  if (!tray) return;
  const dataDir = path.join(os.homedir(), '.jarvis-os');
  const menu = Menu.buildFromTemplate([
    {
      label: 'Open JARVIS HUD',
      click: () => {
        if (mainWindow) {
          mainWindow.show();
          mainWindow.focus();
        }
      },
    },
    {
      label: 'Toggle Fullscreen',
      click: () => {
        if (mainWindow) {
          mainWindow.setFullScreen(!mainWindow.isFullScreen());
        }
      },
    },
    { type: 'separator' },
    {
      label: wakeProc ? 'Stop Wake Daemon (Active)' : 'Start Wake Daemon (Clap / Snap / Voice)',
      click: toggleWakeDaemon,
    },
    {
      label: 'Open Data Folder (~/.jarvis-os)',
      click: () => shell.openPath(dataDir),
    },
    { type: 'separator' },
    {
      label: 'Quit JARVIS OS',
      click: () => {
        isQuitting = true;
        app.quit();
      },
    },
  ]);
  tray.setContextMenu(menu);
}

function createTray() {
  const iconPath = path.join(__dirname, 'tray-icon.png');
  const img = fs.existsSync(iconPath)
    ? nativeImage.createFromPath(iconPath)
    : nativeImage.createEmpty();
  tray = new Tray(img);
  tray.setToolTip('JARVIS OS — Autonomous Tactical HUD');
  tray.on('click', () => {
    if (!mainWindow) return;
    if (mainWindow.isVisible()) mainWindow.focus();
    else mainWindow.show();
  });
  updateTrayMenu();
}

function createMainWindow() {
  const iconPath = path.join(__dirname, 'build', 'icon.png');
  mainWindow = new BrowserWindow({
    width: 1420,
    height: 900,
    minWidth: 960,
    minHeight: 640,
    title: 'JARVIS OS — Autonomous Tactical HUD',
    backgroundColor: '#040914',
    autoHideMenuBar: true,
    icon: fs.existsSync(iconPath) ? iconPath : undefined,
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: false,
    },
  });

  mainWindow.loadFile(path.join(__dirname, 'splash.html'));
  mainWindow.maximize();

  // Native window control IPC for HUD topbar Minimize / Maximize / Fullscreen buttons
  ipcMain.handle('jarvis-win-minimize', () => {
    if (mainWindow && !mainWindow.isDestroyed()) {
      if (mainWindow.isFullScreen()) mainWindow.setFullScreen(false);
      mainWindow.minimize();
      return true;
    }
    return false;
  });
  ipcMain.handle('jarvis-win-toggle-maximize', () => {
    if (mainWindow && !mainWindow.isDestroyed()) {
      if (mainWindow.isFullScreen()) {
        mainWindow.setFullScreen(false);
        return false;
      }
      if (mainWindow.isMaximized()) {
        mainWindow.unmaximize();
        return false;
      }
      mainWindow.maximize();
      return true;
    }
    return false;
  });
  ipcMain.handle('jarvis-win-toggle-fullscreen', () => {
    if (mainWindow && !mainWindow.isDestroyed()) {
      const next = !mainWindow.isFullScreen();
      mainWindow.setFullScreen(next);
      return next;
    }
    return false;
  });

  // Open external links in the user's default browser; keep localhost JARVIS outputs inside app
  mainWindow.webContents.setWindowOpenHandler(({ url }) => {
    if (url.startsWith(`http://${HOST}:`) || url.startsWith('http://localhost:')) {
      return { action: 'allow' };
    }
    shell.openExternal(url);
    return { action: 'deny' };
  });

  // Hide to tray when closed (keep automations & wake daemon alive); Cmd/Ctrl+Q or Tray->Quit exits fully
  mainWindow.on('close', (ev) => {
    if (!isQuitting && tray) {
      ev.preventDefault();
      mainWindow.hide();
    }
  });
}

function shutdownChildren() {
  if (wakeProc) {
    try { wakeProc.kill(); } catch (_) {}
    wakeProc = null;
  }
  if (backendProc) {
    try { backendProc.kill(); } catch (_) {}
    backendProc = null;
  }
}

app.whenReady().then(async () => {
  // Auto-grant microphone, camera & media permissions for localhost JARVIS HUD (Face ID + Voice)
  session.defaultSession.setPermissionRequestHandler((webContents, permission, callback) => {
    const url = webContents.getURL() || '';
    const isLocal = url.startsWith(`http://${HOST}:`) || url.startsWith('http://localhost:') || url.startsWith('file://');
    if (isLocal && ['media', 'audioCapture', 'videoCapture', 'clipboard-read', 'clipboard-sanitized-write', 'notifications'].includes(permission)) {
      callback(true);
      return;
    }
    callback(false);
  });

  createMainWindow();
  createTray();

  try {
    const url = await ensureBackendRunning();
    if (mainWindow && !mainWindow.isDestroyed()) {
      await mainWindow.loadURL(url);
    }
  } catch (err) {
    dialog.showErrorBox('JARVIS OS Startup Error', String(err && err.message ? err.message : err));
    isQuitting = true;
    app.quit();
  }
});

app.on('activate', () => {
  if (mainWindow) mainWindow.show();
});

app.on('before-quit', () => {
  isQuitting = true;
  shutdownChildren();
});

app.on('window-all-closed', () => {
  if (process.platform !== 'darwin' && isQuitting) {
    app.quit();
  }
});
