const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('jarvisDesktop', {
  isElectron: true,
  platform: process.platform,
  minimize: () => ipcRenderer.invoke('jarvis-win-minimize'),
  toggleMaximize: () => ipcRenderer.invoke('jarvis-win-toggle-maximize'),
  toggleFullscreen: () => ipcRenderer.invoke('jarvis-win-toggle-fullscreen'),
});
