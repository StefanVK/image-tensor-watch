import * as vscode from 'vscode';
import { ImageWatchController } from './controller';

function nonce(): string {
  let s = '';
  const chars = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789';
  for (let i = 0; i < 32; i++) s += chars[Math.floor(Math.random() * chars.length)];
  return s;
}

export function webviewHtml(webview: vscode.Webview, extensionUri: vscode.Uri): string {
  const script = webview.asWebviewUri(vscode.Uri.joinPath(extensionUri, 'dist', 'webview.js'));
  const style = webview.asWebviewUri(vscode.Uri.joinPath(extensionUri, 'media', 'webview.css'));
  const n = nonce();
  return `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src ${webview.cspSource} data: blob:; style-src ${webview.cspSource} 'unsafe-inline'; script-src 'nonce-${n}';">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<link href="${style}" rel="stylesheet">
<title>Image & Tensor Watch</title>
</head>
<body>
<div id="app"></div>
<script nonce="${n}" src="${script}"></script>
</body>
</html>`;
}

function webviewOptions(extensionUri: vscode.Uri): vscode.WebviewOptions {
  return {
    enableScripts: true,
    localResourceRoots: [vscode.Uri.joinPath(extensionUri, 'dist'), vscode.Uri.joinPath(extensionUri, 'media')],
  };
}

/** Editor-area panel. */
export class ImageWatchPanel {
  static current: ImageWatchPanel | undefined;
  private readonly disposables: vscode.Disposable[] = [];

  static show(extensionUri: vscode.Uri, controller: ImageWatchController, column?: vscode.ViewColumn, preserveFocus = true): ImageWatchPanel {
    if (ImageWatchPanel.current) {
      ImageWatchPanel.current.panel.reveal(column ?? ImageWatchPanel.current.panel.viewColumn, preserveFocus);
      return ImageWatchPanel.current;
    }
    const panel = vscode.window.createWebviewPanel('imageWatch', 'Image & Tensor Watch', { viewColumn: column ?? vscode.ViewColumn.Beside, preserveFocus }, {
      ...webviewOptions(extensionUri),
      retainContextWhenHidden: true,
    });
    ImageWatchPanel.current = new ImageWatchPanel(panel, extensionUri, controller);
    return ImageWatchPanel.current;
  }

  static revive(panel: vscode.WebviewPanel, extensionUri: vscode.Uri, controller: ImageWatchController): void {
    panel.webview.options = webviewOptions(extensionUri);
    ImageWatchPanel.current = new ImageWatchPanel(panel, extensionUri, controller);
  }

  private constructor(readonly panel: vscode.WebviewPanel, extensionUri: vscode.Uri, controller: ImageWatchController) {
    panel.iconPath = vscode.Uri.joinPath(extensionUri, 'media', 'icon.svg');
    panel.webview.html = webviewHtml(panel.webview, extensionUri);
    this.disposables.push(controller.attach(panel.webview));
    panel.onDidDispose(() => {
      ImageWatchPanel.current = undefined;
      this.disposables.forEach(d => d.dispose());
    }, null, this.disposables);
  }
}

/** Bottom-panel / sidebar view. */
export class ImageWatchViewProvider implements vscode.WebviewViewProvider {
  static readonly viewType = 'imageWatch.view';
  view: vscode.WebviewView | undefined;

  constructor(private readonly extensionUri: vscode.Uri, private readonly controller: ImageWatchController) {}

  resolveWebviewView(view: vscode.WebviewView): void {
    this.view = view;
    view.webview.options = webviewOptions(this.extensionUri);
    view.webview.html = webviewHtml(view.webview, this.extensionUri);
    const sub = this.controller.attach(view.webview);
    view.onDidDispose(() => { sub.dispose(); this.view = undefined; });
  }
}
