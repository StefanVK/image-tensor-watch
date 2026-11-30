import * as vscode from 'vscode';
import { TypeRegistry } from './debug/config';
import { ImageWatchController } from './panel/controller';
import { ImageWatchPanel, ImageWatchViewProvider } from './panel/host';

export interface ImageWatchApi {
  controller: ImageWatchController;
  registry: TypeRegistry;
}

/** Extracts an expression from the argument VS Code passes to debug view context-menu commands. */
function expressionFromArg(arg: unknown): string | undefined {
  if (typeof arg === 'string') return arg;
  if (!arg || typeof arg !== 'object') return undefined;
  const a = arg as Record<string, unknown>;
  const v = (a.variable ?? a) as Record<string, unknown>;
  const pick = (o: Record<string, unknown>) =>
    (typeof o.evaluateName === 'string' && o.evaluateName) ||
    (typeof o.expression === 'string' && o.expression) ||
    (typeof o.name === 'string' && o.name) || undefined;
  return pick(v) ?? pick(a);
}

export async function activate(context: vscode.ExtensionContext): Promise<ImageWatchApi> {
  const log = vscode.window.createOutputChannel('Image Watch');
  const registry = new TypeRegistry(log);
  const controller = new ImageWatchController(context, registry, log);
  const viewProvider = new ImageWatchViewProvider(context.extensionUri, controller);
  context.subscriptions.push(log, registry, controller);

  const showPanel = () => {
    if (viewProvider.view?.visible) return;
    ImageWatchPanel.show(context.extensionUri, controller);
  };

  const addAndShow = (expr: string | undefined) => {
    if (!expr) return;
    showPanel();
    controller.addWatch(expr, true);
  };

  context.subscriptions.push(
    vscode.window.registerWebviewViewProvider(ImageWatchViewProvider.viewType, viewProvider, { webviewOptions: { retainContextWhenHidden: true } }),
    vscode.window.registerWebviewPanelSerializer('imageWatch', {
      async deserializeWebviewPanel(panel) { ImageWatchPanel.revive(panel, context.extensionUri, controller); },
    }),
    vscode.commands.registerCommand('imageWatch.open', () => ImageWatchPanel.show(context.extensionUri, controller)),
    vscode.commands.registerCommand('imageWatch.addWatch', async (arg?: unknown) => {
      const expr = expressionFromArg(arg) ?? await vscode.window.showInputBox({
        prompt: 'Expression to watch as an image',
        placeHolder: 'img, *pImage, @mem(buf, FLOAT32, 1, w, h, stride)',
      });
      addAndShow(expr);
    }),
    vscode.commands.registerCommand('imageWatch.addVariable', (arg: unknown) => addAndShow(expressionFromArg(arg))),
    vscode.commands.registerCommand('imageWatch.addSelection', () => {
      const ed = vscode.window.activeTextEditor;
      if (!ed) return;
      let text = ed.document.getText(ed.selection);
      if (!text) {
        const range = ed.document.getWordRangeAtPosition(ed.selection.active, /[A-Za-z_][\w.\->\[\]]*/);
        text = range ? ed.document.getText(range) : '';
      }
      addAndShow(text.trim());
    }),
    vscode.commands.registerCommand('imageWatch.refresh', () => controller.scheduleRefresh(0)),
    vscode.commands.registerCommand('imageWatch.clearWatch', () => controller.clearWatches()),
    vscode.commands.registerCommand('imageWatch.reloadTypes', () => registry.reload()),
  );

  await registry.reload();
  return { controller, registry };
}

export function deactivate(): void { /* disposables handle cleanup */ }
