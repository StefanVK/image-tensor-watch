// Messages between the extension host and the Image & Tensor Watch webview.
import type { DisplayFormat, ElementType } from './core/pixelTypes';

export type Section = 'watch' | 'locals';

export interface ItemInfo {
  width: number;
  height: number;
  channels: number;          // channels after packing (NV12/YUY2 -> 3)
  elementType: ElementType;
  format: DisplayFormat;
  bytes: number;             // bytes that will be read from the debuggee
  typeName: string;
  source: string;
  range?: [number, number];
  /**
   * N-d tensor: the image message carries the whole tensor (contiguous, C order); width/height/channels/
   * format describe its default 2-D slice.
   */
  tensor?: { shape: number[]; dtype: string };
}

export interface ItemState {
  id: string;
  section: Section;
  expr: string;
  status: 'ok' | 'error' | 'pending' | 'unavailable';
  error?: string;
  info?: ItemInfo;
}

export interface HostState {
  generation: number;
  debugging: boolean;
  running: boolean;
  frameName?: string;
  items: ItemState[];
}

export type ToWebview =
  | { type: 'state'; state: HostState }
  | {
      type: 'image'; id: string; generation: number; info: ItemInfo;
      buffer: ArrayBuffer;   // packed interleaved pixels (FLOAT16/BFLOAT16 as float32, INT64 as float64), or a whole tensor
      partial: boolean;      // some bytes were unreadable (zero-filled)
    }
  | { type: 'imageError'; id: string; generation: number; error: string }
  | { type: 'show'; id: string; newView?: boolean }
  | { type: 'saved'; path: string }
  /** A command chosen from the webview context menu over an image view. */
  | { type: 'contextCommand'; command: string; hostId: string; viewIndex: number };

export type FromWebview =
  | { type: 'ready'; hostId?: string }
  | { type: 'notify'; level: 'info' | 'warning'; text: string }
  /** Put this PNG on the system clipboard (the webview's own clipboard access failed). */
  | { type: 'copyImage'; name: string; dataUrl: string; width: number; height: number }
  | { type: 'addWatch'; expr: string }
  | { type: 'editWatch'; id: string; expr: string }
  | { type: 'removeWatch'; id: string }
  | { type: 'requestImage'; id: string; generation: number }
  | { type: 'refresh' }
  | { type: 'savePng'; name: string; dataUrl: string }
  | { type: 'copy'; text: string }
  | { type: 'log'; text: string };
