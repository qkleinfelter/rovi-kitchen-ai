import { Injectable, signal } from '@angular/core';
import { pipeline, env, type ZeroShotObjectDetectionPipeline } from '@huggingface/transformers';

// Allow remote model download (default behavior).
env.allowLocalModels = false;

export interface RawDetection {
  class: string;
  score: number;
  // [x, y, width, height] in pixels of the natural image
  bbox: [number, number, number, number];
}

export interface LoadStatus {
  state: 'idle' | 'loading' | 'ready' | 'error';
  message: string;
  progress?: number; // 0-100
}

const MODEL_ID = 'Xenova/owlvit-base-patch32';
const PROMPTS = ['a microwave oven', 'a person'];

@Injectable({ providedIn: 'root' })
export class DetectorService {
  public loadStatus = signal<LoadStatus>({ state: 'idle', message: 'Not loaded' });

  private pipelinePromise: Promise<ZeroShotObjectDetectionPipeline> | null = null;

  private getPipeline(): Promise<ZeroShotObjectDetectionPipeline> {
    if (!this.pipelinePromise) {
      this.loadStatus.set({ state: 'loading', message: 'Downloading model…', progress: 0 });
      this.pipelinePromise = pipeline('zero-shot-object-detection', MODEL_ID, {
        progress_callback: (data: any) => {
          console.log('[detector] progress', data);
          if (data?.status === 'progress' && typeof data.progress === 'number') {
            this.loadStatus.set({
              state: 'loading',
              message: `Downloading ${data.file ?? 'model'}…`,
              progress: Math.round(data.progress),
            });
          } else if (data?.status === 'ready') {
            this.loadStatus.set({ state: 'ready', message: 'Model ready' });
          } else if (data?.status === 'done') {
            this.loadStatus.set({ state: 'loading', message: `Loaded ${data.file ?? 'file'}`, progress: 100 });
          }
        },
      } as any)
        .then(p => {
          this.loadStatus.set({ state: 'ready', message: 'Model ready' });
          console.log('[detector] pipeline ready');
          return p as ZeroShotObjectDetectionPipeline;
        })
        .catch(err => {
          console.error('[detector] pipeline load failed:', err);
          this.loadStatus.set({ state: 'error', message: String(err?.message ?? err) });
          this.pipelinePromise = null;
          throw err;
        });
    }
    return this.pipelinePromise;
  }

  /** Run OWL-ViT zero-shot detection on an image. Returns boxes in image pixels. */
  public async detect(img: HTMLImageElement, threshold = 0.1): Promise<RawDetection[]> {
    const detector = await this.getPipeline();
    console.log('[detector] running inference on', img.src, 'natural', img.naturalWidth, 'x', img.naturalHeight);
    const result = (await detector(img.src, PROMPTS, {
      threshold,
      top_k: 25,
    })) as Array<{
      score: number;
      label: string;
      box: { xmin: number; ymin: number; xmax: number; ymax: number };
    }>;
    console.log('[detector] raw result', result);

    return result.map(r => {
      const xmin = r.box.xmin;
      const ymin = r.box.ymin;
      const bw = r.box.xmax - r.box.xmin;
      const bh = r.box.ymax - r.box.ymin;
      const cls = r.label.toLowerCase().includes('person') ? 'person' : 'microwave';
      return {
        class: cls,
        score: r.score,
        bbox: [xmin, ymin, bw, bh] as [number, number, number, number],
      };
    });
  }
}
