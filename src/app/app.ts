import { Component, inject, signal, computed, effect } from '@angular/core';
import { ImageAnalysisService, Detection, CameraFeed, SystemAnalysisResult } from './image-analysis.service';
import { DetectorService, RawDetection } from './detector.service';
import { CommonModule } from '@angular/common';

// Classes the detector emits
const MICROWAVE_CLASSES = new Set(['microwave']);
const PERSON_CLASSES = new Set(['person']);

/** Greedy non-max suppression on raw detections (per class). */
function nms(dets: RawDetection[], iouThreshold = 0.4): RawDetection[] {
  const byClass = new Map<string, RawDetection[]>();
  for (const d of dets) {
    if (!byClass.has(d.class)) byClass.set(d.class, []);
    byClass.get(d.class)!.push(d);
  }
  const out: RawDetection[] = [];
  for (const list of byClass.values()) {
    const sorted = list.slice().sort((a, b) => b.score - a.score);
    const kept: RawDetection[] = [];
    for (const cand of sorted) {
      let suppress = false;
      for (const k of kept) {
        if (iou(cand.bbox, k.bbox) > iouThreshold) {
          suppress = true;
          break;
        }
      }
      if (!suppress) kept.push(cand);
    }
    out.push(...kept);
  }
  return out;
}

function iou(a: [number, number, number, number], b: [number, number, number, number]): number {
  const [ax, ay, aw, ah] = a;
  const [bx, by, bw, bh] = b;
  const x1 = Math.max(ax, bx);
  const y1 = Math.max(ay, by);
  const x2 = Math.min(ax + aw, bx + bw);
  const y2 = Math.min(ay + ah, by + bh);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const union = aw * ah + bw * bh - inter;
  return union > 0 ? inter / union : 0;
}

@Component({
  selector: 'app-root',
  imports: [CommonModule],
  templateUrl: './app.html',
  styleUrl: './app.css',
})
export class App {
  private readonly analysisService = inject(ImageAnalysisService);
  private readonly detector = inject(DetectorService);

  public detectorStatus = computed(() => this.detector.loadStatus());

  // Tracks which feed images have already been run through the model
  private detectedFeeds = new Set<string>();

  // App core state signals
  public showMicrowaves = signal<boolean>(true);
  public showUsers = signal<boolean>(true);
  public showQueue = signal<boolean>(true);
  public showBystanders = signal<boolean>(true);

  public selectedFeedId = signal<string>('all'); // 'all' | 'feed-1' | 'feed-2'
  public hoveredDetection = signal<Detection | null>(null);
  public selectedDetection = signal<Detection | null>(null);

  // Computer Vision Pipeline state
  public cvMode = signal<'normal' | 'edges' | 'grayscale' | 'heatmap'>('normal');
  public feedTelemetry = signal<Record<string, {
    avgR: number;
    avgG: number;
    avgB: number;
    luminance: number;
    temp: string;
    boxAnalytics: Record<string, { rgb: string; hex: string; luminance: number; label: string }>;
  }>>({});

  // Scanning animation stage
  public scanStage = signal<'idle' | 'scanning' | 'complete'>('complete');

  // Fetching data from the service
  public feeds = computed<CameraFeed[]>(() => {
    if (this.scanStage() === 'scanning') {
      return this.analysisService.getFeeds().map(feed => ({
        ...feed,
        detections: [] // Hide detections during active scan
      }));
    }
    return this.analysisService.getFeeds();
  });

  public analysis = computed<SystemAnalysisResult>(() => this.analysisService.getAnalysisResult());
  public currentScenario = computed(() => this.analysisService.currentScenario());
  public activeCookingTimer = computed(() => this.analysisService.activeCookingTimer());

  // Helper getters
  public countByCategory(feed: CameraFeed, cat: string): number {
    return feed.detections.filter(d => d.class === cat).length;
  }

  constructor() {
    // Simulator countdown interval effect
    effect((onCleanup) => {
      if (this.analysisService.activeCookingTimer() !== null) {
        const interval = setInterval(() => {
          const current = this.analysisService.activeCookingTimer();
          if (current !== null && current > 0) {
            this.analysisService.activeCookingTimer.set(current - 1);
          } else if (current === 0) {
            // Change scenario when current cooking ends!
            if (this.analysisService.currentScenario() === 'initial') {
              this.triggerScenarioTransition();
            } else {
              this.analysisService.activeCookingTimer.set(null);
            }
          }
        }, 1000);
        onCleanup(() => clearInterval(interval));
      }
    });

    // Re-render CV filters on Canvas elements when active mode or scenario changes
    effect(() => {
      const mode = this.cvMode();
      const currentFeeds = this.feeds();
      setTimeout(() => {
        currentFeeds.forEach(feed => {
          const img = this.findFeedImg(feed);
          if (img && img.complete && img.naturalWidth > 0) {
            this.computeTelemetry(feed.id, img);
            this.applyFilterToCanvas(feed.id, img, img.naturalWidth, img.naturalHeight);
          }
        });
      }, 50);
    });
  }

  private findFeedImg(feed: CameraFeed): HTMLImageElement | null {
    return (
      document.querySelector(`img[data-feed-id="${feed.id}"]`) as HTMLImageElement | null
    ) ?? (document.querySelector(`img[alt*="${feed.name}"]`) as HTMLImageElement | null);
  }

  public onImageLoaded(feedId: string, event: Event) {
    const img = event.target as HTMLImageElement;
    this.computeTelemetry(feedId, img);
    this.applyFilterToCanvas(feedId, img, img.naturalWidth, img.naturalHeight);
    if (!this.detectedFeeds.has(feedId)) {
      this.detectedFeeds.add(feedId);
      this.runDetection(feedId, img);
    }
  }

  /** Run COCO-SSD on the image and publish detections as percentage boxes. */
  private async runDetection(feedId: string, img: HTMLImageElement) {
    this.analysisService.isAnalyzing.set(true);
    try {
      const raw = await this.detector.detect(img);
      const w = img.naturalWidth || img.width;
      const h = img.naturalHeight || img.height;
      const detections = this.toDetections(feedId, raw, w, h);
      this.analysisService.setFeedDetections(feedId, detections);
    } catch (e) {
      console.error(`[detector] feed ${feedId} failed:`, e);
    } finally {
      this.analysisService.isAnalyzing.set(false);
    }
  }

  private toDetections(
    feedId: string,
    raw: RawDetection[],
    imgW: number,
    imgH: number,
  ): Detection[] {
    // Keep only microwave + person, then NMS to drop duplicate overlapping boxes
    const filtered = raw.filter(
      r => MICROWAVE_CLASSES.has(r.class) || PERSON_CLASSES.has(r.class),
    );
    const kept = nms(filtered, 0.4);

    // Sort microwaves left-to-right for stable numbering
    const micro = kept
      .filter(r => MICROWAVE_CLASSES.has(r.class))
      .sort((a, b) => a.bbox[0] - b.bbox[0]);
    const people = kept.filter(r => PERSON_CLASSES.has(r.class));

    const out: Detection[] = [];
    micro.forEach((r, i) => {
      const [x, y, bw, bh] = r.bbox;
      out.push({
        id: `${feedId}-mw-${i + 1}`,
        label: `Microwave ${i + 1}`,
        confidence: Number(r.score.toFixed(2)),
        class: 'microwave',
        box: {
          x: (x / imgW) * 100,
          y: (y / imgH) * 100,
          width: (bw / imgW) * 100,
          height: (bh / imgH) * 100,
        },
        details: `Detected by OWL-ViT (prompt: "a microwave oven") with score ${(r.score * 100).toFixed(1)}%.`,
        matchedId: `mw-${i + 1}`,
      });
    });
    people.forEach((r, i) => {
      const [x, y, bw, bh] = r.bbox;
      out.push({
        id: `${feedId}-person-${i + 1}`,
        label: `Person ${i + 1}`,
        confidence: Number(r.score.toFixed(2)),
        class: 'user',
        box: {
          x: (x / imgW) * 100,
          y: (y / imgH) * 100,
          width: (bw / imgW) * 100,
          height: (bh / imgH) * 100,
        },
        details: `Detected by OWL-ViT (prompt: "a person") with score ${(r.score * 100).toFixed(1)}%.`,
      });
    });
    return out;
  }

  /** Lightweight average-color telemetry for the side panel. No box mutation. */
  private computeTelemetry(feedId: string, img: HTMLImageElement) {
    try {
      const width = img.naturalWidth || img.width;
      const height = img.naturalHeight || img.height;
      if (!width || !height) return;
      const canvas = document.createElement('canvas');
      canvas.width = width;
      canvas.height = height;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      ctx.drawImage(img, 0, 0, width, height);
      const data = ctx.getImageData(0, 0, width, height).data;
      let totalR = 0, totalG = 0, totalB = 0, samples = 0;
      const step = 40;
      for (let i = 0; i < data.length; i += step) {
        totalR += data[i];
        totalG += data[i + 1];
        totalB += data[i + 2];
        samples++;
      }
      const avgR = Math.round(totalR / samples);
      const avgG = Math.round(totalG / samples);
      const avgB = Math.round(totalB / samples);
      const luminance = Math.round(0.299 * avgR + 0.587 * avgG + 0.114 * avgB);
      this.feedTelemetry.update(prev => ({
        ...prev,
        [feedId]: {
          avgR,
          avgG,
          avgB,
          luminance,
          temp: avgR > avgB ? 'Warm Ambient' : 'Cool Daylight',
          boxAnalytics: {},
        },
      }));
    } catch (e) {
      console.error('Telemetry error:', e);
    }
  }

  public applyFilterToCanvas(feedId: string, img: HTMLImageElement, width: number, height: number) {
    const canvas = document.getElementById('cv-canvas-' + feedId) as HTMLCanvasElement;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    canvas.width = width;
    canvas.height = height;
    ctx.drawImage(img, 0, 0, width, height);

    const mode = this.cvMode();
    if (mode === 'normal') return;

    const imgData = ctx.getImageData(0, 0, width, height);
    const data = imgData.data;

    if (mode === 'grayscale') {
      for (let i = 0; i < data.length; i += 4) {
        const v = Math.round(0.299 * data[i] + 0.587 * data[i+1] + 0.114 * data[i+2]);
        data[i] = v;
        data[i+1] = v;
        data[i+2] = v;
      }
      ctx.putImageData(imgData, 0, 0);
    } else if (mode === 'heatmap') {
      for (let i = 0; i < data.length; i += 4) {
        const lum = (0.299 * data[i] + 0.587 * data[i+1] + 0.114 * data[i+2]) / 255;
        // Thermal ironbow conversion
        if (lum < 0.25) {
          data[i] = Math.round(lum * 4 * 128);
          data[i+1] = 0;
          data[i+2] = Math.round(50 + lum * 4 * 150);
        } else if (lum < 0.5) {
          data[i] = Math.round(128 + (lum - 0.25) * 4 * 127);
          data[i+1] = Math.round((lum - 0.25) * 4 * 120);
          data[i+2] = Math.round(200 - (lum - 0.25) * 4 * 200);
        } else if (lum < 0.75) {
          data[i] = 255;
          data[i+1] = Math.round(120 + (lum - 0.5) * 4 * 110);
          data[i+2] = 0;
        } else {
          data[i] = 255;
          data[i+1] = 230;
          data[i+2] = Math.round((lum - 0.75) * 4 * 255);
        }
      }
      ctx.putImageData(imgData, 0, 0);
    } else if (mode === 'edges') {
      // 3x3 simple Laplacian edge boundary gradient mapping
      const tempCanvas = document.createElement('canvas');
      tempCanvas.width = width;
      tempCanvas.height = height;
      const tempCtx = tempCanvas.getContext('2d');
      if (!tempCtx) return;
      tempCtx.putImageData(imgData, 0, 0);
      const srcData = imgData.data;

      const outputData = ctx.createImageData(width, height);
      const dst = outputData.data;

      for (let y = 1; y < height - 1; y++) {
        for (let x = 1; x < width - 1; x++) {
          const idx = (y * width + x) * 4;

          const rDiff = Math.abs(srcData[idx] - srcData[idx + 4]);
          const gDiff = Math.abs(srcData[idx + 1] - srcData[idx + 5]);
          const bDiff = Math.abs(srcData[idx + 2] - srcData[idx + 6]);

          const idxBelow = idx + (width * 4);
          const rDiffV = Math.abs(srcData[idx] - srcData[idxBelow]);
          const gDiffV = Math.abs(srcData[idx + 1] - srcData[idxBelow + 1]);
          const bDiffV = Math.abs(srcData[idx + 2] - srcData[idxBelow + 2]);

          const totalDiff = (rDiff + gDiff + bDiff + rDiffV + gDiffV + bDiffV) * 1.5;
          const val = Math.min(255, totalDiff);

          dst[idx] = 10;                     // cyber blue background tint
          dst[idx+1] = Math.round(val * 0.9 + 10); // cyber cyber cyan/green
          dst[idx+2] = Math.round(val + 15);
          dst[idx+3] = 255;
        }
      }
      ctx.putImageData(outputData, 0, 0);
    }
  }

  public runAnalyze() {
    this.scanStage.set('scanning');
    this.selectedDetection.set(null);
    // Force fresh detection on the next image pass
    this.detectedFeeds.clear();
    setTimeout(() => {
      this.scanStage.set('complete');
      this.feeds().forEach(feed => {
        const img = this.findFeedImg(feed);
        if (img && img.complete && img.naturalWidth > 0) {
          this.detectedFeeds.add(feed.id);
          this.runDetection(feed.id, img);
        }
      });
    }, 600);
  }

  public toggleOverlay(category: 'microwave' | 'user' | 'queue' | 'bystander') {
    if (category === 'microwave') this.showMicrowaves.set(!this.showMicrowaves());
    if (category === 'user') this.showUsers.set(!this.showUsers());
    if (category === 'queue') this.showQueue.set(!this.showQueue());
    if (category === 'bystander') this.showBystanders.set(!this.showBystanders());
  }

  public selectScenario(scenario: 'initial' | 'transition' | 'scenario-2') {
    this.analysisService.setScenario(scenario);
    this.runAnalyze();
  }

  private triggerScenarioTransition() {
    this.analysisService.setScenario('transition');
    this.runAnalyze();

    // Auto-advance to scenario 2 after 4 seconds of transition open door
    setTimeout(() => {
      if (this.analysisService.currentScenario() === 'transition') {
        this.analysisService.setScenario('scenario-2');
        this.runAnalyze();
      }
    }, 4000);
  }

  public shouldShowDetection(detection: Detection): boolean {
    if (!this.showMicrowaves() && detection.class === 'microwave') return false;
    if (!this.showUsers() && detection.class === 'user') return false;
    if (!this.showQueue() && detection.class === 'queue') return false;
    if (!this.showBystanders() && detection.class === 'bystander') return false;
    return true;
  }

  public getBadgeClass(detectionClass: string): string {
    switch (detectionClass) {
      case 'microwave': return 'bg-cyan-100 text-cyan-800 border-cyan-300';
      case 'user': return 'bg-emerald-100 text-emerald-800 border-emerald-300';
      case 'queue': return 'bg-amber-100 text-amber-800 border-amber-300';
      case 'bystander': return 'bg-slate-100 text-slate-800 border-slate-300';
      default: return 'bg-gray-100 text-gray-800 border-gray-300';
    }
  }

  public selectDetection(detection: Detection) {
    if (this.selectedDetection()?.id === detection.id) {
      this.selectedDetection.set(null);
    } else {
      this.selectedDetection.set(detection);
    }
  }
}
