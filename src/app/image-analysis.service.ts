import { Injectable, signal } from '@angular/core';

export interface BoundingBox {
  x: number;      // percentage of parent width (0-100)
  y: number;      // percentage of parent height (0-100)
  width: number;  // percentage
  height: number; // percentage
}

export interface Detection {
  id: string;
  label: string;
  confidence: number;
  class: 'microwave' | 'user' | 'queue' | 'bystander';
  box: BoundingBox;
  details?: string;
  matchedId?: string;
}

export interface CameraFeed {
  id: string;
  name: string;
  imageUrl: string;
  description: string;
  angle: string;
  detections: Detection[];
}

export interface SystemAnalysisResult {
  totalMicrowaves: number;
  activeMicrowaves: number;
  idleMicrowaves: number;
  activeUsersCount: number;
  waitingInLineCount: number;
  estimatedWaitTimeMinutes: number;
  crossCameraCorrelations: Array<{
    feed1Id: string;
    feed2Id: string;
    class: string;
    correlationConfidence: number;
    reason: string;
  }>;
}

interface FeedMeta {
  id: string;
  name: string;
  imageUrl: string;
  description: string;
  angle: string;
}

@Injectable({ providedIn: 'root' })
export class ImageAnalysisService {
  public isAnalyzing = signal<boolean>(false);
  public isSimulating = signal<boolean>(false);
  public currentCorrelationConfidence = signal<number>(0);
  public activeCookingTimer = signal<number | null>(null);
  public currentScenario = signal<'initial' | 'transition' | 'scenario-2'>('initial');

  // Real detection results, keyed by feed id. Populated from DetectorService output.
  private detectionsByFeed = signal<Record<string, Detection[]>>({
    'feed-1': [],
    'feed-2': [],
  });

  private readonly feedMeta: FeedMeta[] = [
    {
      id: 'feed-1',
      name: 'Camera Feed 1',
      imageUrl: 'assets/feed-1.jpg',
      description: 'Wide kitchen entry angle monitoring the microwave bank.',
      angle: 'West Entrance facing East',
    },
    {
      id: 'feed-2',
      name: 'Camera Feed 2',
      imageUrl: 'assets/feed-2.jpg',
      description: 'Side angle on counter space and microwave shelves.',
      angle: 'South Counter facing Northeast',
    },
  ];

  public setScenario(scenario: 'initial' | 'transition' | 'scenario-2') {
    this.currentScenario.set(scenario);
    if (scenario === 'initial') {
      this.activeCookingTimer.set(45);
    } else if (scenario === 'transition') {
      this.activeCookingTimer.set(null);
    } else {
      this.activeCookingTimer.set(120);
    }
  }

  /**
   * Store model detections for a given feed. Boxes are expected as percentages
   * (0-100) relative to the rendered image.
   */
  public setFeedDetections(feedId: string, detections: Detection[]) {
    this.detectionsByFeed.update(prev => ({ ...prev, [feedId]: detections }));
  }

  public getFeeds(): CameraFeed[] {
    const allDetections = this.detectionsByFeed();
    return this.feedMeta.map(meta => ({
      ...meta,
      detections: allDetections[meta.id] ?? [],
    }));
  }

  public getAnalysisResult(): SystemAnalysisResult {
    const feeds = this.getFeeds();
    const users = feeds.flatMap(f => f.detections.filter(d => d.class === 'user'));

    const perFeedMicroCounts = feeds.map(
      f => f.detections.filter(d => d.class === 'microwave').length
    );
    const totalMicrowaves = perFeedMicroCounts.length ? Math.max(...perFeedMicroCounts) : 0;

    const scenario = this.currentScenario();
    let scenarioActive = 0;
    if (scenario === 'initial') scenarioActive = 1;
    else if (scenario === 'transition') scenarioActive = 0;
    else scenarioActive = 1;
    const activeMicrowaves = Math.min(scenarioActive, totalMicrowaves);
    const idleMicrowaves = Math.max(0, totalMicrowaves - activeMicrowaves);

    // Cheap cross-camera pairing: sort each feed's microwaves left-to-right and zip.
    const f1Micro = (feeds[0]?.detections ?? [])
      .filter(d => d.class === 'microwave')
      .slice()
      .sort((a, b) => a.box.x - b.box.x);
    const f2Micro = (feeds[1]?.detections ?? [])
      .filter(d => d.class === 'microwave')
      .slice()
      .sort((a, b) => a.box.x - b.box.x);
    const pairCount = Math.min(f1Micro.length, f2Micro.length);
    const correlations: SystemAnalysisResult['crossCameraCorrelations'] = [];
    for (let i = 0; i < pairCount; i++) {
      correlations.push({
        feed1Id: f1Micro[i].id,
        feed2Id: f2Micro[i].id,
        class: 'microwave',
        correlationConfidence: Math.round(
          Math.min(f1Micro[i].confidence, f2Micro[i].confidence) * 100
        ),
        reason: `Left-to-right ordering match (index ${i + 1}).`,
      });
    }

    return {
      totalMicrowaves,
      activeMicrowaves,
      idleMicrowaves,
      activeUsersCount: users.length,
      waitingInLineCount: 0,
      estimatedWaitTimeMinutes: activeMicrowaves > 0 ? Math.round(activeMicrowaves * 1.5 * 10) / 10 : 0,
      crossCameraCorrelations: correlations,
    };
  }
}
