/**
 * Minimal Qdrant REST client used by the local vector store.
 *
 * The client intentionally mirrors the Cloudflare Worker contract used by the
 * existing vector search pipeline so the rest of the application does not need
 * to know which backend is configured.
 */

export interface QdrantConfig {
  url: string;
  apiKey?: string;
  collection?: string;
}

export interface QdrantPoint {
  id: number;
  values: number[];
  payload: Record<string, unknown>;
}

export interface QdrantMatch {
  id: string;
  score: number;
  payload: Record<string, unknown>;
}

export const DEFAULT_QDRANT_COLLECTION = 'github_stars';
const REQUEST_TIMEOUT_MS = 15000;

export function normalizeQdrantUrl(raw: string): string {
  const trimmed = raw.trim().replace(/\/+$/, '');
  if (!trimmed) return '';
  const url = new URL(trimmed);
  if (url.protocol !== 'http:' && url.protocol !== 'https:') {
    throw new Error('Qdrant URL must use http or https');
  }
  return url.toString().replace(/\/$/, '');
}

export function normalizeCollectionName(raw: string | undefined): string {
  const name = (raw || DEFAULT_QDRANT_COLLECTION).trim();
  if (!/^[A-Za-z0-9_-]{1,128}$/.test(name)) {
    throw new Error('Qdrant collection must be 1-128 characters of letters, numbers, _ or -');
  }
  return name;
}

interface QdrantResponse<T> {
  result?: T;
  status?: { error?: string } | string;
}

type QdrantSearchResult = Array<{
  id: number | string;
  score: number;
  payload?: Record<string, unknown>;
}>;

type QdrantCollectionInfo = {
  points_count?: number;
  config?: {
    params?: {
      vectors?: {
        size?: number;
      };
    };
  };
};

type QdrantScrollResult = {
  points?: Array<{ id: number | string }>;
  next_page_offset?: number | string | null;
};

export class QdrantClient {
  private readonly baseUrl: string;
  private readonly apiKey: string;
  readonly collection: string;

  constructor(config: QdrantConfig) {
    this.baseUrl = normalizeQdrantUrl(config.url);
    if (!this.baseUrl) throw new Error('Qdrant URL is required');
    this.apiKey = config.apiKey?.trim() ?? '';
    this.collection = normalizeCollectionName(config.collection);
  }

  private async request<T>(
    path: string,
    init: RequestInit = {},
    signal?: AbortSignal,
  ): Promise<T> {
    const headers: Record<string, string> = {
      'Content-Type': 'application/json',
      ...(init.headers as Record<string, string> | undefined),
    };
    if (this.apiKey) headers['api-key'] = this.apiKey;

    const response = await fetch(`${this.baseUrl}${path}`, {
      ...init,
      headers,
      signal: signal ?? AbortSignal.timeout(REQUEST_TIMEOUT_MS),
    });

    const text = await response.text().catch(() => '');
    let body: QdrantResponse<T> | null = null;
    if (text) {
      try {
        body = JSON.parse(text) as QdrantResponse<T>;
      } catch {
        body = null;
      }
    }

    if (!response.ok) {
      const detail = body?.status && typeof body.status === 'object' && body.status.error
        ? body.status.error
        : text.slice(0, 300);
      throw new Error(`Qdrant error ${response.status}: ${detail || response.statusText}`);
    }

    if (!body || body.result === undefined) {
      throw new Error('Qdrant returned an invalid response');
    }
    return body.result;
  }

  async getCollection(signal?: AbortSignal): Promise<QdrantCollectionInfo | null> {
    try {
      return await this.request<QdrantCollectionInfo>(
        `/collections/${encodeURIComponent(this.collection)}`,
        { method: 'GET' },
        signal,
      );
    } catch (error) {
      if (error instanceof Error && /Qdrant error 404/.test(error.message)) return null;
      throw error;
    }
  }

  async ensureCollection(dimensions: number, signal?: AbortSignal): Promise<void> {
    const existing = await this.getCollection(signal);
    if (existing) {
      const existingSize = existing.config?.params?.vectors?.size;
      if (typeof existingSize === 'number' && existingSize !== dimensions) {
        throw new Error(
          `Qdrant collection "${this.collection}" expects ${existingSize} dimensions, but the embedding model produced ${dimensions}. ` +
          'Rebuild the index after changing embedding models.',
        );
      }
      return;
    }

    try {
      await this.request(
        `/collections/${encodeURIComponent(this.collection)}`,
        {
          method: 'PUT',
          body: JSON.stringify({
            vectors: { size: dimensions, distance: 'Cosine' },
          }),
        },
        signal,
      );
    } catch (error) {
      // Another indexer may have created it between GET and PUT. Treat a
      // conflict as success, but validate dimensions on the next call.
      if (!(error instanceof Error && /Qdrant error 409/.test(error.message))) {
        throw error;
      }
    }
  }

  async upsert(points: QdrantPoint[], signal?: AbortSignal): Promise<number> {
    if (points.length === 0) return 0;
    const dimensions = points[0].values.length;
    await this.ensureCollection(dimensions, signal);
    await this.request(
      `/collections/${encodeURIComponent(this.collection)}/points?wait=true`,
      {
        method: 'PUT',
        body: JSON.stringify({
          points: points.map((point) => ({
            id: point.id,
            vector: point.values,
            payload: point.payload,
          })),
        }),
      },
      signal,
    );
    return points.length;
  }

  async query(
    vector: number[],
    options: { topK?: number; threshold?: number } = {},
    signal?: AbortSignal,
  ): Promise<QdrantMatch[]> {
    const { topK = 20, threshold = 0.35 } = options;
    const result = await this.request<QdrantSearchResult>(
      `/collections/${encodeURIComponent(this.collection)}/points/search`,
      {
        method: 'POST',
        body: JSON.stringify({
          vector,
          limit: Math.max(1, Math.min(Math.trunc(topK), 100)),
          score_threshold: threshold,
          with_payload: true,
        }),
      },
      signal,
    );
    return result.map((point) => ({
      id: String(point.id),
      score: Number(point.score),
      payload: point.payload ?? {},
    }));
  }

  async delete(ids: string[], signal?: AbortSignal): Promise<number> {
    const numericIds = ids
      .map((id) => Number.parseInt(id, 10))
      .filter((id) => Number.isSafeInteger(id) && id >= 0);
    if (numericIds.length === 0) return 0;
    await this.request(
      `/collections/${encodeURIComponent(this.collection)}/points/delete?wait=true`,
      {
        method: 'POST',
        body: JSON.stringify({ points: numericIds }),
      },
      signal,
    );
    return numericIds.length;
  }

  async cleanup(keepIds: string[], signal?: AbortSignal): Promise<number> {
    const existing = await this.getCollection(signal);
    if (!existing) return 0;

    const keep = new Set(
      keepIds
        .map((id) => Number.parseInt(id, 10))
        .filter((id) => Number.isSafeInteger(id) && id >= 0),
    );
    const stale: number[] = [];
    let offset: number | string | undefined;

    // Qdrant scroll is the exact equivalent of the Worker's sampling loop,
    // without the sampling limitation.
    for (let page = 0; page < 1000; page++) {
      const body: Record<string, unknown> = {
        limit: 1000,
        with_payload: false,
        with_vector: false,
      };
      if (offset !== undefined && offset !== null) body.offset = offset;
      const result: QdrantScrollResult = await this.request<QdrantScrollResult>(
        `/collections/${encodeURIComponent(this.collection)}/points/scroll`,
        { method: 'POST', body: JSON.stringify(body) },
        signal,
      );
      for (const point of result.points ?? []) {
        const numericId = typeof point.id === 'number' ? point.id : Number.parseInt(String(point.id), 10);
        if (Number.isSafeInteger(numericId) && !keep.has(numericId)) stale.push(numericId);
      }
      if (result.next_page_offset === undefined || result.next_page_offset === null) break;
      offset = result.next_page_offset;
    }

    if (stale.length === 0) return 0;
    for (let i = 0; i < stale.length; i += 1000) {
      await this.delete(stale.slice(i, i + 1000).map(String), signal);
    }
    return stale.length;
  }

  async getStatus(signal?: AbortSignal): Promise<{
    vectorCount: number;
    dimensions: number;
    indexName: string;
  }> {
    const info = await this.getCollection(signal);
    if (!info) {
      return { vectorCount: 0, dimensions: 0, indexName: this.collection };
    }
    return {
      vectorCount: info.points_count ?? 0,
      dimensions: info.config?.params?.vectors?.size ?? 0,
      indexName: this.collection,
    };
  }
}