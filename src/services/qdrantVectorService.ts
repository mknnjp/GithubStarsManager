/**
 * Qdrant-backed vector store.
 *
 * Implements the same surface as the Cloudflare Worker client so indexing and
 * search pipelines can use either backend unchanged. Requests go through the
 * optional backend server, which keeps the Qdrant API key off the public
 * internet and reuses the app's existing backend authentication.
 */

import type { VectorSearchConfig } from '../types';
import type {
  VectorQueryResult,
  VectorizeStatus,
  VectorizeVector,
  VectorStore,
} from './vectorSearchService';
import { backend } from './backendAdapter';

export type QdrantVectorConfig = NonNullable<VectorSearchConfig['qdrant']>;

const REQUEST_TIMEOUT_MS = 30000;

export class QdrantVectorSearchService implements VectorStore {
  private readonly config: QdrantVectorConfig;

  constructor(config: QdrantVectorConfig) {
    this.config = {
      url: config.url,
      apiKey: config.apiKey,
      collection: config.collection || 'github_stars',
    };
  }

  private async request<T>(
    path: string,
    body: Record<string, unknown>,
    signal?: AbortSignal,
  ): Promise<T> {
    const baseUrl = backend.backendUrl;
    if (!baseUrl) {
      throw new Error('Qdrant requires a connected backend server');
    }

    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
    const onOuterAbort = () => controller.abort();
    if (signal?.aborted) controller.abort();
    else signal?.addEventListener('abort', onOuterAbort, { once: true });

    let response: Response;
    try {
      response = await fetch(`${baseUrl}/vectors/${path}`, {
        method: 'POST',
        headers: backend.backendAuthHeaders,
        body: JSON.stringify({
          qdrant: this.config,
          ...body,
        }),
        signal: controller.signal,
      });
    } finally {
      clearTimeout(timeoutId);
      signal?.removeEventListener('abort', onOuterAbort);
    }

    const data = await response.json().catch(() => null) as (T & { success?: boolean; error?: string }) | null;
    if (!response.ok || !data || data.success === false) {
      throw new Error(data?.error || `Vector backend error ${response.status}`);
    }
    return data;
  }

  async upsert(vectors: VectorizeVector[], signal?: AbortSignal): Promise<{ upserted: number }> {
    const result = await this.request<{ upserted: number }>(
      'upsert',
      { vectors },
      signal,
    );
    return { upserted: result.upserted };
  }

  async query(
    vector: number[],
    options: { topK?: number; threshold?: number } = {},
    signal?: AbortSignal,
  ): Promise<VectorQueryResult[]> {
    const { topK = 20, threshold = 0.35 } = options;
    const result = await this.request<{ matches: VectorQueryResult[] }>(
      'query',
      { vector, topK, threshold },
      signal,
    );
    return result.matches;
  }

  async delete(ids: string[], signal?: AbortSignal): Promise<{ deleted: number }> {
    const result = await this.request<{ deleted: number }>(
      'delete',
      { ids },
      signal,
    );
    return { deleted: result.deleted };
  }

  async cleanup(keepIds: string[], signal?: AbortSignal): Promise<{ deleted: number }> {
    const result = await this.request<{ deleted: number }>(
      'cleanup',
      { keepIds },
      signal,
    );
    return { deleted: result.deleted };
  }

  async getStatus(signal?: AbortSignal): Promise<VectorizeStatus> {
    const result = await this.request<VectorizeStatus>('status', {}, signal);
    return {
      vectorCount: result.vectorCount,
      dimensions: result.dimensions,
      indexName: result.indexName,
    };
  }

  async testConnection(): Promise<{
    success: boolean;
    vectorCount: number;
    dimensions: number;
    error?: string;
  }> {
    try {
      const status = await this.getStatus();
      return {
        success: true,
        vectorCount: status.vectorCount,
        dimensions: status.dimensions,
      };
    } catch (error) {
      return {
        success: false,
        vectorCount: 0,
        dimensions: 0,
        error: error instanceof Error ? error.message : String(error),
      };
    }
  }
}