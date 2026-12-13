import type { VectorSearchConfig } from '../types';
import { VectorSearchService, type VectorStore } from './vectorSearchService';
import { QdrantVectorSearchService } from './qdrantVectorService';

export const DEFAULT_QDRANT_CONFIG: NonNullable<VectorSearchConfig['qdrant']> = {
  url: 'http://localhost:6333',
  apiKey: '',
  collection: 'github_stars',
};

/**
 * Build the configured vector backend. The rest of the app only sees the
 * common VectorStore contract, so switching providers requires no pipeline
 * changes.
 */
export function createVectorStore(
  config: Pick<VectorSearchConfig, 'storageMode' | 'workerUrl' | 'authToken' | 'qdrant'>,
): VectorStore {
  if (config.storageMode === 'qdrant') {
    return new QdrantVectorSearchService({ ...DEFAULT_QDRANT_CONFIG, ...config.qdrant });
  }
  return new VectorSearchService({ workerUrl: config.workerUrl, authToken: config.authToken });
}

/** Whether the selected backend has enough configuration to be used. */
export function isVectorStoreConfigured(
  config: Pick<VectorSearchConfig, 'storageMode' | 'workerUrl' | 'authToken' | 'qdrant'> | null | undefined,
): boolean {
  if (!config) return false;
  if (config.storageMode === 'qdrant') {
    return Boolean(config.qdrant?.url?.trim());
  }
  return Boolean(config.workerUrl?.trim() && config.authToken?.trim());
}