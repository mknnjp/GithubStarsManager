import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { QdrantVectorSearchService } from './qdrantVectorService';

vi.mock('./backendAdapter', () => ({
  backend: {
    backendUrl: 'http://127.0.0.1:3000/api',
    backendAuthHeaders: {
      'Content-Type': 'application/json',
      Authorization: 'Bearer backend-secret',
      'X-GSM-Profile': 'default',
    },
  },
}));

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });

describe('QdrantVectorSearchService', () => {
  const fetchMock = vi.fn();

  beforeEach(() => {
    fetchMock.mockReset();
    vi.stubGlobal('fetch', fetchMock);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('sends vectors to the backend with the Qdrant config and auth headers', async () => {
    fetchMock.mockResolvedValueOnce(json({ success: true, upserted: 1 }));
    const service = new QdrantVectorSearchService({
      url: 'http://qdrant:6333',
      apiKey: 'qdrant-key',
      collection: 'stars',
    });

    const result = await service.upsert([
      {
        id: '1',
        values: [0.1],
        metadata: {
          full_name: 'acme/one',
          description: '',
          language: 'TypeScript',
          stars: 1,
          tags: [],
        },
      },
    ]);

    expect(result).toEqual({ upserted: 1 });
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(url).toBe('http://127.0.0.1:3000/api/vectors/upsert');
    expect(init.headers).toMatchObject({ Authorization: 'Bearer backend-secret' });
    expect(JSON.parse(String(init.body))).toMatchObject({
      qdrant: { url: 'http://qdrant:6333', apiKey: 'qdrant-key', collection: 'stars' },
      vectors: [{ id: '1' }],
    });
  });

  it('queries through the backend and returns matches', async () => {
    fetchMock.mockResolvedValueOnce(
      json({
        success: true,
        matches: [{ id: '2', score: 0.8, metadata: { full_name: 'acme/two' } }],
      }),
    );
    const service = new QdrantVectorSearchService({ url: 'http://qdrant:6333', apiKey: '', collection: '' });

    await expect(service.query([0.1], { topK: 5, threshold: 0.2 })).resolves.toEqual([
      { id: '2', score: 0.8, metadata: { full_name: 'acme/two' } },
    ]);
    const body = JSON.parse(String((fetchMock.mock.calls[0][1] as RequestInit).body));
    expect(body).toMatchObject({
      qdrant: { collection: 'github_stars' },
      vector: [0.1],
      topK: 5,
      threshold: 0.2,
    });
  });

  it('surfaces backend error responses', async () => {
    fetchMock.mockResolvedValueOnce(json({ success: false, error: 'collection missing' }, 502));
    const service = new QdrantVectorSearchService({ url: 'http://qdrant:6333', apiKey: '', collection: '' });

    await expect(service.query([0.1])).rejects.toThrow('collection missing');
  });
});