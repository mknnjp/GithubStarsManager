import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { QdrantClient } from '../../src/services/qdrantClient.js';

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });

const point = { id: '1', values: [0.1, 0.2, 0.3], metadata: { full_name: 'acme/alpha' } };

describe('QdrantClient', () => {
  const fetchMock = vi.fn();

  beforeEach(() => {
    fetchMock.mockReset();
    vi.stubGlobal('fetch', fetchMock);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('creates the collection with the embedding dimension before upserting', async () => {
    fetchMock
      .mockResolvedValueOnce(json({ status: { error: 'not found' } }, 404))
      .mockResolvedValueOnce(json({ result: true }))
      .mockResolvedValueOnce(json({ result: { operation_id: 1 } }));

    const client = new QdrantClient({ url: 'http://127.0.0.1:6333/', collection: 'stars' });
    const upserted = await client.upsert([
      { id: 1, values: point.values, payload: point.metadata },
    ]);

    expect(upserted).toBe(1);
    expect(fetchMock).toHaveBeenNthCalledWith(
      2,
      'http://127.0.0.1:6333/collections/stars',
      expect.objectContaining({
        method: 'PUT',
        body: JSON.stringify({ vectors: { size: 3, distance: 'Cosine' } }),
      }),
    );
    expect(fetchMock).toHaveBeenNthCalledWith(
      3,
      'http://127.0.0.1:6333/collections/stars/points?wait=true',
      expect.objectContaining({ method: 'PUT' }),
    );
  });

  it('rejects vectors whose dimension differs from an existing collection', async () => {
    fetchMock.mockResolvedValueOnce(
      json({ result: { config: { params: { vectors: { size: 1024 } } } } }),
    );
    const client = new QdrantClient({ url: 'http://localhost:6333', collection: 'stars' });

    await expect(
      client.upsert([{ id: 1, values: [0.1, 0.2], payload: {} }]),
    ).rejects.toThrow(/expects 1024 dimensions/);
  });

  it('maps search results into the app vector query shape', async () => {
    fetchMock.mockResolvedValueOnce(
      json({
        result: [
          { id: 42, score: 0.87, payload: { full_name: 'acme/answer' } },
        ],
      }),
    );
    const client = new QdrantClient({ url: 'http://localhost:6333' });
    const matches = await client.query([0.1, 0.2], { topK: 5, threshold: 0.4 });

    expect(matches).toEqual([
      { id: '42', score: 0.87, payload: { full_name: 'acme/answer' } },
    ]);
    const init = fetchMock.mock.calls[0][1] as RequestInit;
    expect(JSON.parse(String(init.body))).toMatchObject({
      vector: [0.1, 0.2],
      limit: 5,
      score_threshold: 0.4,
      with_payload: true,
    });
  });

  it('cleans up only ids that are not in the keep set', async () => {
    fetchMock
      .mockResolvedValueOnce(json({ result: { points_count: 3 } }))
      .mockResolvedValueOnce(
        json({
          result: {
            points: [{ id: 1 }, { id: 2 }, { id: 3 }],
            next_page_offset: null,
          },
        }),
      )
      .mockResolvedValueOnce(json({ result: { operation_id: 2 } }));

    const client = new QdrantClient({ url: 'http://localhost:6333' });
    const deleted = await client.cleanup(['1', '3']);

    expect(deleted).toBe(1);
    const deleteCall = fetchMock.mock.calls[2];
    expect(String(deleteCall[0])).toContain('/points/delete');
    expect(JSON.parse(String((deleteCall[1] as RequestInit).body))).toEqual({ points: [2] });
  });
});