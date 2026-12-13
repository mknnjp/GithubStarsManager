import express from 'express';
import request from 'supertest';
import { beforeEach, describe, expect, it, vi } from 'vitest';

const mocks = vi.hoisted(() => ({
  upsert: vi.fn(),
  query: vi.fn(),
  delete: vi.fn(),
  cleanup: vi.fn(),
  getStatus: vi.fn(),
}));

vi.mock('../../src/services/qdrantClient.js', () => ({
  QdrantClient: class {
    upsert = mocks.upsert;
    query = mocks.query;
    delete = mocks.delete;
    cleanup = mocks.cleanup;
    getStatus = mocks.getStatus;
  },
}));

vi.mock('../../src/services/logger.js', () => ({
  logger: { warn: vi.fn(), errorFromError: vi.fn() },
}));

const { default: vectorsRouter } = await import('../../src/routes/vectors.js');

const app = express();
app.use(express.json());
app.use(vectorsRouter);

const qdrant = {
  url: 'http://127.0.0.1:6333',
  apiKey: '',
  collection: 'github_stars',
};

describe('vector routes (Qdrant)', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it('upserts vectors through the Qdrant client', async () => {
    mocks.upsert.mockResolvedValue(2);
    const res = await request(app)
      .post('/api/vectors/upsert')
      .send({
        qdrant,
        vectors: [
          { id: '1', values: [0.1], metadata: { full_name: 'acme/one' } },
          { id: '2', values: [0.2], metadata: { full_name: 'acme/two' } },
        ],
      });

    expect(res.status).toBe(200);
    expect(res.body).toEqual({ success: true, upserted: 2 });
    expect(mocks.upsert).toHaveBeenCalledWith([
      { id: 1, values: [0.1], payload: { full_name: 'acme/one' } },
      { id: 2, values: [0.2], payload: { full_name: 'acme/two' } },
    ]);
  });

  it('rejects malformed vector entries', async () => {
    const res = await request(app)
      .post('/api/vectors/upsert')
      .send({ qdrant, vectors: [{ id: 'not-a-number', values: [] }] });

    expect(res.status).toBe(400);
    expect(res.body.success).toBe(false);
    expect(mocks.upsert).not.toHaveBeenCalled();
  });

  it('maps query results to the Worker-compatible response shape', async () => {
    mocks.query.mockResolvedValue([
      { id: '7', score: 0.91, payload: { full_name: 'acme/seven' } },
    ]);
    const res = await request(app)
      .post('/api/vectors/query')
      .send({ qdrant, vector: [0.1, 0.2], topK: 10, threshold: 0.3 });

    expect(res.status).toBe(200);
    expect(res.body).toEqual({
      success: true,
      matches: [{ id: '7', score: 0.91, metadata: { full_name: 'acme/seven' } }],
    });
    expect(mocks.query).toHaveBeenCalledWith([0.1, 0.2], { topK: 10, threshold: 0.3 });
  });

  it('cleans up vectors and reports collection status', async () => {
    mocks.cleanup.mockResolvedValue(3);
    mocks.getStatus.mockResolvedValue({ vectorCount: 5, dimensions: 1024, indexName: 'github_stars' });

    const cleanup = await request(app)
      .post('/api/vectors/cleanup')
      .send({ qdrant, keepIds: ['1'] });
    expect(cleanup.body).toEqual({ success: true, deleted: 3 });
    expect(mocks.cleanup).toHaveBeenCalledWith(['1']);

    const status = await request(app)
      .post('/api/vectors/status')
      .send({ qdrant });
    expect(status.body).toEqual({
      success: true,
      vectorCount: 5,
      dimensions: 1024,
      indexName: 'github_stars',
    });
  });
});