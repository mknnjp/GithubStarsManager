import { Router } from 'express';
import { logger } from '../services/logger.js';
import { QdrantClient, type QdrantConfig, type QdrantPoint } from '../services/qdrantClient.js';

const router = Router();
const MAX_VECTORS_PER_REQUEST = 500;
const MAX_TOP_K = 100;

function readQdrantConfig(body: Record<string, unknown>): QdrantConfig {
  const raw = (body.qdrant ?? body) as Record<string, unknown>;
  return {
    url: typeof raw.url === 'string' ? raw.url : '',
    apiKey: typeof raw.apiKey === 'string' ? raw.apiKey : '',
    collection: typeof raw.collection === 'string' ? raw.collection : undefined,
  };
}

function respondError(res: import('express').Response, error: unknown, code: string): void {
  const message = error instanceof Error ? error.message : String(error);
  logger.warn(code, message);
  res.status(502).json({ success: false, error: message, code });
}

/** POST /api/vectors/upsert — write vectors into the local Qdrant collection. */
router.post('/api/vectors/upsert', async (req, res) => {
  try {
    const body = req.body as Record<string, unknown>;
    const vectors = body.vectors;
    if (!Array.isArray(vectors) || vectors.length === 0) {
      res.status(400).json({ success: false, error: 'vectors array required' });
      return;
    }
    if (vectors.length > MAX_VECTORS_PER_REQUEST) {
      res.status(400).json({ success: false, error: `at most ${MAX_VECTORS_PER_REQUEST} vectors per request` });
      return;
    }

    const points: QdrantPoint[] = [];
    for (const entry of vectors) {
      if (!entry || typeof entry !== 'object') {
        res.status(400).json({ success: false, error: 'invalid vector entry' });
        return;
      }
      const candidate = entry as Record<string, unknown>;
      const id = Number.parseInt(String(candidate.id), 10);
      const values = candidate.values;
      if (!Number.isSafeInteger(id) || id < 0 || !Array.isArray(values) || values.length === 0) {
        res.status(400).json({ success: false, error: 'vector entry requires a numeric id and non-empty values' });
        return;
      }
      if (!values.every((value) => typeof value === 'number' && Number.isFinite(value))) {
        res.status(400).json({ success: false, error: 'vector values must be finite numbers' });
        return;
      }
      const metadata = (candidate.metadata ?? {}) as Record<string, unknown>;
      points.push({ id, values: values as number[], payload: metadata });
    }

    const client = new QdrantClient(readQdrantConfig(body));
    const upserted = await client.upsert(points);
    res.json({ success: true, upserted });
  } catch (error) {
    respondError(res, error, 'QDRANT_UPSERT_FAILED');
  }
});

/** POST /api/vectors/query — similarity search against the local collection. */
router.post('/api/vectors/query', async (req, res) => {
  try {
    const body = req.body as Record<string, unknown>;
    const vector = body.vector;
    if (!Array.isArray(vector) || vector.length === 0 || !vector.every((value) => typeof value === 'number' && Number.isFinite(value))) {
      res.status(400).json({ success: false, error: 'vector array required' });
      return;
    }
    const topKRaw = typeof body.topK === 'number' ? body.topK : 20;
    const thresholdRaw = typeof body.threshold === 'number' ? body.threshold : 0.35;
    const topK = Math.max(1, Math.min(Math.trunc(topKRaw), MAX_TOP_K));
    const threshold = Number.isFinite(thresholdRaw) ? thresholdRaw : 0.35;

    const client = new QdrantClient(readQdrantConfig(body));
    const matches = await client.query(vector as number[], { topK, threshold });
    res.json({
      success: true,
      matches: matches.map((match) => ({ id: match.id, score: match.score, metadata: match.payload })),
    });
  } catch (error) {
    respondError(res, error, 'QDRANT_QUERY_FAILED');
  }
});

/** POST /api/vectors/delete — delete vectors by repo id. */
router.post('/api/vectors/delete', async (req, res) => {
  try {
    const body = req.body as Record<string, unknown>;
    if (!Array.isArray(body.ids) || !body.ids.every((id) => typeof id === 'string' || typeof id === 'number')) {
      res.status(400).json({ success: false, error: 'ids array required' });
      return;
    }
    const client = new QdrantClient(readQdrantConfig(body));
    const deleted = await client.delete((body.ids as Array<string | number>).map(String));
    res.json({ success: true, deleted });
  } catch (error) {
    respondError(res, error, 'QDRANT_DELETE_FAILED');
  }
});

/** POST /api/vectors/cleanup — delete vectors whose repo is no longer starred. */
router.post('/api/vectors/cleanup', async (req, res) => {
  try {
    const body = req.body as Record<string, unknown>;
    if (!Array.isArray(body.keepIds) || !body.keepIds.every((id) => typeof id === 'string' || typeof id === 'number')) {
      res.status(400).json({ success: false, error: 'keepIds array required' });
      return;
    }
    const client = new QdrantClient(readQdrantConfig(body));
    const deleted = await client.cleanup((body.keepIds as Array<string | number>).map(String));
    res.json({ success: true, deleted });
  } catch (error) {
    respondError(res, error, 'QDRANT_CLEANUP_FAILED');
  }
});

/** POST /api/vectors/status — return collection size and vector dimensions. */
router.post('/api/vectors/status', async (req, res) => {
  try {
    const body = req.body as Record<string, unknown>;
    const client = new QdrantClient(readQdrantConfig(body));
    const status = await client.getStatus();
    res.json({ success: true, ...status });
  } catch (error) {
    respondError(res, error, 'QDRANT_STATUS_FAILED');
  }
});

export default router;