"""
FAISS ANN Index for serving-time item retrieval.
"""

import numpy as np

try:
    import faiss
    HAS_FAISS = True
except ImportError:
    HAS_FAISS = False


class ANNIndex:
    def __init__(self, d_model: int):
        if not HAS_FAISS:
            raise ImportError("faiss is required. Install with: pip install faiss-cpu")
        self.d_model = d_model
        self.index = None
        self.item_ids = None

    def build(self, item_embeddings: np.ndarray, item_ids: np.ndarray,
              nlist: int = 64, nprobe: int = 8):
        N = item_embeddings.shape[0]
        if N < nlist * 10:
            self.index = faiss.IndexFlatIP(self.d_model)
        else:
            quantizer = faiss.IndexFlatIP(self.d_model)
            actual_nlist = min(nlist, N // 10)
            self.index = faiss.IndexIVFFlat(
                quantizer, self.d_model, actual_nlist, faiss.METRIC_INNER_PRODUCT
            )
            self.index.nprobe = nprobe

        embeddings = item_embeddings.astype(np.float32).copy()
        faiss.normalize_L2(embeddings)

        if hasattr(self.index, 'train') and not self.index.is_trained:
            self.index.train(embeddings)

        self.index.add(embeddings)
        self.item_ids = item_ids
        print(f"  Index built: {self.index.ntotal} vectors, d={self.d_model}")

    def search(self, query: np.ndarray, top_k: int = 50):
        if query.ndim == 1:
            query = query.reshape(1, -1)
        query = query.astype(np.float32).copy()
        faiss.normalize_L2(query)
        scores, indices = self.index.search(query, top_k)
        retrieved_ids = self.item_ids[indices]
        return scores, retrieved_ids

    def save(self, path: str):
        faiss.write_index(self.index, str(path))
        np.save(str(path) + '.item_ids.npy', self.item_ids)
        print(f"  Index saved to {path}")

    def load(self, path: str):
        self.index = faiss.read_index(str(path))
        self.item_ids = np.load(str(path) + '.item_ids.npy')
        print(f"  Index loaded: {self.index.ntotal} vectors")
