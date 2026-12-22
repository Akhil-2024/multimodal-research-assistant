"""FAISS exact inner-product index, with a distinct NumPy fallback for offline tests.

The NumPy backend does not read/write FAISS files, avoiding accidental data loss.
"""
from pathlib import Path
import numpy as np
try:
    import faiss
except ImportError:
    faiss=None

class NumpyFlatIP:
    def __init__(self, dimension):
        self.d=dimension
        self.matrix=np.empty((0,dimension),dtype=np.float32)
    @property
    def ntotal(self): return len(self.matrix)
    def add(self, vectors):
        if vectors.ndim!=2 or vectors.shape[1]!=self.d: raise ValueError("Dimension mismatch")
        self.matrix=np.concatenate([self.matrix,np.asarray(vectors,dtype=np.float32)])
    def search(self,queries,k):
        scores=queries@self.matrix.T
        order=np.argsort(-scores,axis=1,kind="stable")[:,:k]
        return np.take_along_axis(scores,order,axis=1),order
    def reconstruct(self,i): return self.matrix[i].copy()

def backend_name(): return "faiss" if faiss is not None else "numpy"

def normalize(vectors):
    if not np.isfinite(vectors).all(): raise ValueError("Non-finite embeddings")
    norm=np.linalg.norm(vectors,axis=1,keepdims=True)
    if np.any(norm==0): raise ValueError("Zero embedding vector")
    vectors/=norm

def make_index(d): return faiss.IndexFlatIP(d) if faiss is not None else NumpyFlatIP(d)

def index_path(path):
    path=Path(path)
    return path if faiss is not None else path.with_suffix(".npy")

def load(path):
    path=Path(path); actual=index_path(path)
    alternate=path.with_suffix(".npy") if faiss is not None else path
    if alternate.exists():
        raise RuntimeError("Runtime index belongs to another backend. Choose a separate DATA_DIR or reindex.")
    if not actual.exists(): return None
    if faiss is not None: return faiss.read_index(str(actual))
    values=np.load(actual,allow_pickle=False)
    if values.ndim!=2: raise ValueError("Invalid NumPy index")
    index=NumpyFlatIP(values.shape[1]);index.add(values);return index

def save(index,path):
    actual=index_path(path);temp=actual.with_name(actual.name+".tmp")
    if faiss is not None: faiss.write_index(index,str(temp))
    else:
        with temp.open("wb") as stream: np.save(stream,index.matrix,allow_pickle=False)
    temp.replace(actual)
