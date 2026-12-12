import json

import httpx
import numpy as np

from codeqa.index.embedder import OllamaEmbedder, normalize


def test_normalize_rows_and_zero_vector() -> None:
    out = normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert np.allclose(out[0], [0.6, 0.8]) and np.allclose(out[1], [0.0, 0.0])
    assert out.dtype == np.float32


def test_ollama_embedder_batches_prefixes_and_normalizes() -> None:
    requests: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        return httpx.Response(200, json={"embeddings": [[2.0, 0.0] for _ in body["input"]]})

    emb = OllamaEmbedder("m", batch_size=2, document_prefix="doc: ", query_prefix="q: ")
    emb._client = httpx.Client(base_url="http://x", transport=httpx.MockTransport(handler))

    docs = emb.embed_documents(["a", "b", "c"])
    assert docs.shape == (3, 2) and np.allclose(docs[:, 0], 1.0)
    assert [r["input"] for r in requests] == [["doc: a", "doc: b"], ["doc: c"]]
    assert all(r["model"] == "m" for r in requests)

    q = emb.embed_query("where?")
    assert q.shape == (2,) and requests[-1]["input"] == ["q: where?"]
