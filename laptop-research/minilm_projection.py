"""Rebuild MiniLM's first query projection from a local, pinned checkpoint."""
import ctypes as C
import hashlib
import json
import math
import struct
from pathlib import Path

import torch
import torch.nn.functional as F

from fused_gemm import PTR, checked, compile_fused
from transformer_tile import Narrow, narrow_source


REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
SENTENCE = ("the student read a book about how changes in the shape of a matrix can change "
            "the speed of a computer program without changing the answer to the question .")


def load_layer():
    model = "sentence-transformers/all-MiniLM-L6-v2"
    root = Path.home()/".cache/huggingface/hub"/("models--"+model.replace("/", "--"))/"snapshots"/REVISION
    file = root/"model.safetensors"
    config = json.loads((root/"config.json").read_text())
    vocab = (root/"vocab.txt").read_text(encoding="utf-8").splitlines()
    tokens = ["[CLS]", *SENTENCE.split(), "[SEP]"]
    ids = [vocab.index(token) for token in tokens]
    assert len(ids) == 32 and config["hidden_size"] == 384
    with file.open("rb") as data:
        digest = hashlib.file_digest(data, "sha256").hexdigest()
        data.seek(0)
        header_size, = struct.unpack("<Q", data.read(8))
        assert header_size <= file.stat().st_size - 8
        header = json.loads(data.read(header_size))
        base = data.tell()

        def parameter(key):
            item = header[key]
            start, end = item["data_offsets"]
            if (item["dtype"] != "F32" or not 0 <= start <= end <= file.stat().st_size-base
                    or end-start != 4*math.prod(item["shape"])):
                raise ValueError(f"Unexpected checkpoint entry {key}")
            data.seek(base+start)
            t = torch.frombuffer(bytearray(data.read(end-start)), dtype=torch.float32)
            return t.reshape(item["shape"]).to(device="cuda", dtype=torch.float16)

        ids_gpu = torch.tensor([ids], device="cuda")
        position = torch.arange(len(ids), device="cuda")
        x = parameter("embeddings.word_embeddings.weight")[ids_gpu]
        x = x + parameter("embeddings.token_type_embeddings.weight")[torch.zeros_like(ids_gpu)]
        x = x + parameter("embeddings.position_embeddings.weight")[position]
        x = F.layer_norm(x, (384,), parameter("embeddings.LayerNorm.weight"),
                         parameter("embeddings.LayerNorm.bias"), config["layer_norm_eps"])
        prefix = "encoder.layer.0.attention.self.query"
        w, b = parameter(prefix+".weight"), parameter(prefix+".bias")
    meta = dict(model=model, revision=REVISION, checkpoint_sha256=digest, layer=prefix,
                tokens=tokens, token_ids=ids, x_shape=list(x.shape), x_stride=list(x.stride()),
                w_shape=list(w.shape), w_stride=list(w.stride()), bias_stride=list(b.stride()),
                input_sha256=hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest())
    return x.view(-1, 384), w, b, meta


class BiasNarrow(Narrow):
    def bind_bias(self, x, w, y, bias):
        m, k = x.shape
        n = w.shape[1]
        assert w.shape == (k,n) and y.shape == (m,n) and bias.shape == (n,)
        assert m%32 == n%64 == k%32 == 0
        assert all(t.is_cuda and t.is_contiguous() and t.dtype == torch.float16
                   for t in (x,w,y,bias))
        args = [PTR(t.data_ptr()) for t in (x,w,y)]+[C.c_int(n),C.c_int(k),PTR(bias.data_ptr())]
        params = (PTR*len(args))(*(C.addressof(arg) for arg in args))
        stream = PTR(torch.cuda.current_stream().cuda_stream)
        default_ptr = y.data_ptr()

        def launch(name, target=None):
            _ = x,w,y,bias
            assert name == "fused_0"
            args[2].value = default_ptr if target is None else target.data_ptr()
            checked(self.driver.cuLaunchKernel,self.funcs[name],n//64,m//32,1,
                    self.threads,1,1,0,stream,params,None)
        return launch


def bias_module(dest):
    # Preserve the Phase 4 schedule. Only the native entry is benchmarked.
    source = narrow_source().decode()
    changes = [
        ("int k,Stage *st)", "int k,Stage *st,const hbits *bias)"),
        ("int k) { " + chr(92), "int k,const hbits *bias) { " + chr(92)),
        ("gemm<I>(a,b,c,n,k,stages)", "gemm<I>(a,b,c,n,k,stages,bias)"),
        ("dst[0]=narrow(s[0]); dst[1]=narrow(s[1]);",
         "int col=blockIdx.x*64+wc+8*j+2*(lane%4);\n"
         "            float b0=widen(bias[col]), b1=widen(bias[col+1]);\n"
         "            dst[0]=narrow(s[0]+b0); dst[1]=narrow(s[1]+b1);"),
        ("dst[8*n]=narrow(s[2]); dst[8*n+1]=narrow(s[3]);",
         "dst[8*n]=narrow(s[2]+b0); dst[8*n+1]=narrow(s[3]+b1);")]
    for old,new in changes:
        assert source.count(old) == 1
        source = source.replace(old,new)
    (dest/"tile_bias.cu").write_bytes(source.encode())
    return BiasNarrow(compile_fused(dest,source.encode()))
