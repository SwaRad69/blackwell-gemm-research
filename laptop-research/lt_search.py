"""cuBLASLt 12.x FP16 I/O, FP32 compute. Column-major descriptors for C.T=W.T@X.T."""
import ctypes as C
from contextlib import ExitStack
from pathlib import Path

import torch

from fused_gemm import PTR, checked

Algo = C.c_uint64 * 8


class Result(C.Structure):
    _fields_ = [("algo",Algo),("workspace",C.c_size_t),("state",C.c_int),
                ("waves",C.c_float),("reserved",C.c_int*4)]


def attribute(fn,obj,key,value):
    checked(fn,obj,key,C.byref(value),C.c_size_t(C.sizeof(value)))


class Lt:
    def __init__(self,stack):
        self.dll=C.WinDLL(str(Path(torch.__file__).parent/"lib"/"cublasLt64_12.dll"))
        self.handle=self.create(stack,"",())
        self.dll.cublasLtGetVersion.restype=C.c_size_t
        self.version=self.dll.cublasLtGetVersion()
        self.scratch=torch.empty(64*1024**2,device="cuda",dtype=torch.uint8)

    def create(self,stack,what,args):
        obj=PTR()
        checked(getattr(self.dll,"cublasLt"+what+"Create"),C.byref(obj),*args)
        stack.callback(checked,getattr(self.dll,"cublasLt"+what+"Destroy"),obj)
        return obj

    def candidates(self,stack,x,weights,out,transposed,bias,deep,log):
        dll=self.dll
        m,k=x.shape
        n=out.shape[1]
        desc=self.create(stack,"MatmulDesc",(68,0))  # COMPUTE_32F, scale R_32F
        attribute(dll.cublasLtMatmulDescSetAttribute,desc,3,C.c_int(int(transposed)))
        if bias is not None:
            attribute(dll.cublasLtMatmulDescSetAttribute,desc,7,C.c_int(4))
            attribute(dll.cublasLtMatmulDescSetAttribute,desc,8,PTR(bias.data_ptr()))

        def matrix(rows,cols):
            return self.create(stack,"MatrixLayout",(2,C.c_uint64(rows),C.c_uint64(cols),C.c_int64(rows)))
        w=matrix(k,n) if transposed else matrix(n,k)
        a=matrix(k,m)
        c=matrix(n,m)
        descriptors=(self.handle,desc,w,a,c,c)
        pref=self.create(stack,"MatmulPreference",())
        attribute(dll.cublasLtMatmulPreferenceSetAttribute,pref,3,C.c_uint(2))
        found={}
        for mib in (0,1,8,64):
            budget=mib*1024**2
            attribute(dll.cublasLtMatmulPreferenceSetAttribute,pref,1,C.c_uint64(budget))
            count=C.c_int()
            limit=64 if deep else 24
            results=(Result*limit)()
            checked(dll.cublasLtMatmulAlgoGetHeuristic,*descriptors,pref,limit,results,C.byref(count))
            log[str(mib)]=count.value
            for res in results[:count.value]:
                if res.state==0 and res.workspace<=budget:
                    found[bytes(res.algo)]=res.workspace
        if deep:
            # Keep tile, stages and swizzle; probe additional split-K options
            # with workspace reduction in FP32. AlgoCheck filters unsupported cases.
            attempts=0
            for blob in list(found)[:24]:
                for split in (2,4,8):
                    algo=Algo.from_buffer_copy(blob)
                    for attr,val in ((2,split),(3,2)):
                        attribute(dll.cublasLtMatmulAlgoConfigSetAttribute,C.byref(algo),attr,C.c_uint(val))
                    res=Result()
                    attempts+=1
                    rc=dll.cublasLtMatmulAlgoCheck(*descriptors,C.byref(algo),C.byref(res))
                    if not rc and not res.state and res.workspace<=self.scratch.numel():
                        found[bytes(algo)]=res.workspace
            log["split_checks"]=attempts
        alpha,beta=C.c_float(1),C.c_float(0)
        for blob,size in found.items():
            algo=Algo.from_buffer_copy(blob)
            config={}
            for attr,name in ((0,"id"),(1,"tile"),(2,"split"),(3,"reduction"),(6,"stages")):
                val=C.c_int()
                written=C.c_size_t()
                checked(dll.cublasLtMatmulAlgoConfigGetAttribute,C.byref(algo),attr,C.byref(val),
                        C.c_size_t(4),C.byref(written))
                config[name]=val.value
            if config["split"]>1 and config["reduction"]!=2:
                continue
            calls=[(self.handle,desc,C.byref(alpha),PTR(b.data_ptr()),w,PTR(x.data_ptr()),a,
                    C.byref(beta),PTR(out.data_ptr()),c,PTR(out.data_ptr()),c,C.byref(algo),
                    PTR(self.scratch.data_ptr()) if size else None,C.c_size_t(size),
                    PTR(torch.cuda.current_stream().cuda_stream)) for b in weights]
            def run(i,calls=calls,target=None):
                args=calls[i%len(calls)]
                if target is not None:
                    pointer=PTR(target.data_ptr())
                    args=args[:8]+(pointer,args[9],pointer)+args[11:]
                checked(dll.cublasLtMatmul,*args)
            yield dict(layout="NK" if transposed else "KN",workspace=size,config=config,
                       blob=blob.hex()),run
