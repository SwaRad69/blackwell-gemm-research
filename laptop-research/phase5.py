"""Tune, validate, lock, then retime FP32-accumulating projections on AC."""
import argparse
import hashlib
import json
import random
import statistics
import time
from contextlib import ExitStack
from pathlib import Path

import torch

from lt_search import Lt
from transformer_shapes import Environment, checked, event_ms, load_fused
from transformer_tile import Narrow
from fused_gemm import HERE

SHAPES=(8,16,24,32,48,64,96,128)


def sample(env):
    env.sample()
    if env.record["readings"][-1]["state"]["ac"]!=1:
        raise RuntimeError("This experiment requires AC")


def errors(output,reference):
    diff=output.view_as(reference).double()-reference
    values=torch.stack((diff.abs().amax(),diff.norm()/reference.norm())).tolist()
    return dict(max_abs=values[0],rel=values[1])


def capture(fn, count):
    # Raw driver and Lt calls were bound on this same non-default stream.
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
        for i in range(count):
            fn(i)
    return graph


def screen(candidates,out,reference,rng,env,record,layer):
    rng.shuffle(candidates)
    valid=[]
    for i,(info,run) in enumerate(candidates):
        if i%32==0:
            sample(env)
        record["candidates"].append(info)
        out.fill_(float("nan"))
        try:
            run(0)
        except RuntimeError as e:
            if "returned 15" in str(e) or "returned 7" in str(e):
                info["rejected"]=str(e)
                continue
            raise
        err=errors(out,reference)
        if not err["rel"]<=0.0006:
            info["rejected"]="accuracy"
            continue
        info["error"]=err
        run(1)
        if layer:
            graph=capture(run,8)
            graph.replay()
            info["screen_us"]=event_ms(lambda i:graph.replay(),12)*1000/8
        else:
            info["screen_us"]=event_ms(run,8)*1000
        valid.append((info,run))
    if not valid:
        raise RuntimeError("No valid cuBLASLt algorithm")
    # Re-rank the fastest per layout and per budget. Include both zero- and
    # nonzero-workspace candidates even when one layout dominates round one.
    selected={}
    for layout in ("NK","KN"):
        for mib in (0,1,8,64):
            group=[p for p in valid if p[0]["layout"]==layout and p[0]["workspace"]<=mib*1024**2]
            for pair in sorted(group,key=lambda p:p[0]["screen_us"])[:4]:
                selected[(layout,pair[0]["blob"])]=pair
    finalists=list(selected.values())
    graphs={id(run):capture(run,8) for _,run in finalists} if layer else {}
    for trial in range(4):
        sample(env)
        rng.shuffle(finalists)
        for info,run in finalists:
            for i in range(4):
                run(i)
            if layer:
                graph=graphs[id(run)]
                graph.replay()
                us=1000*event_ms(lambda i:graph.replay(),16)/8
            else:
                us=1000*event_ms(run,16)
            info.setdefault("rank_us",[]).append(us)
    return min(finalists,key=lambda p:statistics.median(p[0]["rank_us"]))


def problem(x,weight,bias,modules,lt,rng,env,record,layer=False):
    m,k=x.shape
    n=weight.shape[0]
    # Alternate two allocations in the shape sweep. One resident parameter
    # models repeated inference with a single loaded layer in the layer test.
    nk=[weight] if layer else [weight,weight.clone()]
    kn=[v.T.contiguous() for v in nk]
    out=torch.empty(m,n,device="cuda",dtype=x.dtype)
    reference=x.cpu().double() @ weight.cpu().double().T
    if bias is not None:
        reference+=bias.cpu().double()
    reference=reference.cuda()
    record.update(m=m,n=n,k=k,x_stride=x.stride(),weight_stride=weight.stride(),
                  heuristics={},candidates=[],final=[])
    with ExitStack() as stack:
        all_candidates=[]
        for transposed,weights in ((True,nk),(False,kn)):
            log={}
            record["heuristics"]["NK" if transposed else "KN"]=log
            all_candidates.extend(lt.candidates(stack,x,weights,out,transposed,bias,m==32,log))
        winner,lt_run=screen(all_candidates,out,reference,rng,env,record,layer)
        record["winner"]={k:winner[k] for k in ("layout","workspace","config","blob")}
        ops={"tuned":lt_run}
        outputs={"tuned":out}
        # A real nn.Linear call also allocates the output. Hold a view to the
        # latest result for validation without inserting a copy into timing.
        request_input=x.view(1,m,k) if layer else x
        def eager(i):
            outputs["framework"]=torch.nn.functional.linear(request_input,nk[i%len(nk)],bias)
        ops["framework"]=eager
        for height,mod in modules.items():
            padded=(m+height-1)//height*height
            xx=x if padded==m else torch.zeros(padded,k,device="cuda",dtype=x.dtype)
            yy=torch.empty(padded,n,device="cuda",dtype=x.dtype)
            calls=[mod.bind_bias(xx,b,yy,bias) if layer else mod.bind(xx,b,yy) for b in kn]
            def custom(i,xx=xx,calls=calls):
                if xx is not x:
                    xx[:m].copy_(x)
                calls[i%len(calls)]("fused_0")
            ops[str(height)]=custom
            outputs[str(height)]=yy[:m]
        if layer:
            def allocating(name,launch):
                def project(i):
                    y=torch.empty((1,m,n),device=x.device,dtype=x.dtype)
                    launch(y)
                    outputs[name]=y
                return project
            ops["layer_lt"]=allocating("layer_lt",lambda y:lt_run(0,target=y))
            ops["layer_native"]=allocating("layer_native",lambda y:calls[0]("fused_0",target=y))
        for name,fn in ops.items():
            fn(0)
        record["errors"]={name:errors(t,reference) for name,t in outputs.items()}
        if any(not e["rel"]<=0.0006 for e in record["errors"].values()):
            raise RuntimeError("Final accuracy check failed")
        graphs={}
        if layer:
            record["layer_contract"]={}
            for name in ("layer_lt","layer_native","framework"):
                y=outputs[name]
                assert y.shape==(1,m,n) and y.is_contiguous() and y.dtype==x.dtype
                record["layer_contract"][name]=dict(shape=list(y.shape),stride=y.stride(),dtype=str(y.dtype))
                graphs[name]=capture(ops[name],16)
                y=outputs[name]
                y.fill_(float("nan"))
                graphs[name].replay()
                assert errors(y,reference)["rel"]<=0.0006
        # Independent holdout timing; the tuning winner stays fixed.
        for trial in range(9):
            sample(env)
            names=list(ops)
            rng.shuffle(names)
            for name in names:
                fn=ops[name]
                for i in range(6):
                    fn(i)
                us=1000*event_ms(fn,32)
                row=dict(trial=trial,mode=name,event_us=us)
                if layer:
                    torch.cuda.synchronize()
                    requests=[]
                    for _ in range(5):
                        begin=time.perf_counter_ns()
                        fn(0)
                        torch.cuda.synchronize()
                        requests.append((time.perf_counter_ns()-begin)/1000)
                    row["request_samples_us"]=requests
                    row["request_us"]=statistics.median(requests)
                    if name in graphs:
                        graph=graphs[name]
                        graph.replay()
                        row["graph_us"]=1000*event_ms(lambda i:graph.replay(),16)/16
                record["final"].append(row)
    sample(env)


@torch.inference_mode()
def execute(dest,report,seed,layer):
    env=Environment(report)
    sample(env)
    torch.backends.cuda.matmul.allow_fp16_accumulation=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    rng=random.Random(seed)
    torch.empty(1,device="cuda")
    with ExitStack() as stack:
        lt=Lt(stack)
        report["lt_version"]=lt.version
        if layer:
            from minilm_projection import load_layer, bias_module
            x,w,bias,meta=load_layer()
            report["checkpoint"]=meta
            modules={32:bias_module(dest)}
        else:
            archive=HERE/"raw/tile-02"
            binary=(archive/"fused.cubin").read_bytes()
            modules={64:load_fused(),32:Narrow(binary)}
            report["tile32_sha256"]=hashlib.sha256(binary).hexdigest()
        for mod in modules.values():
            stack.callback(checked,mod.driver.cuModuleUnload,mod.handle)
        report["resources"]={str(h):mod.resources["fused_0"] for h,mod in modules.items()}
        order=[32] if layer else list(SHAPES)
        rng.shuffle(order)
        for m in order:
            if not layer:
                torch.manual_seed(5060+m)
                x=torch.randn(m,4096,device="cuda",dtype=torch.float16)
                w=torch.randn(4096,4096,device="cuda",dtype=x.dtype)
                bias=None
            row={}
            report["problems"].append(row)
            if layer:
                stream=torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    problem(x,w,bias,modules,lt,rng,env,row,True)
                stream.synchronize()
            else:
                problem(x,w,bias,modules,lt,rng,env,row)
            (dest/"receipt.json").write_text(json.dumps(report),encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("--seed",type=int,default=501)
    p.add_argument("--layer",action="store_true")
    args=p.parse_args()
    args.directory.mkdir()
    r=dict(seed=args.seed,layer=args.layer,problems=[],status="running")
    try:
        execute(args.directory,r,args.seed,args.layer)
        r["status"]="complete"
    except BaseException as e:
        r.update(status="aborted",error=repr(e))
        raise
    finally:
        (args.directory/"receipt.json").write_text(json.dumps(r,allow_nan=False),encoding="utf-8")
