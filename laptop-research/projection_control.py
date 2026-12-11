"""Retest one MiniLM query on the default stream with the saved Lt choice."""
import argparse
import json
import random
import time
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.nn.functional as F

from fused_gemm import checked
from lt_search import Lt
from minilm_projection import BiasNarrow, load_layer
from phase5 import capture, errors, sample
from transformer_shapes import Environment


@torch.inference_mode()
def experiment(previous, report, seed):
    saved=json.loads((previous/"receipt.json").read_text())
    assert saved["status"]=="complete" and saved["layer"]
    winner=saved["problems"][0]["winner"]
    env=Environment(report)
    sample(env)
    torch.backends.cuda.matmul.allow_fp16_accumulation=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    x,w,b,meta=load_layer()
    assert saved["checkpoint"]==meta
    report.update(checkpoint=meta,winner=winner,source_run=previous.name)
    x3=x.unsqueeze(0)
    b_kn=w.T.contiguous()
    gemm=x.cpu().double() @ w.cpu().double().T
    ref=(gemm+b.cpu().double()).cuda()
    double_round=(gemm.half().double()+b.cpu().double()).half().cuda()
    saved_y=torch.empty_like(x3)
    rng=random.Random(seed)
    with ExitStack() as stack:
        lt=Lt(stack)
        assert lt.version==saved["lt_version"]
        module=BiasNarrow((previous/"fused.cubin").read_bytes())
        stack.callback(checked,module.driver.cuModuleUnload,module.handle)

        def bind():
            nk=winner["layout"]=="NK"
            configurations=lt.candidates(stack,x,[w if nk else b_kn],saved_y[0],nk,b,True,{})
            lt_run=next(run for info,run in configurations if info["blob"]==winner["blob"])
            native=module.bind_bias(x,b_kn,saved_y[0],b)
            def direct():
                y=torch.empty_like(x3)
                lt_run(0,target=y)
                return y
            def custom():
                y=torch.empty_like(x3)
                native("fused_0",target=y)
                return y
            return dict(framework=lambda:F.linear(x3,w,b),tuned=direct,native=custom)

        eager=bind()
        for key,fn in eager.items():
            y=fn()[0]
            err=errors(y,ref)
            assert err["rel"] <= 0.0006
            report.setdefault("validation",{})[key]=dict(
                **err, differing_from_once_rounded=int((y!=ref.half()).sum()),
                differing_from_twice_rounded=int((y!=double_round).sum()))
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graphs={}
        graph_outputs={}
        with torch.cuda.stream(stream):
            for name,fn in bind().items():
                fn()
                def operation(i):
                    graph_outputs[name]=fn()
                graphs[name]=capture(operation,1)
                y=graph_outputs[name]
                y.fill_(float("nan"))
                graphs[name].replay()
                assert errors(y,ref)["rel"]<=0.0006
        torch.cuda.current_stream().wait_stream(stream)
        # Both timings use the default stream. Every graph represents exactly one
        # layer invocation with reserved storage. Warm-up is outside the timer.
        ops={(name,"eager"):fn for name,fn in eager.items()}
        ops.update({(name,"graph"):g.replay for name,g in graphs.items()})
        for trial in range(15):
            sample(env)
            order=list(ops)
            rng.shuffle(order)
            for name,mode in order:
                fn=ops[name,mode]
                for _ in range(4):
                    fn()
                torch.cuda.synchronize()
                for rep in range(5):
                    t0=time.perf_counter_ns()
                    y=fn()
                    t1=time.perf_counter_ns()
                    torch.cuda.synchronize()
                    t2=time.perf_counter_ns()
                    report["samples"].append(dict(trial=trial,rep=rep,mode=mode,method=name,
                        submit_us=(t1-t0)/1000,request_us=(t2-t0)/1000))
        sample(env)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("selected_run",type=Path)
    p.add_argument("receipt",type=Path)
    p.add_argument("--seed",type=int,required=True)
    args=p.parse_args()
    record=dict(samples=[],seed=args.seed,status="running")
    with args.receipt.open("x",encoding="utf-8") as f:
        try:
            experiment(args.selected_run,record,args.seed)
            record["status"]="complete"
        except BaseException as exc:
            record.update(status="aborted",error=repr(exc))
            raise
        finally:
            json.dump(record,f,allow_nan=False)
