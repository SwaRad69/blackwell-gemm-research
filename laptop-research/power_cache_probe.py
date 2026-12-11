"""Keep identical cuBLASLt descriptors alive across a manual OEM profile change."""
import argparse
import ctypes as C
import json
from contextlib import ExitStack
from pathlib import Path

import torch

from fused_gemm import checked
from power_gemm import CASES, Lt, Problem, Sensors, signature


def recommendations(problems):
    result={}
    for name,problem in problems.items():
        first=problem.recommend()
        result[name]=dict(tag=signature(first[0]),blob=first[0].hex()) if first else None
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("initial_profile",choices=("Performance","Balance","Quiet"))
    args=p.parse_args()
    record=dict(status="running",initial_profile=args.initial_profile)
    with args.output.open("x+",encoding="utf-8") as output, ExitStack() as stack:
        try:
            torch.cuda.init()
            sensors=Sensors(stack,"GPU-"+str(torch.cuda.get_device_properties(0).uuid))
            lt=Lt(stack)
            probs={key:Problem(stack,lt,key,query_only=True) for key in CASES}
            cap=C.c_size_t()
            checked(lt.dll.cublasLtHeuristicsCacheGetCapacity,C.byref(cap))
            record.update(capacity=cap.value,lt_version=lt.version,before=sensors.read(),
                          initial=recommendations(probs),repeated=recommendations(probs))
            json.dump(record,output)
            output.flush()
            profile=input("Initial queries saved. Enter the new factory mode after the operator switches: ").strip()
            if profile not in ("Quiet","Balance","Performance"):
                raise ValueError("A confirmed Lenovo profile name is required")
            record.update(new_profile=profile,after=sensors.read(),retained=recommendations(probs))
            checked(lt.dll.cublasLtHeuristicsCacheSetCapacity,C.c_size_t(0))
            record["uncached"]=recommendations(probs)
            record["status"]="complete"
        except BaseException as e:
            record.update(status="aborted",error=repr(e))
            raise
        finally:
            output.seek(0)
            json.dump(record,output)
            output.truncate()
