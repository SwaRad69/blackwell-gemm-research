"""Rank locked GPU configurations and evaluate selections on independent processes."""
import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import statistics as st
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np


def write_csv(path,rows):
    if rows:
        with path.open("w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


def paired(run,slower,faster):
    if slower==faster:
        return 0.
    return st.median(a-b for a,b in zip(run["times"][slower],run["times"][faster],strict=True))


def interval(values):
    # Fixed design: exactly three independent validation processes per profile.
    assert len(values)==3
    mean=st.mean(values)
    half_width=4.30265273*st.stdev(values)/math.sqrt(3)
    return mean,mean-half_width,mean+half_width


def load(raw):
    data=defaultdict(lambda:defaultdict(list))
    queries=[]
    audits=[]
    excluded=[]
    contracts={}
    observations=raw/"p6-profile-observations.json"
    if observations.exists():
        observations=json.loads(observations.read_text())
        for name,digest in observations["receipt_sha256"].items():
            if hashlib.sha256((raw/name).read_bytes()).hexdigest()!=digest:
                raise ValueError(f"Profile annotation does not match original receipt {name}")
        series=observations["series"]
    else:
        series=[dict(prefix=p.lower(),as_recorded=p,observed=p) for p in ("Performance","Quiet","Balance")]
    for group in series:
        mode=group["prefix"]
        profile=group["observed"]
        files=sorted(raw.glob(f"p6-{mode}-[1-5].json"))
        if not files:
            continue
        if len(files)!=5:
            raise ValueError(f"{mode}: need two selection and three validation processes")
        for file in files:
            d=json.loads(file.read_text())
            assert d["status"]=="complete" and not d["pilot"] and d["profile"]==group["as_recorded"]
            rep=int(file.stem[-1])
            for name,c in d["cases"].items():
                cohort=(c["input_sha256"],c["compute_enum"],c["layout"],tuple(c["shape"]),d["lt_version"],
                        d["driver"],d["cuda_build"],d["torch"],d["uuid"],d["tf32_override"],
                        d["calls"],d["rounds"],d["warmups"],d["workspace_budget"],tuple(c["locked"]))
                assert contracts.setdefault(name,cohort)==cohort
                obs=[q for row in c["samples"] for q in (row["before"],row["after"])]
                limits=sorted({q["limit_mw"] for q in obs})
                queries.append(dict(run=file.name,case=name,profile=profile,recorded_profile=d["profile"],rep=rep,
                    query_w=c["query_before"]["limit_mw"]/1000,first=c["first"],repeated=c["repeat"],
                    uncached=c["fresh"],frozen_default=c["cached_baseline"],capacity=c["cache_capacity"]))
                if len(limits)!=1 or limits[0]!=c["query_before"]["limit_mw"] or limits[0]!=c["query_after"]["limit_mw"]:
                    excluded.append(dict(run=file.name,case=name,limits_mw=limits))
                    continue
                assert all(q["temperature_c"]<80 and q["state"]["ac"]==1 and q["state"]["saver"]==0
                           and not q["reasons"] & 0x60 for q in obs)
                times={}
                for tag,info in c["candidates"].items():
                    if "rejected" in info:
                        continue
                    samples=sorted((v for v in c["samples"] if v["tag"]==tag),key=lambda v:v["trial"])
                    assert [v["trial"] for v in samples]==list(range(d["rounds"]))
                    times[tag]=[v["us"] for v in samples]
                audits.append(dict(run=file.name,case=name,profile=profile,limit_w=limits[0]/1000,
                    sm_min=min(v["sm_mhz"] for v in obs),sm_median=st.median(v["sm_mhz"] for v in obs),
                    sm_max=max(v["sm_mhz"] for v in obs),mem_min=min(v["mem_mhz"] for v in obs),
                    mem_max=max(v["mem_mhz"] for v in obs),temp_min=min(v["temperature_c"] for v in obs),
                    temp_max=max(v["temperature_c"] for v in obs),draw_max_w=max(v["power_mw"] for v in obs)/1000,
                    power_cap_fraction=st.mean(bool(v["reasons"] & 4) for v in obs),snapshots=len(obs)))
                data[name][limits[0]/1000,profile].append(dict(rep=rep,times=times,
                    median={k:st.median(v) for k,v in times.items()},case=c))
    return data,queries,audits,excluded


def analyze(data):
    rankings,policies,interactions,totals,oracles,pairs=[],[],[],[],[],[]
    for name,groups in sorted(data.items()):
        groups={cond:runs for cond,runs in groups.items() if [r["rep"] for r in runs]==[1,2,3,4,5]}
        if not groups:
            continue
        sample=next(iter(groups.values()))[0]["case"]
        all_runs=[r for runs in groups.values() for r in runs]
        common=set.intersection(*(set(r["times"]) for r in all_runs))
        tags=[t for t in sample["locked"] if t in common]+sorted(common-set(sample["locked"]))
        if not tags:
            continue
        labels={tag:chr(65+i) for i,tag in enumerate(tags)}
        watts=sorted({w for w,_ in groups})
        def at_watt(costs,watt,tag):
            return st.mean(cost[tag] for cond,cost in costs.items() if cond[0]==watt)
        train={cond:{t:st.mean(r["median"][t] for r in runs[:2]) for t in tags} for cond,runs in groups.items()}
        held={cond:{t:st.mean(r["median"][t] for r in runs[2:]) for t in tags} for cond,runs in groups.items()}
        for cond,runs in sorted(groups.items()):
            w,profile=cond
            test={t:[r["median"][t] for r in runs[2:]] for t in tags}
            ordered=sorted(tags,key=lambda t:st.mean(test[t]))
            best=st.mean(test[ordered[0]])
            for i,t in enumerate(ordered):
                info=sample["candidates"][t]
                rankings.append(dict(case=name,profile=profile,limit_w=w,kernel=labels[t],tag=t,
                    rank=i+1,holdout_us=st.mean(test[t]),min_us=min(test[t]),max_us=max(test[t]),
                    regret_pct=100*(st.mean(test[t])/best-1),train_us=train[cond][t],
                    id=info["config"]["id"],tile=info["config"]["tile"],split=info["config"]["split"],
                    reduction=info["config"]["reduction"],stages=info["config"]["stages"],
                    workspace=info["workspace"],max_abs=info["max_abs"],relative_l2=info["relative_l2"]))
        # Separate tolerance-qualified results and full requested reduction precision.
        def wide(t):
            q=sample["candidates"][t]["config"]
            return (sample["compute_enum"]!=68 or sample["precision"]["output"]=="fp32" or
                    q["split"]<=1 or q["reduction"]==2)
        for contract,eligible in (("validated",tags),("full_reduction",[t for t in tags if wide(t)])):
            if not eligible:
                continue
            fixed=min(eligible,key=lambda t:st.mean(at_watt(train,w,t) for w in watts))
            chosen={w:min(eligible,key=lambda t:at_watt(train,w,t)) for w in watts}
            fixed_oracle=min(eligible,key=lambda t:st.mean(at_watt(held,w,t) for w in watts))
            by_condition={}
            for (w,profile),runs in sorted(groups.items()):
                picked=chosen[w]
                test=runs[2:]
                differences=[paired(r,fixed,picked) for r in test]
                by_condition[w,profile]=differences
                mean,lo,hi=interval(differences)
                base=st.mean(r["median"][fixed] for r in test)
                fresh=[r["case"]["fresh"] for r in test]
                cache=[r["case"]["cached_baseline"] for r in test]
                def versus(ids):
                    if any(t not in r["times"] for r,t in zip(test,ids)):
                        return (None,None,None)
                    return interval([paired(r,t,picked) for r,t in zip(test,ids)])
                heuristic=versus(fresh)
                cached=versus(cache)
                oracle=min(eligible,key=lambda t:at_watt(held,w,t))
                best_us=min(held[w,profile][t] for t in eligible)
                oracles.append(dict(case=name,contract=contract,profile=profile,limit_w=w,
                    hindsight_fixed=labels[fixed_oracle],hindsight_specific=labels[oracle],
                    fixed_us=held[w,profile][fixed_oracle],specific_us=held[w,profile][oracle],
                    profile_oracle_us=best_us))
                def regret(cost):
                    return 100*(cost/best_us-1)
                policies.append(dict(case=name,contract=contract,profile=profile,limit_w=w,fixed=labels[fixed],
                    specific=labels[picked],fixed_us=base,specific_us=st.mean(r["median"][picked] for r in test),
                    fixed_minus_specific_us=mean,ci_low_us=lo,ci_high_us=hi,saving_pct=100*mean/base,
                    fresh="|".join(labels.get(t,str(t)) for t in fresh),fresh_minus_specific_us=heuristic[0],
                    fresh_ci_low=heuristic[1],fresh_ci_high=heuristic[2],cached_minus_specific_us=cached[0],
                    cached_ci_low=cached[1],cached_ci_high=cached[2],
                    fixed_regret_pct=regret(base),specific_regret_pct=regret(held[w,profile][picked]),
                    fresh_regret_pct=regret(st.mean(r["median"][t] for r,t in zip(test,fresh)))
                    if all(t in eligible for t in fresh) else None,
                    positive_reps=sum(v>0 for v in differences),practical_lower_bound=lo>max(1.,.02*base)))
            if len(watts)>1:
                composite=[st.mean(st.mean(v[i] for (u,_),v in by_condition.items() if u==w) for w in watts)
                           for i in range(3)]
                m,lo,hi=interval(composite)
                totals.append(dict(case=name,contract=contract,mean_saving_us=m,ci_low_us=lo,ci_high_us=hi))
            for w1,w2 in itertools.combinations(watts,2):
                a,b=chosen[w1],chosen[w2]
                if a==b:
                    continue
                def diff(w,i):
                    return st.mean(paired(runs[i+2],b,a) for (u,_),runs in groups.items() if u==w)
                left=[diff(w1,i) for i in range(3)]
                right=[diff(w2,i) for i in range(3)]
                delta,lo,hi=interval([l-r for l,r in zip(left,right)])
                interactions.append(dict(case=name,contract=contract,low_w=w1,high_w=w2,
                    low_pick=labels[a],high_pick=labels[b],high_pick_minus_low_at_low_us=st.mean(left),
                    high_pick_minus_low_at_high_us=st.mean(right),interaction_us=delta,ci_low_us=lo,ci_high_us=hi,
                    repeated_crossover=all(l>0 and r<0 for l,r in zip(left,right))))
        # Also examine rank exchanges among runners-up. For df=2 the Student
        # quantile is analytic. Adjust across the complete workload/pair family below.
        for w1,w2 in itertools.combinations(watts,2):
            for a,b in itertools.combinations(tags,2):
                def paired_at(w,idx):
                    return st.mean(paired(runs[idx+2],b,a) for (u,_),runs in groups.items() if u==w)
                low=[paired_at(w1,i) for i in range(3)]
                high=[paired_at(w2,i) for i in range(3)]
                differences=[x-y for x,y in zip(low,high)]
                delta,lo,hi=interval(differences)
                crosses=(max(low)<0<min(high) or max(high)<0<min(low))
                pairs.append(dict(case=name,low_w=w1,high_w=w2,a=labels[a],b=labels[b],
                    b_minus_a_low_us=st.mean(low),b_minus_a_high_us=st.mean(high),interaction_us=delta,
                    ci_low_us=lo,ci_high_us=hi,se_us=st.stdev(differences)/math.sqrt(3),
                    mean_flip=st.mean(low)*st.mean(high)<0,repeated_flip=crosses))
    if pairs:
        alpha=.05/len(pairs)
        critical=math.sqrt(2)*(1-alpha)/math.sqrt(alpha*(2-alpha))
        for p in pairs:
            half=critical*p["se_us"]
            p.update(simult_low_us=p["interaction_us"]-half,simult_high_us=p["interaction_us"]+half)
    return rankings,policies,interactions,totals,oracles,pairs


def plots(rankings,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cases=sorted({r["case"] for r in rankings})
    palette=plt.get_cmap("tab10")
    for heat in (False,True):
        fig,axes=plt.subplots(math.ceil(len(cases)/2),2,figsize=(12,3.8*math.ceil(len(cases)/2)),
                             constrained_layout=True,squeeze=False)
        for ax,name in zip(axes.flat,cases):
            rows=[r for r in rankings if r["case"]==name]
            conditions=sorted({(r["limit_w"],r["profile"]) for r in rows})
            kernels=sorted({r["kernel"] for r in rows})
            grid={(r["kernel"],(r["limit_w"],r["profile"])):r for r in rows}
            if heat:
                ranks=np.array([[grid[k,c]["rank"] for c in conditions] for k in kernels])
                ax.imshow(ranks,aspect="auto",cmap="Blues_r",vmin=1,vmax=max(6,len(kernels)))
                for i,j in np.ndindex(ranks.shape):
                    ax.text(j,i,str(ranks[i,j]),ha="center",va="center",color="white" if ranks[i,j]<4 else "#15283b")
                ax.set_yticks(range(len(kernels)),kernels)
                ax.set_xticks(range(len(conditions)),[f"{p}\n{w:g} W" for w,p in conditions])
            else:
                for i,k in enumerate(kernels):
                    values=[grid[k,c] for c in conditions]
                    mid=np.array([v["holdout_us"] for v in values])
                    x=[c[0] for c in conditions]
                    ax.errorbar(x,mid,yerr=[mid-[v["min_us"] for v in values],
                        [v["max_us"] for v in values]-mid],fmt="o",color=palette(i),capsize=2,label=k)
                    if len(set(x))==len(x):
                        ax.plot(x,mid,color=palette(i),alpha=.6)
                ax.set_xticks(sorted({c[0] for c in conditions}))
                ax.set_xlabel("Sampled enforced limit (W)")
                ax.set_ylabel("Latency (µs)")
                ax.grid(alpha=.15)
                ax.legend(ncol=3,fontsize=8)
            ax.set_title(name)
        for ax in list(axes.flat)[len(cases):]:
            ax.set_visible(False)
        fig.suptitle("Kernel rank within each workload (1 = fastest)" if heat else
                     "GEMM latency by configuration · range of three held-out process medians")
        fig.savefig(out/("ranks.png" if heat else "latency.png"),dpi=160)
        plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    args.output.mkdir()
    data,queries,audits,excluded=load(args.raw)
    ranks,policies,interactions,totals,oracles,pairs=analyze(data)
    for name,rows in (("rankings",ranks),("policies",policies),("interactions",interactions),
                      ("equal_limit_savings",totals),("queries",queries),("telemetry",audits),
                      ("hindsight",oracles),("pairwise",pairs)):
        write_csv(args.output/(name+".csv"),rows)
    (args.output/"exclusions.json").write_text(json.dumps(excluded,indent=2))
    if ranks:
        with tempfile.TemporaryDirectory() as cache:
            os.environ["MPLCONFIGDIR"]=cache
            plots(ranks,args.output)
