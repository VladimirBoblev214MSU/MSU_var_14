"""Run from the source directory on the Polus frontend, after module load SpectrumMPI."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
SOURCES = ["omp_cycle.hpp","run_csv.hpp","Makefile","cpu.cpp","grid.hpp","equation.hpp","parallel.hpp","pcg.hpp",
           "check_grid.cpp","kernels.cuh","mpi_cuda.cu","polus.py"]


def cases(stage,m,n,k):
    if stage in ("first","control"):
        for v in (20,40,80):
            yield "serial",v,v,1,1,0
    if stage=="control":
        for t in (1,4,16):
            yield "openmp",80,80,1,t,0
        for p in (1,2,4):
            yield "mpi",80,80,p,1,0
        for p in (1,2):
            yield "hybrid",80,80,p,4,0
    if stage=="cpu":
        for x,y,p,counts in [(400,600,2,(2,4,8,16)),(800,1200,4,(4,8,16,32))]:
            yield "serial",x,y,1,1,0
            for workers in counts:
                yield "openmp",x,y,1,workers,0
                yield "mpi",x,y,workers,1,0
            for t in (1,2,4,8):
                yield "hybrid",x,y,p,t,0
    if stage=="gpu":
        for p in (1,2):
            yield "cuda",80,80,p,1,0
    if stage=="profile":
        for kind,p,t in [("serial",1,1),("openmp",1,20),("mpi",20,1),("hybrid",20,8),
                         ("cuda",1,1),("cuda",2,1)]:
            yield kind,m,n,p,t,k


def label(case):
    kind,m,n,p,t,k=case
    return "{}_{}x{}_p{}_t{}".format(kind,m,n,p,t)+("_k"+str(k) if k else "")


def quote(args):
    return " ".join(shlex.quote(str(x)) for x in args)


def command(case,folder,queue):
    kind,m,n,p,t,k=case
    threaded=kind in ("openmp","hybrid")
    slots=min(20,p*t) if threaded else p
    use_smt=threaded and p*t>slots
    walltime="00:30" if kind=="hybrid" and (m,n,p,t)==(800,1200,4,8) else "00:15"
    request=["bsub","-q",queue,"-W",walltime,"-n",str(slots),
             "-J","v14_"+label(case),"-oo",str(folder/"lsf.out"),"-eo",str(folder/"lsf.err")]
    if slots<=20:
        request+=["-R","span[hosts=1]"]
    if use_smt:
        request+=["-x"]
    if kind=="hybrid" and (p,t)==(20,8):
        request+=["-m","polus-c2-ib.bmc.hpc.cs.msu.ru"]
    if kind=="cuda":
        request+=["-gpu","num={}:mode=exclusive_process".format(p)]
    request+=["hostname; python3 --version; " + quote(["python3",ROOT/"polus.py","worker","--folder",str(folder)])]
    return request


def run_bound(arguments):
    threads=int(arguments[0])
    available=sorted(os.sched_getaffinity(0))
    rank=os.environ.get("OMPI_COMM_WORLD_RANK","0")
    print("rank={} logical_cpus={} mask={}".format(rank,len(available),available),
          file=sys.stderr,flush=True)
    if len(available)<threads:
        raise RuntimeError("Too few logical CPUs allocated to rank "+rank)
    executable=arguments[1:]
    os.execv(executable[0],executable)


def worker(folder):
    if not os.environ.get("LSB_JOBID"):
        raise RuntimeError("Run worker only in an LSF allocation")
    os.chdir(str(folder))
    case=json.loads(Path("case.json").open().read())
    kind,m,n,p,t,k=case
    env=dict(os.environ,V14_SUMMARY_ONLY="1",OMP_NUM_THREADS=str(t),OMP_DYNAMIC="FALSE")
    exe="mpi_cuda_sm_60" if kind=="cuda" else kind
    cmd=[str(ROOT/"build"/exe),str(m),str(n)]
    if kind=="hybrid" and p*t>20:
        if 20%p:
            raise ValueError("The fixed SMT placement requires equal core groups")
        env.update(OMP_PLACES="threads",OMP_PROC_BIND="spread")
        cmd=["mpiexec","-n",str(p),"--map-by","slot:PE="+str(20//p),
             "--bind-to","core","--report-bindings","python3",str(ROOT/"polus.py"),
             "run-bound",str(t)]+cmd
    elif kind in ("mpi","hybrid","cuda"):
        cmd=["mpiexec","-n",str(p)]+cmd
    elif kind=="openmp" and t>20 and len(os.sched_getaffinity(0))<t:
        raise RuntimeError("The node has too few logical CPUs for this OpenMP run")
    if k:
        cmd+=["--steps",str(k)]
    elif m<=80 or (kind=="serial" and m==800):
        cmd+=["--dump","field"]
    metadata={"job":env["LSB_JOBID"],"hosts":env.get("LSB_HOSTS",""),
              "cmd":cmd,"threads":t,"name":label(case)}
    if case==["serial",20,20,1,1,0]:
        with (folder.parent/"grid.csv").open("w") as grid_file:
            subprocess.check_call([str(ROOT/"build"/"check_grid")],stdout=grid_file)
    t0=time.monotonic()
    with open("stdout.txt","w") as out, open("stderr.txt","w") as err:
        subprocess.check_call(cmd,env=env,stdout=out,stderr=err)
    metadata["external"]=time.monotonic()-t0
    rows=[line for line in Path("stdout.txt").open().read().splitlines() if line.startswith("V14 ")]
    if len(rows)!=1: raise RuntimeError("Missing or repeated solver line")
    data=dict(v.split("=",1) for v in rows[0].split()[1:])
    reports=[l[4:] for l in Path("stdout.txt").open().read().splitlines() if l.startswith("CSV ")]
    if len(reports)!=1 or Path(reports[0]).name!=reports[0]: raise RuntimeError("Missing CSV")
    with open(reports[0],newline="") as f:
        records=list(csv.DictReader(f))
    if len(records)!=1 or records[0]["job"]!=env["LSB_JOBID"] or any(records[0].get(k)!=v for k,v in data.items()):
        raise RuntimeError("CSV and solver log mismatch")
    if [data["version"],int(data["M"]),int(data["N"]),int(data["ranks"]),int(data["threads"])]!=case[:5]:
        raise RuntimeError("Resource or size mismatch")
    if k and (int(data["it"])!=k or data["mode"]!="fixed"):
        raise RuntimeError("Incorrect iteration budget")
    if not k and (data["converged"]!="1" or data["mode"]!="solve"):
        raise RuntimeError("Tolerance not reached")
    if kind in ("mpi","hybrid","cuda"):
        ends=[]
        for rank in range(p):
            with open(records[0]["run"]+".end."+str(rank)+".csv") as fp:
                record=next(csv.DictReader(fp))
            if int(record["rank"])!=rank: raise RuntimeError("End timing rank mismatch")
            ends.append(record)
        metadata["finalize_max"]=max(float(x["finalize"]) for x in ends)
        metadata["total_max"]=max(float(x["total"]) for x in ends)
    else:
        metadata["finalize_max"]=float(data["finalize_rank0"])
        metadata["total_max"]=float(data["total_rank0"])
    Path("allocation.json").open("w").write(json.dumps(metadata,indent=2))
    Path("SUCCESS").open("w").write("OK\n")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",help="one run number (1..45), plan or internal worker")
    parser.add_argument("--folder",type=Path)
    parser.add_argument("--queue",default="normal")
    parser.add_argument("--grid",nargs=2,type=int,default=[12800,19200])
    parser.add_argument("--steps",type=int,default=16)
    parser.add_argument("--dry-run",action="store_true")
    args=parser.parse_args()
    if args.stage=="worker":
        worker(args.folder)
        return
    if min(args.grid)<2 or args.steps<1: parser.error("Invalid size or step count")
    os.chdir(str(ROOT))
    plan=[]
    for group in ("control","cpu","gpu","profile"):
        for item in cases(group,args.grid[0],args.grid[1],args.steps):
            plan.append(("first" if group=="control" and item[0]=="serial" else group,item))
    if args.stage=="plan":
        for i,(_,item) in enumerate(plan,1): print(i,label(item))
        return
    if not args.stage.isdigit() or not 1<=int(args.stage)<=len(plan):
        parser.error("Choose exactly one run number between 1 and 45")
    args.stage,selected=plan[int(args.stage)-1]
    base=ROOT/"results"/"polus"
    if args.dry_run:
        print(quote(command(selected,base/label(selected),args.queue)))
        return
    if not shutil.which("bsub"): raise RuntimeError("LSF environment required")
    if (base/label(selected)/"SUCCESS").is_file():
        print("Already completed",label(selected))
        return
    if (base/label(selected)/"submit.txt").exists():
        raise RuntimeError("Submission already recorded. Check bjobs and the logs before retrying.")
    base.mkdir(exist_ok=True,parents=True)
    manifest=base/"source.json"
    hashes={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in SOURCES}
    if manifest.exists() and json.loads(manifest.read_text())!=hashes:
        raise RuntimeError("Changed source. Use a fresh project directory for a new series.")
    manifest.write_text(json.dumps(hashes,indent=2))
    with open(str(base/(label(selected)+"-build.log")),"w") as out:
        tools=[["g++","--version"]]
        targets=["build/serial","build/check_grid"] if args.stage=="first" else ["cpu"]
        if selected[0]=="openmp": targets=["build/openmp"]
        elif args.stage!="first":
            tools.append(["mpicxx","-show"])
        for tool in tools:
            subprocess.run(tool,stdout=out,stderr=subprocess.STDOUT)
        subprocess.run(["make"]+targets,check=True,stdout=out,stderr=subprocess.STDOUT)
        if selected[0]=="cuda":
            subprocess.run(["nvcc","--version"],check=True,stdout=out,stderr=subprocess.STDOUT)
            for arch in ("sm_35","sm_60"):
                subprocess.run(["make","cuda","ARCH="+arch,"HOST_COMP=mpicc"],check=True,
                               stdout=out,stderr=subprocess.STDOUT)
    folder=base/label(selected)
    folder.mkdir(exist_ok=False)
    (folder/"case.json").write_text(json.dumps(selected))
    submit=command(selected,folder,args.queue)
    (folder/"submit.txt").write_text(quote(submit))
    print("Submitting",folder.name,flush=True)
    with (folder/"submission.log").open("w") as out:
        subprocess.run(submit,check=True,stdout=out,stderr=subprocess.STDOUT)


if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="run-bound":
        run_bound(sys.argv[2:])
    else:
        main()
