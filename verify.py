"""Independent check of solver logs and owned fields. Requires Python 3 and NumPy."""
import csv
import json
import math
import sys
from pathlib import Path
import numpy as np


def parse_log(file):
    lines = [s for s in file.read_text(errors="replace").splitlines() if s.startswith("V14 ")]
    if len(lines) != 1:
        raise ValueError(f"{file}: expected one solver record")
    values = {}
    for pair in lines[0].split()[1:]:
        k, v = pair.split("=", 1)
        if k not in ("version", "mode", "reason"):
            v = float(v)
            if not math.isfinite(v):
                raise ValueError(f"{file}: invalid {k}")
            if k in ("M","N","ranks","threads","px","py","it","converged","device_bytes_rank0"):
                v = int(v)
        values[k] = v
    values.setdefault("mode","solve")
    values.setdefault("ranks",1)
    if values["mode"] == "solve" and not (values["converged"] and values["step"] < values["delta"]):
        raise ValueError(f"{file}: did not converge")
    return values


def read_field(folder, row, column="u"):
    m, n = row["M"], row["N"]
    u = np.full((m-1, n-1), np.nan)
    pattern="field.rank{rank}.csv"
    reported=[s[4:] for s in (folder/"stdout.txt").read_text().splitlines() if s.startswith("CSV ")]
    if reported:
        if len(reported)!=1 or Path(reported[0]).name!=reported[0]:
            raise ValueError("Invalid run CSV reference")
        with (folder/reported[0]).open() as stream:
            pattern=next(csv.DictReader(stream))["field"]
        if not pattern or Path(pattern).name!=pattern:
            raise ValueError("Expected a field beside the log")
    for rank in range(row["ranks"]):
        with (folder / pattern.replace("{rank}",str(rank))).open() as fp:
            for v in csv.DictReader(fp):
                i, j = int(v["i"])-1, int(v["j"])-1
                if not (0 <= i < m-1 and 0 <= j < n-1) or not np.isnan(u[i,j]):
                    raise ValueError("Duplicate or invalid owned node")
                u[i,j] = float(v[column])
    if not np.all(np.isfinite(u)):
        raise ValueError("Missing or non-finite field values")
    return u


from functools import lru_cache

# Independent diagnostic, never used to generate the C++ coefficients.
# Substitute x=3*sin(t) on each vertical slice. Split at every arc/side
# intersection and integrate the length of the union of both disk sections.
nodes, weights = np.polynomial.legendre.leggauss(12)
def reference_area(x0,x1,y0,y1):
    a,b=max(x0,-3.0),min(x1,3.0)
    if a>=b:
        return 0.0
    cuts={a,b}
    for c in (-2.,2.):
        for bound in (y0,y1,0.):
            r2=9-(bound-c)**2
            if r2>=0:
                x=math.sqrt(r2)
                for v in (x,-x):
                    if a<v<b:
                        cuts.add(v)
    ts=[math.asin(x/3.) for x in sorted(cuts)]
    pieces=[]
    for lo,hi in zip(ts,ts[1:]):
        h=.5*(hi-lo)
        for t,k in zip(nodes,weights):
            radius=3*math.cos(.5*(hi+lo)+h*t)
            low=max(0.,min(y1,-2+radius)-max(y0,-2-radius))
            high=max(0.,min(y1,2+radius)-max(y0,2-radius))
            overlap=max(0.,min(y1,-2+radius)-max(y0,2-radius))
            pieces.append(h*k*radius*(low+high-overlap))
    return math.fsum(pieces)

@lru_cache(maxsize=12)
def system(m,n):
    hx,hy=8/m,12/n
    x=np.linspace(-4,4,m+1)
    y=np.linspace(-6,6,n+1)
    theta=np.empty((m-1,n-1))
    for i,xi in enumerate(x[1:-1]):
        for j,yj in enumerate(y[1:-1]):
            a=reference_area(xi-hx/2,xi+hx/2,yj-hy/2,yj+hy/2)/(hx*hy)
            theta[i,j]=0 if a<1e-13 else (1 if a>1-1e-13 else a)
    q=(1-theta)/max(hx,hy)**4
    s=np.sin(x[:,None]+y[None,:])
    # Deliberately use the complete stencil instead of lambda_h in this check.
    rhs=theta+np.diff(s,2,axis=0)[:,1:-1]/hx**2+np.diff(s,2,axis=1)[1:-1,:]/hy**2
    diag=2/hx**2+2/hy**2+q
    return diag,rhs


def direct(diag,rhs,m,n):
    a = np.diag(diag.ravel())
    for i in range(m-1):
        for j in range(n-1):
            k = i*(n-1)+j
            if i:
                a[k,k-n+1] = a[k-n+1,k] = -(m/8)**2
            if j:
                a[k,k-1] = a[k-1,k] = -(n/12)**2
    return np.linalg.solve(a,rhs.ravel()).reshape(rhs.shape)


def verify(base):
    entries = []
    serial = {}
    fields = {}
    for log in sorted(base.glob("*/stdout.txt")):
        row = parse_log(log)
        m,n = row["M"],row["N"]
        if max(m,n)>80 or row["mode"] != "solve":
            continue
        if row.get("correction")!=1:
            raise ValueError(f"{log}: requires a fresh correction run")
        u = read_field(log.parent,row)
        w = read_field(log.parent,row,"w")
        x=(-4+np.arange(1,m)*8/m)[:,None]
        y=(-6+np.arange(1,n)*12/n)[None,:]
        if np.max(np.abs(u-w-np.sin(x+y)))>1e-13:
            raise ValueError("Restored field mismatch")
        diag,rhs = system(m,n)
        padded = np.pad(w,1)
        residual = rhs-diag*w + (padded[:-2,1:-1]+padded[2:,1:-1])*(m/8)**2
        residual += (padded[1:-1,:-2]+padded[1:-1,2:])*(n/12)**2
        norm = np.linalg.norm(residual)*math.sqrt(96/(m*n))
        if not math.isclose(norm,row["residual"],abs_tol=5e-10,rel_tol=1e-5):
            raise ValueError(f"{log}: fresh residual mismatch")
        if (m,n)==(8,9):
            row["direct_error"] = float(np.max(np.abs(w-direct(diag,rhs,m,n))))
            if row["direct_error"]>1e-10:
                raise ValueError("Direct solution mismatch")
        key = (m,n,row["delta"])
        if row["version"]=="serial":
            serial.setdefault(key,u)
        fields[log.parent.name] = (key,u)
        row["run"] = log.parent.name
        entries.append(row)
    if not entries:
        raise ValueError("No matching control runs")
    for row in entries:
        key,u = fields[row["run"]]
        row["max_diff"] = float(np.max(np.abs(u-serial[key])))
        if row["max_diff"]>1e-9:
            raise ValueError("Serial mismatch: "+row["run"])
        print(row["run"],row["it"],"max_diff=%.3g"%row["max_diff"])
    (base/"checks.json").write_text(json.dumps(entries,indent=2))
    return entries


if __name__=="__main__":
    verify(Path(sys.argv[1]))
