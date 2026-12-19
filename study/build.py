"""Rebuild the two figures and the report from checked-in measurements.

Run with Python 3.11+ and matplotlib 3.8+ from any directory.
"""
import csv
from pathlib import Path
from statistics import mean, median
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

OUT = Path(__file__).resolve().parent
DATA = OUT.parent / "results"
INK, GRAY, RULE = "#192F46", "#425A70", "#CED9DE"
TEAL, RUST, PALE = "#006F69", "#B24623", "#EDF4F5"
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                     "text.color": INK, "axes.edgecolor": RULE,
                     "xtick.color": GRAY, "ytick.color": GRAY})


def read(path):
    with (DATA / path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def label(f, x, y, s, size=12, color=INK, bold=False, align="left", **kw):
    return f.text(x, y, s, fontsize=size, color=color, ha=align, va="top",
                  weight="bold" if bold else "normal", **kw)


def chart(title, note):
    f = plt.figure(figsize=(10, 4.2))
    label(f, .03, .96, title, 17, INK, True)
    label(f, .03, .86, note, 11.5, GRAY)
    return f


def axis(f, box):
    ax = f.add_axes(box)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7, labelsize=11)
    ax.grid(axis="x", color=RULE, lw=.65)
    ax.set_axisbelow(True)
    return ax


def report(name, pages):
    with PdfPages(OUT / (name + ".pdf"), metadata={
        "Title": pages[0][0], "Author": "Yifan Jiang",
        "CreationDate": None, "ModDate": None}) as pdf:
        for number, (title, dek, plot, sections, sources) in enumerate(pages, 1):
            fig = plt.figure(figsize=(8.5, 11))
            label(fig, .069, .951, name.upper() + "    /    RESEARCH NOTE", 9, TEAL, True)
            label(fig, .93, .951, "YIFAN JIANG     /     %02d" % number, 9, GRAY, True, "right")
            label(fig, .067, .91, title, 20, INK, True)
            label(fig, .069, .859, textwrap.fill(dek, 89), 11.6, GRAY, linespacing=1.36)
            panel = fig.add_axes([.048, .513, .904, .294])
            panel.imshow(plt.imread(OUT / (plot + ".png")))
            panel.axis("off")
            y = .488
            for heading, body in sections:
                label(fig, .069, y, heading, 12, TEAL, True)
                lines = textwrap.wrap(body, 96, break_on_hyphens=False)
                label(fig, .069, y-.026, "\n".join(lines), 10.5, linespacing=1.37)
                y -= .046 + .018 * len(lines)
            assert y > .055, (name, y)
            label(fig, .069, .057, "DATA    /    " + sources, 8.3, GRAY)
            label(fig, .069, .036, "github.com/yfanjIANG/" + name, 8.3, TEAL,
                  url="https://github.com/yfanjIANG/" + name)
            pdf.savefig(fig)
            plt.close(fig)


def routing():
    import re
    # The first cost axis is the prefix-cached FLOP estimate.
    section = (DATA / "tables.md").read_text().split("### 1.1 Cost Axis: `flops_prefix_cached`")[1]
    records = []
    for line in section.split("### 1.2")[0].splitlines():
        if "A4: Ours (Online Dual)" in line:
            fields = [c.strip() for c in line.split("|")]
            values = re.findall(r"[-+]?\d+\.\d+", fields[9])
            records.append((fields[1].replace(" (OOD)", ""), fields[2], *map(float, values)))
    assert len(records) == 6
    f = chart("When does routing beat a static mix?",
              "Accuracy difference at matched FLOPs   /   Qwen2.5 1.5B → 7B   /   Seed 42")
    ax = axis(f, [.318,.214,.493,.535])
    ax.axvline(0,color=INK,lw=1.2)
    for i,(name, budget, v, lo, hi) in enumerate(records):
        y = 5-i
        col = TEAL if lo > 0 else GRAY
        if i%2 == 0:
            ax.text(-8.05,y-.5,name,va="center",fontsize=11,weight="bold")
        ax.text(-3.4,y,budget,ha="right",va="center",size=11,color=GRAY)
        ax.plot([lo,hi],[y,y],color=col,linewidth=2)
        ax.scatter(v,y,color=col,marker="o" if i%2==0 else "D",s=50,zorder=3)
        ax.text(5.55,y,f"{v:+.2f} pp",va="center",weight="bold",color=col,fontsize=11)
    ax.set(xlim=(-3,5),ylim=(-.6,5.6),yticks=[],xticks=range(-3,6))
    label(f,.03,.086,"Targets are fractions of the 7B budget. Lines show paired 95% bootstrap intervals in percentage points.",10.4,GRAY)
    f.savefig(OUT / "routing.png",dpi=180)
    plt.close(f)


def control():
    rows = [r for r in read("review.csv") if r["mode"] == "A4"
            and r["family"] == "ablation" and r["method"] == "decay"]
    assert len(rows) == 21 and all(int(r["orders"]) == 20 for r in rows)
    f = chart("A fixed threshold spends more and gets more right",
              "Each pair averages 20 input orders for one dataset, cost model and target. Ranked by fixed error.")
    rows.sort(key=lambda r:float(r["fixed_gap"]))
    for j,(a,b,name) in enumerate([("fixed_gap","gap","Absolute budget error"),
                                    ("fixed_acc","acc","Accuracy (%)")]):
        ax = axis(f,[.058+j*.5,.212,.392,.474])
        for i,r in enumerate(rows):
            u,v = float(r[a]),float(r[b])
            ax.plot([v,u],[i,i],color=RULE,lw=1.5)
            ax.scatter(u,i,s=20,color=RUST,zorder=3)
            ax.scatter(v,i,s=20,color=TEAL,zorder=3,marker="s")
        ax.set(yticks=[],ylim=(-1,21))
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
        ax.set_title(name,loc="left",fontsize=12,color=INK,weight="bold",pad=10)
    label(f,.05,.082,"●   Fixed",11,RUST,True)
    label(f,.20,.082,"■   Feedback",11,TEAL,True)
    label(f,.415,.082,"Error units are multiples of mean 7B calibration cost.",10.5,GRAY)
    f.savefig(OUT / "control.png",dpi=180)
    plt.close(f)
    for key in ("fixed_gap","gap"):
        print(key,median(float(r[key]) for r in rows))
    print("Median change (pp)",median(float(r["acc"])-float(r["fixed_acc"]) for r in rows))


def hardware():
    f = chart("CUDA graph capture under a tight L4 memory budget",
              "Qwen2.5-1.5B   /   64 prompts per run, 256 output tokens each   /   Two runs per setting")
    ax = axis(f,[.32,.222,.526,.497])
    rows = read("l4/probe.csv")
    cells = ["eager18","eager90","graphs18","default90"]
    for i,cell in enumerate(cells):
        runs = [float(r["tps"]) for r in rows if r["cell"] == cell]
        assert len(runs) == 2
        x = mean(runs)
        ax.barh(i,x,height=.56,color=[GRAY,GRAY,TEAL,INK][i])
        ax.text(x+22,i,f"{x:,.1f}",va="center",size=11,weight="bold")
    ax.set(xlim=(0,1200),xticks=[0,300,600,900,1200])
    ax.set_yticks(range(4),["18%   Eager","90%   Eager","18%   Restricted graphs","90%   Default graphs"])
    label(f,.03,.09,"Mean output tokens/s   /   At 18%, default graph capture failed to start in both runs.",11,GRAY)
    f.savefig(OUT / "l4.png",dpi=180)
    plt.close(f)


if __name__ == "__main__":
    routing()
    control()
    hardware()
    report("CascadeFit", [
        ("When is a second answer worth its cost?",
         "A small model answers every question. A larger model gets a second look at the ones it is most likely to fix per unit of extra compute.",
         "routing", [
             ("The decision",
              "Qwen2.5-1.5B answers first. The router estimates the chance that 7B will correct a wrong answer and the extra cost of asking it. It escalates when that probability exceeds the predicted cost times a threshold. Both estimates are fitted on calibration data. During replay, overspending raises the threshold and underspending lowers it. The update sees costs alone."),
             ("The comparison",
              "I interpolated between fixed policies on the upper accuracy frontier at the router’s realized cost. This controls for the extra compute spent on escalations. At 0.501× the evaluation-set 7B cost, routing scored 83.32% on 1,319 GSM8K questions against 80.07% for the static mix. Of 337 escalations, 142 fixed an error and 10 spoiled a correct answer."),
             ("Transfer to harder questions",
              "The gain on GSM8K held at both budgets. The intervals on MATH-500 (500 questions) and GSM-Symbolic (300) included zero. These paired intervals resample questions within one run. They do not measure training-seed variability. The FLOP estimate assumes prefix caching. The separate dollar estimates use isolated throughput and omit queuing.")
         ], "results/tables.md, Table 1.1    ·    results/review.md    ·    src/cascade/routing/controller.py"),
        ("How closely can a router hold a budget?",
         "Across 21 feasible conditions, feedback cut median absolute budget error by 96%. The fixed threshold achieved higher mean accuracy in every condition.",
         "control", [
             ("What the controller buys",
              "Each condition combines a dataset, a cost measure and a budget. I averaged final absolute spending error across 20 orders, then took the median across conditions. It fell from 0.1280 to 0.0051 in units of mean 7B calibration cost. The median accuracy change was −3.01 points. All 420 replays reuse saved generations. The controller targets average spend and can overshoot."),
             ("Where complexity helped",
              "The cost-aware score beat a simpler small-model error predictor in only 5 of 21 condition means with feedback. Realized costs differed slightly. A constant update step reduced spending error when short prompts came first but cost 1.01 points of accuracy relative to the decaying step. That exceeded the planned half-point tolerance."),
             ("A separate deployment check",
              "At an 18% vLLM memory setting, default CUDA graph capture failed twice on an L4. Limiting capture sizes to 1, 2, 4, 8 and 16 restored 98.2% of the 90% reference throughput on fixed-length prompts. KV capacity fell from 598,016 to 6,144 tokens. The next test should vary concurrency and context length to locate the point where that smaller cache starts to limit throughput.")
         ], "results/review.csv    ·    results/l4/probe.csv    ·    results/l4/startup.txt")
    ])
